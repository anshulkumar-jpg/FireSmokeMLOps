"""Evaluation batch/run creation, lifecycle helpers and aggregation."""
from fastapi import HTTPException
from pymongo.errors import DuplicateKeyError

from ..config import get_settings
from ..db import get_db, new_id, next_seq, now
from . import config_resolver as cr
from . import jobqueue

TERMINAL = ("completed", "failed", "cancelled")
ACTIVE = ("queued", "validating", "running_inference", "calculating_metrics")
LARGE_BATCH = 20

SUMMARY_KEYS = ("map50", "map50_95", "map75", "precision", "recall", "f1", "precision_bestf1", "recall_bestf1", "f1_bestf1",
                "precision_fixed", "recall_fixed", "f1_fixed", "latency_total_ms", "latency_inference_ms", "throughput_ips",
                "peak_gpu_mb", "peak_ram_mb", "num_params", "eval_duration_s", "images_evaluated", "image_accuracy",
                "image_precision", "image_recall", "image_f1", "image_false_positive_rate", "image_fp", "image_fn",
                "cm_true_positives", "cm_false_negatives", "cm_false_positives", "cm_missed_objects",
                "cm_background_false_positives", "cm_class_confusions")


def event(db, run_id: str, level: str, message: str, data: dict | None = None, project_id: str | None = None):
    db.run_events.insert_one({"_id": new_id(), "run_id": run_id, "project_id": project_id, "ts": now(),
                              "level": level, "message": message, "data": data or {}})


def effective_dataset_classes(dv: dict) -> dict:
    return dv.get("class_overrides") or dv.get("classes") or {}


def model_overrides(mv: dict) -> dict:
    o = dict(mv.get("overrides") or {})
    if mv.get("imgsz"):
        o.setdefault("image_size", mv["imgsz"])
    if mv.get("confidence_threshold") is not None:
        o.setdefault("operating_confidence", mv["confidence_threshold"])
    if mv.get("nms_iou_threshold") is not None:
        o.setdefault("nms_iou_threshold", mv["nms_iou_threshold"])
    return o


def check_pair(project_classes: dict, mv: dict, dv: dict, fail_on_mismatch: bool) -> str | None:
    """Return a human-readable rejection reason, or None if the pair is compatible."""
    if not mv.get("enabled", True):
        return f"model {mv['name']}:{mv['version']} is disabled"
    if mv.get("status") == "rejected":
        return f"model {mv['name']}:{mv['version']} is rejected"
    if mv.get("load_status") != "loaded":
        return f"model {mv['name']}:{mv['version']} is not loaded (status: {mv.get('load_status')})"
    if dv.get("status") != "valid" or dv.get("archived"):
        return f"dataset {dv['name']}:{dv['version']} is not valid/active"
    dc = effective_dataset_classes(dv)
    if fail_on_mismatch:
        if project_classes and not cr.classes_compatible(project_classes, mv["classes"]):
            return f"model {mv['name']}:{mv['version']} classes differ from project class mapping"
        if not cr.classes_compatible(mv["classes"], dc):
            return f"model {mv['name']}:{mv['version']} classes differ from dataset {dv['name']}:{dv['version']} classes"
    return None


def create_batch(db, user: dict | None, project: dict, model_version_ids: list[str], dataset_version_ids: list[str],
                 pairs: list[dict] | None = None, overrides: dict | None = None, meta: dict | None = None,
                 trigger: str = "manual", confirm: bool = False, idempotency_key: str | None = None) -> tuple[dict, bool]:
    """Create a batch of independent model x dataset evaluation runs. Returns (batch, created)."""
    meta = meta or {}
    pid = project["_id"]
    if idempotency_key:
        existing = db.evaluation_batches.find_one({"project_id": pid, "idempotency_key": idempotency_key})
        if existing:
            return existing, False
    pconf = db.project_configs.find_one({"project_id": pid, "version": project["config_version"]})
    project_classes = pconf.get("classes") or {}

    if pairs:
        wanted = [(p["model_version_id"], p["dataset_version_id"]) for p in pairs]
        mids = list(dict.fromkeys(m for m, _ in wanted))
        dids = list(dict.fromkeys(d for _, d in wanted))
    else:
        mids = list(dict.fromkeys(model_version_ids))
        dids = list(dict.fromkeys(dataset_version_ids))
        wanted = [(m, d) for m in mids for d in dids]
    if not wanted:
        raise HTTPException(422, "Select at least one model version and one dataset version")
    models = {m["_id"]: m for m in db.model_versions.find({"_id": {"$in": mids}, "project_id": pid})}
    datasets = {d["_id"]: d for d in db.dataset_versions.find({"_id": {"$in": dids}, "project_id": pid})}
    missing = [i for i in mids if i not in models] + [i for i in dids if i not in datasets]
    if missing:
        raise HTTPException(404, f"Unknown model/dataset version ids in this project: {missing}")

    run_overrides = cr.clean_overrides(overrides)
    base_eval = pconf.get("evaluation") or {}
    problems, resolved = [], {}
    for mid, did in wanted:
        cfg = cr.resolve(base_eval, model_overrides(models[mid]), run_overrides)
        errs = cr.validate_eval(cfg)
        if errs:
            raise HTTPException(422, errs)
        why = check_pair(project_classes, models[mid], datasets[did], cfg["fail_on_class_mismatch"])
        if why:
            problems.append({"model_version_id": mid, "dataset_version_id": did, "reason": why})
        resolved[(mid, did)] = cfg
    if problems:
        raise HTTPException(422, {"error": "incompatible model/dataset pairs rejected", "problems": problems})
    if len(wanted) > LARGE_BATCH and not confirm:
        raise HTTPException(409, {"error": "large batch requires explicit confirmation", "jobs": len(wanted),
                                  "confirm_required": True})

    batch = {"_id": new_id(), "project_id": pid, "project_config_version": project["config_version"],
             "created_by": user["_id"] if user else None, "created_at": now(), "trigger": trigger,
             "status": "queued", "overrides": run_overrides, "tags": meta.get("tags", []), "notes": meta.get("notes", ""),
             "group": meta.get("group"), "priority": int(meta.get("priority", 0)), "idempotency_key": idempotency_key,
             "model_version_ids": mids, "dataset_version_ids": dids, "pairs_requested": len(wanted),
             "counts": {"total": len(wanted), "queued": len(wanted), "running": 0, "completed": 0, "failed": 0, "cancelled": 0},
             "experiment_ids": []}
    try:
        db.evaluation_batches.insert_one(batch)
    except DuplicateKeyError:
        return db.evaluation_batches.find_one({"project_id": pid, "idempotency_key": idempotency_key}), False

    exp_by_model = {}
    for mid in mids:
        mv = models[mid]
        cfgs = [resolved[(m, d)] for (m, d) in wanted if m == mid]
        exp = {"_id": new_id(), "project_id": pid, "number": next_seq(db, "experiment", pid), "batch_id": batch["_id"],
               "model_version_id": mid, "model_name": mv["name"], "model_version": mv["version"],
               "dataset_version_ids": [d for (m, d) in wanted if m == mid], "status": "queued",
               "tags": batch["tags"], "notes": batch["notes"], "group": batch["group"],
               "protocol_key": cr.protocol_key(cfgs[0], mv["classes"]), "created_at": now(), "trigger": trigger,
               "counts": {"total": len(cfgs), "completed": 0, "failed": 0, "cancelled": 0}}
        db.experiments.insert_one(exp)
        exp_by_model[mid] = exp
    batch_exp_ids = [e["_id"] for e in exp_by_model.values()]
    db.evaluation_batches.update_one({"_id": batch["_id"]}, {"$set": {"experiment_ids": batch_exp_ids}})
    batch["experiment_ids"] = batch_exp_ids

    for mid, did in wanted:
        mv, dv, cfg = models[mid], datasets[did], resolved[(mid, did)]
        run = {"_id": new_id(), "project_id": pid, "batch_id": batch["_id"], "experiment_id": exp_by_model[mid]["_id"],
               "experiment_number": exp_by_model[mid]["number"], "model_version_id": mid, "dataset_version_id": did,
               "model_name": mv["name"], "model_version": mv["version"], "dataset_name": dv["name"],
               "dataset_version": dv["version"], "dataset_images": dv.get("image_count"),
               "dataset_instances": dv.get("annotation_count"), "status": "queued", "progress": {"phase": "queued", "done": 0, "total": 0},
               "config": cfg, "config_hash": cr.config_hash(cfg), "protocol_key": cr.protocol_key(cfg, mv["classes"]),
               "classes": mv["classes"], "model_sha256": mv["sha256"], "dataset_sha256": dv["sha256"],
               "project_config_version": project["config_version"], "attempts": 0, "current_attempt": 0,
               "retry_count": 0, "error": None, "cancel_requested": False, "created_at": now(), "queued_at": now(),
               "started_at": None, "finished_at": None, "summary": {}, "tags": batch["tags"], "trigger": trigger,
               "priority": batch["priority"]}
        db.evaluation_runs.insert_one(run)
        jobqueue.enqueue(db, run)
        event(db, run["_id"], "info", "run queued", {"trigger": trigger}, pid)
    return batch, True


def refresh_batch(db, batch_id: str):
    """Recompute batch + experiment aggregates from run states. Batch completes only when all runs are terminal."""
    pipeline = [{"$match": {"batch_id": batch_id}}, {"$group": {"_id": "$status", "n": {"$sum": 1}}}]
    by = {r["_id"]: r["n"] for r in db.evaluation_runs.aggregate(pipeline)}
    total = sum(by.values())
    running = sum(by.get(s, 0) for s in ("validating", "running_inference", "calculating_metrics"))
    counts = {"total": total, "queued": by.get("queued", 0), "running": running, "completed": by.get("completed", 0),
              "failed": by.get("failed", 0), "cancelled": by.get("cancelled", 0)}
    terminal = counts["completed"] + counts["failed"] + counts["cancelled"]
    status = _derive(counts, terminal, total)
    upd = {"counts": counts, "status": status}
    if terminal == total and total:
        upd["finished_at"] = now()
    db.evaluation_batches.update_one({"_id": batch_id}, {"$set": upd})
    for exp in db.experiments.find({"batch_id": batch_id}):
        by_e = {r["_id"]: r["n"] for r in db.evaluation_runs.aggregate(
            [{"$match": {"experiment_id": exp["_id"]}}, {"$group": {"_id": "$status", "n": {"$sum": 1}}}])}
        t = sum(by_e.values())
        c = {"total": t, "completed": by_e.get("completed", 0), "failed": by_e.get("failed", 0),
             "cancelled": by_e.get("cancelled", 0)}
        term = c["completed"] + c["failed"] + c["cancelled"]
        eupd = {"counts": c, "status": _derive({**c, "queued": by_e.get("queued", 0)}, term, t)}
        if term == t and t and not exp.get("completed_at"):
            eupd["completed_at"] = now()
        db.experiments.update_one({"_id": exp["_id"]}, {"$set": eupd})
    return status


def _derive(counts, terminal, total):
    if terminal < total:
        return "running" if (terminal > 0 or counts.get("running", 0) > 0) else "queued"
    if counts["completed"] == total:
        return "completed"
    if counts["completed"] > 0:
        return "partial"
    if counts["cancelled"] == total:
        return "cancelled"
    return "failed"


def retry_run(db, run: dict, user: dict | None):
    """Create a new execution attempt for a failed/cancelled run (the logical run keeps its identity)."""
    if run["status"] not in ("failed", "cancelled"):
        raise HTTPException(409, f"Only failed or cancelled runs can be retried (status: {run['status']})")
    res = db.evaluation_runs.update_one(
        {"_id": run["_id"], "status": {"$in": ["failed", "cancelled"]}},
        {"$set": {"status": "queued", "error": None, "cancel_requested": False, "finished_at": None,
                  "progress": {"phase": "queued", "done": 0, "total": 0}, "queued_at": now()},
         "$inc": {"retry_count": 1}})
    if not res.modified_count:
        raise HTTPException(409, "Run state changed concurrently")
    db.run_metrics.delete_many({"run_id": run["_id"]})  # partial results of failed runs are cleared
    db.confusion_matrices.delete_many({"run_id": run["_id"]})
    jobqueue.requeue_run(db, run)
    event(db, run["_id"], "info", "manual retry requested", {"by": user["email"] if user else None}, run["project_id"])
    refresh_batch(db, run["batch_id"])


def cancel_run(db, run: dict, reason: str = "cancelled by user"):
    if run["status"] in TERMINAL:
        raise HTTPException(409, f"Run already {run['status']}")
    if run["status"] == "queued" and jobqueue.cancel_queued(db, run["_id"]):
        db.evaluation_runs.update_one({"_id": run["_id"], "status": "queued"},
                                      {"$set": {"status": "cancelled", "finished_at": now(), "terminal_reason": reason}})
        event(db, run["_id"], "warning", reason, {}, run["project_id"])
        refresh_batch(db, run["batch_id"])
        return "cancelled"
    db.evaluation_runs.update_one({"_id": run["_id"]}, {"$set": {"cancel_requested": True, "cancel_reason": reason}})
    event(db, run["_id"], "warning", "cancellation requested", {"reason": reason}, run["project_id"])
    return "cancelling"
