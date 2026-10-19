"""Automation: alerts, regression detection, quality gates, promotion, schedules and auto-evaluation.

Every automated run uses pinned model/dataset versions and a resolved config snapshot (via runs.create_batch).
"""
import logging
from datetime import timedelta

from pymongo.errors import DuplicateKeyError

from ..db import new_id, now
from . import runs as rs
from . import config_resolver as cr

log = logging.getLogger("automation")


# ---- alerts -----------------------------------------------------------------------------------------------------

def _alert(db, run: dict, kind: str, severity: str, message: str, extra: dict | None = None):
    doc = {"_id": new_id(), "project_id": run["project_id"], "kind": kind, "severity": severity, "message": message,
           "run_id": run["_id"], "experiment_id": run.get("experiment_id"), "model_version_id": run["model_version_id"],
           "created_at": now(), "resolved": False, "data": extra or {}}
    if db.alerts.find_one({"run_id": run["_id"], "kind": kind}):
        return None
    db.alerts.insert_one(doc)
    return doc


def _project_cfg(db, project_id):
    p = db.projects.find_one({"_id": project_id})
    return p, db.project_configs.find_one({"project_id": project_id, "version": p["config_version"]})


def on_run_finished(db, run_id: str):
    run = db.evaluation_runs.find_one({"_id": run_id})
    if not run:
        return
    name = f"{run['model_name']}:{run['model_version']} on {run['dataset_name']}:{run['dataset_version']}"
    if run["status"] == "failed":
        _alert(db, run, "run_failed", "error", f"Run failed for {name}: {(run.get('error') or {}).get('message', '')[:160]}")
        return
    if run["status"] != "completed":
        return
    _, cfg = _project_cfg(db, run["project_id"])
    th = {**cr.DEFAULT_ALERTS, **(cfg.get("alerts") or {})}
    s = run["summary"]
    if th.get("min_map50_95") is not None and s.get("map50_95") is not None and s["map50_95"] < th["min_map50_95"]:
        _alert(db, run, "low_map", "warning", f"mAP50-95 {s['map50_95']:.3f} below {th['min_map50_95']} for {name}")
    if th.get("min_recall") is not None:
        rec = _class_recalls(db, run["_id"])
        low = {k: v for k, v in rec.items() if v < th["min_recall"]}
        if low:
            _alert(db, run, "low_recall", "critical", f"Recall below {th['min_recall']} for {', '.join(f'{k}={v:.2f}' for k, v in low.items())} on {name}", {"classes": low})
    if th.get("max_latency_ms") is not None and s.get("latency_total_ms") and s["latency_total_ms"] > th["max_latency_ms"]:
        _alert(db, run, "latency_budget", "warning", f"Latency {s['latency_total_ms']:.1f} ms exceeds budget {th['max_latency_ms']} ms for {name}")
    if th.get("max_negative_fp_images_ratio") is not None and not run.get("dataset_instances") and s.get("image_false_positive_rate") is not None \
            and s["image_false_positive_rate"] > th["max_negative_fp_images_ratio"]:
        _alert(db, run, "negative_fp_rate", "warning", f"False-positive image rate {s['image_false_positive_rate']:.2f} on negative dataset {run['dataset_name']}")
    detect_regression(db, run, cfg, th)


def _class_recalls(db, run_id: str) -> dict:
    return {m["class_name"]: m["value"] for m in db.run_metrics.find({"run_id": run_id, "metric_key": "recall_fixed", "aggregation": "class"})}


def detect_regression(db, run: dict, cfg: dict, th: dict):
    """Compare against the approved version of the same logical model on the same dataset version + protocol."""
    metric = cfg.get("ranking_metric", "map50_95")
    new_v = run["summary"].get(metric)
    if new_v is None:
        return
    approved = list(db.model_versions.find({"model_id": db.model_versions.find_one({"_id": run["model_version_id"]})["model_id"],
                                            "status": "approved", "_id": {"$ne": run["model_version_id"]}}))
    for av in approved:
        ref = db.evaluation_runs.find_one({"model_version_id": av["_id"], "dataset_version_id": run["dataset_version_id"],
                                           "status": "completed", "protocol_key": run["protocol_key"]}, sort=[("finished_at", -1)])
        if ref and ref["summary"].get(metric) is not None and new_v < ref["summary"][metric] - th.get("regression_tolerance", 0.02):
            _alert(db, run, "regression", "critical",
                   f"{run['model_name']}:{run['model_version']} regressed vs approved {av['version']} on {run['dataset_name']}: "
                   f"{metric} {new_v:.3f} < {ref['summary'][metric]:.3f}", {"approved_version": av["version"], "metric": metric})


# ---- gates and promotion ----------------------------------------------------------------------------------------

def evaluate_gates(db, mv: dict) -> dict:
    p, cfg = _project_cfg(db, mv["project_id"])
    g = {**cr.DEFAULT_GATES, **(cfg.get("quality_gates") or {})}
    latest = {}
    for r in db.evaluation_runs.find({"model_version_id": mv["_id"], "project_id": mv["project_id"]}).sort("created_at", 1):
        latest[r["dataset_version_id"]] = r      # latest attempt per dataset version (any status)
    runs_ = list(latest.values())
    done = [r for r in runs_ if r["status"] == "completed"]
    checks = []

    def add(name, required, actual, passed, note=""):
        checks.append({"name": name, "required": required, "actual": actual, "passed": bool(passed), "note": note})

    add("has_completed_runs", "at least 1", len(done), len(done) > 0)
    if g.get("min_map50_95") is not None:
        vals = [r["summary"].get("map50_95") for r in done if r["summary"].get("map50_95") is not None]
        m = sum(vals) / len(vals) if vals else None
        add("min_map50_95", g["min_map50_95"], m, m is not None and m >= g["min_map50_95"], "macro mean over evaluated datasets")
    if g.get("min_recall_per_class") is not None:
        rec = {}
        for r in done:
            for k, v in _class_recalls(db, r["_id"]).items():
                rec[k] = min(rec.get(k, 1.0), v)
        worst = min(rec.values()) if rec else None
        add("min_recall_per_class", g["min_recall_per_class"], worst, worst is not None and worst >= g["min_recall_per_class"],
            "worst class recall at the fixed operating point across all datasets" + (f"; lowest: {min(rec, key=rec.get)}" if rec else ""))
    if g.get("max_latency_ms") is not None:
        v = [r["summary"]["latency_total_ms"] for r in done if r["summary"].get("latency_total_ms")]
        m = sum(v) / len(v) if v else None
        add("max_latency_ms", g["max_latency_ms"], m, m is not None and m <= g["max_latency_ms"])
    if g.get("max_peak_gpu_mb") is not None:
        v = [r["summary"]["peak_gpu_mb"] for r in done if r["summary"].get("peak_gpu_mb") is not None]
        m = max(v) if v else None
        add("max_peak_gpu_mb", g["max_peak_gpu_mb"], m, m is not None and m <= g["max_peak_gpu_mb"])
    if g.get("require_no_failures", True):
        bad = [r for r in runs_ if r["status"] in ("failed", "cancelled")]
        add("no_unresolved_failures", 0, len(bad), not bad)
    protos = {r["protocol_key"] for r in done}
    add("single_protocol", 1, len(protos), len(protos) <= 1, "all evidence must come from one evaluation protocol")
    open_crit = db.alerts.count_documents({"model_version_id": mv["_id"], "resolved": False, "severity": "critical"})
    add("no_critical_alerts", 0, open_crit, open_crit == 0)
    return {"passed": all(c["passed"] for c in checks), "checks": checks, "evaluated_at": now(), "runs_considered": len(runs_)}


# ---- auto-evaluation hooks ----------------------------------------------------------------------------------------

def _compatible_datasets(db, project_id, mv, project_classes, kind="test"):
    out = []
    for dv in db.dataset_versions.find({"project_id": project_id, "status": "valid", "archived": False, "kind": kind}):
        if rs.check_pair(project_classes, mv, dv, True) is None:
            out.append(dv["_id"])
    return out


def on_model_version_ready(version_id: str):
    from ..db import get_db
    db = get_db()
    mv = db.model_versions.find_one({"_id": version_id})
    if not mv or mv.get("load_status") != "loaded":
        return
    p, cfg = _project_cfg(db, mv["project_id"])
    if not cfg.get("auto_evaluate_new_models"):
        return
    ds = _compatible_datasets(db, mv["project_id"], mv, cfg.get("classes") or {})
    if not ds:
        return
    try:
        rs.create_batch(db, None, p, [version_id], ds, meta={"tags": ["auto", "new-model"]}, trigger="auto",
                        idempotency_key=f"auto-model-{version_id}", confirm=True)
    except Exception:  # noqa: BLE001
        log.exception("auto evaluation for new model failed")


def on_dataset_version_ready(version_id: str):
    from ..db import get_db
    db = get_db()
    dv = db.dataset_versions.find_one({"_id": version_id})
    if not dv or dv["status"] != "valid":
        return
    for sch in db.schedules.find({"project_id": dv["project_id"], "kind": "on_new_dataset", "enabled": True}):
        _fire(db, sch, extra_datasets=[version_id], key=f"newds-{sch['_id']}-{version_id}")


# ---- schedules ---------------------------------------------------------------------------------------------------

def _models_for(db, sch, project_id):
    sel = sch.get("model_selection", "approved")
    if isinstance(sel, list):
        return [m["_id"] for m in db.model_versions.find({"_id": {"$in": sel}, "project_id": project_id, "enabled": True})]
    q = {"project_id": project_id, "enabled": True, "load_status": "loaded"}
    if sel == "approved":
        q["status"] = "approved"
    return [m["_id"] for m in db.model_versions.find(q)]


def _fire(db, sch, extra_datasets=None, key=None):
    p = db.projects.find_one({"_id": sch["project_id"]})
    if not p or p.get("archived"):
        return None
    _, cfg = _project_cfg(db, p["_id"])
    mids = _models_for(db, sch, p["_id"])
    sel = sch.get("dataset_selection", "all_test")
    if extra_datasets:
        dids = extra_datasets
    elif isinstance(sel, list):
        dids = sel
    else:
        dids = [d["_id"] for d in db.dataset_versions.find({"project_id": p["_id"], "status": "valid", "archived": False, "kind": "test"})]
    pairs = []
    mvs = {m["_id"]: m for m in db.model_versions.find({"_id": {"$in": mids}})}
    dvs = {d["_id"]: d for d in db.dataset_versions.find({"_id": {"$in": dids}})}
    for m in mids:
        for d in dids:
            if d in dvs and rs.check_pair(cfg.get("classes") or {}, mvs[m], dvs[d], True) is None:
                pairs.append({"model_version_id": m, "dataset_version_id": d})
    if not pairs:
        return None
    try:
        batch, created = rs.create_batch(db, None, p, [], [], pairs=pairs, overrides=sch.get("overrides"),
                                         meta={"tags": ["scheduled", sch["name"]]}, trigger=f"schedule:{sch['name']}",
                                         idempotency_key=key, confirm=True)
    except Exception:  # noqa: BLE001
        log.exception("scheduled evaluation failed to start")
        return None
    db.schedules.update_one({"_id": sch["_id"]}, {"$set": {"last_run_at": now(), "last_batch_id": batch["_id"]}})
    return batch


def next_run_time(sch, after=None):
    after = after or now()
    if sch["kind"] == "interval":
        return after + timedelta(minutes=int(sch.get("interval_minutes", 60)))
    if sch["kind"] == "nightly":
        h, m = (int(x) for x in str(sch.get("at_time", "02:00")).split(":"))
        t = after.replace(hour=h, minute=m, second=0, microsecond=0)
        return t if t > after else t + timedelta(days=1)
    return None


def purge_expired(db, now_=None) -> int:
    """Retention: delete stored artifact FILES of runs older than the project's retention_days.

    Structured metrics, configs and checksums are kept (history stays auditable); only bulky files go.
    """
    from .. import storage
    now_ = now_ or now()
    purged = 0
    for p in db.projects.find({}):
        cfg = db.project_configs.find_one({"project_id": p["_id"], "version": p["config_version"]})
        days = (cfg or {}).get("retention_days")
        if not days:
            continue
        cutoff = now_ - timedelta(days=int(days))
        for run in db.evaluation_runs.find({"project_id": p["_id"], "status": {"$in": list(rs.TERMINAL)},
                                            "finished_at": {"$lt": cutoff}, "artifacts_purged": {"$ne": True}}):
            for a in db.run_artifacts.find({"run_id": run["_id"]}):
                try:
                    storage.delete(a["storage_key"])
                except storage.StorageError:
                    pass
            db.run_artifacts.update_many({"run_id": run["_id"]}, {"$set": {"purged": True}})
            db.evaluation_runs.update_one({"_id": run["_id"]}, {"$set": {"artifacts_purged": True}})
            rs.event(db, run["_id"], "info", f"artifacts purged by retention policy ({days} days)", {}, p["_id"])
            purged += 1
    return purged


def _retention_due(db) -> bool:
    """At most one worker per hour runs the purge (atomic gate)."""
    cutoff = now() - timedelta(hours=1)
    if db.counters.find_one_and_update({"_id": "retention-gate", "last": {"$lt": cutoff}}, {"$set": {"last": now()}}):
        return True
    try:
        db.counters.insert_one({"_id": "retention-gate", "last": now()})
        return True
    except DuplicateKeyError:
        return False


def tick(db):
    """Called periodically by workers; due schedules fire exactly once thanks to idempotency keys."""
    if _retention_due(db):
        try:
            purge_expired(db)
        except Exception:  # noqa: BLE001
            log.exception("retention purge failed")
    for sch in db.schedules.find({"enabled": True, "kind": {"$in": ["interval", "nightly"]}, "next_run_at": {"$lte": now()}}):
        claimed = db.schedules.find_one_and_update(
            {"_id": sch["_id"], "next_run_at": sch["next_run_at"]},
            {"$set": {"next_run_at": next_run_time(sch)}})
        if claimed:
            _fire(db, sch, key=f"sched-{sch['_id']}-{sch['next_run_at'].isoformat()}")
