"""Comparison and analytics queries over stored (immutable) results."""
from collections import defaultdict

from ..db import get_db
from . import config_resolver as cr

PRIMARY_METRICS = ["map50_95", "map50", "precision", "recall", "f1", "precision_fixed", "recall_fixed", "f1_fixed",
                   "latency_total_ms", "throughput_ips", "peak_gpu_mb", "image_accuracy", "cm_false_negatives",
                   "cm_false_positives"]
LOWER_IS_BETTER = {"latency_total_ms", "latency_inference_ms", "peak_gpu_mb", "peak_ram_mb", "cm_false_negatives",
                   "cm_false_positives", "image_false_positive_rate", "eval_duration_s", "num_params"}
CLASS_KEYS = ("ap50", "ap50_95", "precision_fixed", "recall_fixed", "f1_fixed", "cm_missed", "cm_background_fp")
PROTOCOL_FIELDS = ("protocol_version", "image_size", "confidence_threshold", "operating_confidence",
                   "nms_iou_threshold", "max_detections")


def completed_experiments(db, project_id: str, query: dict | None = None) -> list[dict]:
    q = {"project_id": project_id, "status": "completed"}
    q.update(query or {})
    return list(db.experiments.find(q).sort("number", -1))


def default_selection(db, project_id: str, n: int = 3, mode: str = "latest_compatible", model_name: str | None = None,
                      dataset_version_ids: list[str] | None = None) -> list[dict]:
    """Latest N completed experiments. `latest_compatible` keeps only those sharing the newest protocol."""
    q = {}
    if mode == "model" and model_name:
        q["model_name"] = model_name
    if dataset_version_ids:
        q["dataset_version_ids"] = {"$all": dataset_version_ids}
    exps = completed_experiments(db, project_id, q)
    if mode == "latest_compatible" and exps:
        key = exps[0]["protocol_key"]
        exps = [e for e in exps if e["protocol_key"] == key]
    return exps[:max(1, min(n, 20))]


def label(e: dict) -> str:
    return f"Run {e['number']} · {e['model_name']} {e['model_version']}"


def _runs(db, exp_ids, ds_filter=None):
    q = {"experiment_id": {"$in": exp_ids}}
    if ds_filter:
        q["dataset_version_id"] = {"$in": ds_filter}
    return list(db.evaluation_runs.find(q, {"classes": 0}))


def compare(db, project_id: str, experiment_ids: list[str], dataset_version_ids: list[str] | None = None,
            include_per_class: bool = False) -> dict:
    exps = {e["_id"]: e for e in db.experiments.find({"_id": {"$in": experiment_ids}, "project_id": project_id})}
    ordered = [exps[i] for i in experiment_ids if i in exps]
    runs = _runs(db, [e["_id"] for e in ordered], dataset_version_ids)
    by_exp = defaultdict(dict)
    for r in runs:
        by_exp[r["experiment_id"]][r["dataset_version_id"]] = r
    ds_ids = list(dict.fromkeys(r["dataset_version_id"] for r in runs))
    dsets = {d["_id"]: d for d in db.dataset_versions.find({"_id": {"$in": ds_ids}})}

    # ---- warnings ---------------------------------------------------------------------------------------------
    warnings = []
    protos = {e["_id"]: e["protocol_key"] for e in ordered}
    if len(set(protos.values())) > 1:
        diffs = _config_diffs(runs)
        warnings.append({"level": "warning", "code": "protocol_mismatch",
                         "message": "Runs use different evaluation protocols or class mappings; metrics are not directly "
                                    "comparable." + (f" Differing settings: {', '.join(diffs)}." if diffs else "")})
    exp_classes = {}
    for e in ordered:
        mv = db.model_versions.find_one({"_id": e["model_version_id"]}, {"classes": 1})
        exp_classes[e["_id"]] = cr.normalize_classes((mv or {}).get("classes", {}))
    if len({tuple(sorted(c.items())) for c in exp_classes.values()}) > 1:
        warnings.append({"level": "warning", "code": "class_mismatch",
                         "message": "Selected runs were produced by models with different class mappings."})
    by_logical = defaultdict(set)
    for did in ds_ids:
        by_logical[dsets[did]["dataset_id"]].add(did)
    for logical, vs in by_logical.items():
        if len(vs) > 1:
            nm = dsets[next(iter(vs))]["name"]
            warnings.append({"level": "warning", "code": "dataset_version_mismatch",
                             "message": f"Dataset '{nm}' appears in multiple versions; compare models on the same version for direct claims."})
    for e in ordered:
        c = e.get("counts", {})
        if c.get("failed") or c.get("cancelled"):
            warnings.append({"level": "info", "code": "incomplete_experiment",
                             "message": f"{label(e)} has {c.get('failed', 0)} failed / {c.get('cancelled', 0)} cancelled dataset runs."})
        missing = [dsets[d]["name"] for d in ds_ids if d not in by_exp.get(e["_id"], {})]
        if missing:
            warnings.append({"level": "info", "code": "missing_runs",
                             "message": f"{label(e)} has no result for: {', '.join(missing)} (shown as unavailable)."})

    # ---- cells --------------------------------------------------------------------------------------------------
    cells = {e["_id"]: {} for e in ordered}
    run_ids = []
    for e in ordered:
        for did, r in by_exp.get(e["_id"], {}).items():
            run_ids.append(r["_id"])
            cells[e["_id"]][did] = {"run_id": r["_id"], "status": r["status"], "metrics": r.get("summary") or {},
                                    "images": r.get("dataset_images"), "instances": r.get("dataset_instances"),
                                    "error": r.get("error")}
    per_class = {}
    if include_per_class and run_ids:
        for m in db.run_metrics.find({"run_id": {"$in": run_ids}, "aggregation": "class", "metric_key": {"$in": list(CLASS_KEYS)}}):
            per_class.setdefault(m["run_id"], {}).setdefault(m["class_name"], {})[m["metric_key"]] = m["value"]

    # ---- aggregates (macro over datasets common to ALL selected experiments, only if comparable) ------------------
    common = [d for d in ds_ids if all(d in by_exp.get(e["_id"], {}) and by_exp[e["_id"]][d]["status"] == "completed" for e in ordered)]
    comparable = len(set(protos.values())) <= 1
    aggregates = {e["_id"]: {} for e in ordered}
    agg_note = f"macro mean over {len(common)} dataset(s) evaluated by every selected run"
    if comparable and common:
        for e in ordered:
            for k in PRIMARY_METRICS + ["map75", "latency_inference_ms", "num_params", "eval_duration_s"]:
                vals = [cells[e["_id"]][d]["metrics"].get(k) for d in common]
                vals = [v for v in vals if v is not None]
                aggregates[e["_id"]][k] = sum(vals) / len(vals) if len(vals) == len(common) else None
    elif not comparable:
        agg_note = "aggregate withheld: runs are not protocol-compatible"
    elif not common:
        agg_note = "aggregate unavailable: no dataset was evaluated by every selected run"

    return {
        "experiments": [{"id": e["_id"], "number": e["number"], "label": label(e), "model_name": e["model_name"],
                         "model_version": e["model_version"], "model_version_id": e["model_version_id"],
                         "protocol_key": e["protocol_key"], "status": e["status"], "tags": e.get("tags", []),
                         "created_at": e["created_at"], "counts": e.get("counts", {})} for e in ordered],
        "datasets": [{"id": d, "dataset_id": dsets[d]["dataset_id"], "name": dsets[d]["name"], "version": dsets[d]["version"],
                      "images": dsets[d].get("image_count"), "instances": dsets[d].get("annotation_count"),
                      "kind": dsets[d].get("kind", "test")} for d in ds_ids],
        "cells": cells, "aggregates": aggregates, "aggregate_note": agg_note, "common_datasets": common,
        "comparable": comparable, "warnings": warnings, "per_class": per_class,
        "lower_is_better": sorted(LOWER_IS_BETTER),
    }


def _config_diffs(runs: list[dict]) -> list[str]:
    diffs = []
    for f in PROTOCOL_FIELDS:
        vals = {str(r["config"].get(f)) for r in runs}
        if len(vals) > 1:
            diffs.append(f"{f} ({', '.join(sorted(vals))})")
    return diffs


def latest_completed_runs(db, project_id: str):
    """Latest completed run per (model_version, dataset_version)."""
    latest = {}
    for r in db.evaluation_runs.find({"project_id": project_id, "status": "completed"}, {"config": 0, "classes": 0}).sort("finished_at", 1):
        latest[(r["model_version_id"], r["dataset_version_id"])] = r
    return latest


def ranking_value(summary: dict, metric: str):
    return summary.get(metric)


def best_experiment(db, project_id: str, metric: str):
    """Best fully-completed experiment by macro mean of the ranking metric over its datasets."""
    best = None
    for e in completed_experiments(db, project_id):
        vals = [r["summary"].get(metric) for r in db.evaluation_runs.find({"experiment_id": e["_id"], "status": "completed"})]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        score = sum(vals) / len(vals)
        if best is None or score > best["score"]:
            best = {"experiment": e, "score": score, "datasets": len(vals)}
    return best
