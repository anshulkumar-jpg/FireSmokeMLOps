from fastapi import APIRouter, Depends, HTTPException

from ..db import get_db
from ..deps import get_current_user, require_project, ser
from ..services import analytics as an
from ..services.runs import ACTIVE

router = APIRouter(prefix="/api/v1/projects/{project_id}", tags=["analytics"])


def _cfg(db, p):
    return db.project_configs.find_one({"project_id": p["_id"], "version": p["config_version"]})


@router.get("/overview")
def overview(project_id: str, user: dict = Depends(get_current_user)):
    p = require_project(project_id, user)
    db = get_db()
    cfg = _cfg(db, p)
    metric = cfg.get("ranking_metric", "map50_95")
    best = an.best_experiment(db, project_id, metric)
    tested = len(db.evaluation_runs.distinct("dataset_version_id", {"project_id": project_id, "status": "completed"}))
    available = db.dataset_versions.count_documents({"project_id": project_id, "status": "valid", "archived": False})
    run_counts = {r["_id"]: r["n"] for r in db.evaluation_runs.aggregate(
        [{"$match": {"project_id": project_id}}, {"$group": {"_id": "$status", "n": {"$sum": 1}}}])}
    warn = []
    for d in db.dataset_versions.find({"project_id": project_id, "archived": False}):
        rep = d.get("report") or {}
        if d["status"] == "invalid":
            warn.append({"kind": "dataset_invalid", "message": f"{d['name']}:{d['version']} failed validation: {'; '.join(rep.get('errors', [])[:2])}"})
        elif rep.get("warnings"):
            warn.append({"kind": "dataset_warning", "message": f"{d['name']}:{d['version']}: {rep['warnings'][0]}"})
    failed = list(db.evaluation_runs.find({"project_id": project_id, "status": "failed"}, {"config": 0, "classes": 0}).sort("finished_at", -1).limit(10))
    regress = list(db.alerts.find({"project_id": project_id, "kind": "regression", "resolved": {"$ne": True}}).sort("created_at", -1).limit(10))
    trend = trends(project_id, metric, user)
    return {
        "models": db.model_versions.count_documents({"project_id": project_id}),
        "models_enabled": db.model_versions.count_documents({"project_id": project_id, "enabled": True}),
        "completed_runs": run_counts.get("completed", 0), "running_runs": sum(run_counts.get(s, 0) for s in ACTIVE),
        "failed_runs": run_counts.get("failed", 0), "ranking_metric": metric,
        "best": {"label": an.label(best["experiment"]), "experiment_id": best["experiment"]["_id"], "score": best["score"],
                 "datasets": best["datasets"]} if best else None,
        "dataset_coverage": {"tested": tested, "available": available},
        "recent_runs": ser(list(db.evaluation_runs.find({"project_id": project_id}, {"config": 0, "classes": 0}).sort("created_at", -1).limit(10))),
        "trend": trend, "warnings": warn[:15], "failed": ser(failed), "regressions": ser(regress),
    }


@router.get("/analytics/trends")
def trends(project_id: str, metric: str = "map50_95", user: dict = Depends(get_current_user)):
    """Per-experiment macro mean of a metric (chronological) plus per-dataset series."""
    require_project(project_id, user)
    db = get_db()
    points, per_dataset = [], {}
    for e in sorted(an.completed_experiments(db, project_id), key=lambda x: x["number"]):
        runs = list(db.evaluation_runs.find({"experiment_id": e["_id"], "status": "completed"}, {"summary": 1, "dataset_name": 1}))
        vals = [r["summary"].get(metric) for r in runs if r["summary"].get(metric) is not None]
        if not vals:
            continue
        points.append({"experiment_id": e["_id"], "number": e["number"], "label": an.label(e), "model": f"{e['model_name']} {e['model_version']}",
                       "value": sum(vals) / len(vals), "datasets": len(vals), "created_at": e["created_at"]})
        for r in runs:
            if r["summary"].get(metric) is not None:
                per_dataset.setdefault(r["dataset_name"], []).append({"number": e["number"], "value": r["summary"][metric]})
    return {"metric": metric, "points": ser(points), "per_dataset": per_dataset}


@router.get("/analytics/heatmap")
def heatmap(project_id: str, metric: str = "map50_95", user: dict = Depends(get_current_user)):
    """Model-version x dataset-version matrix from the latest completed run of each pair. Missing = null."""
    require_project(project_id, user)
    db = get_db()
    latest = an.latest_completed_runs(db, project_id)
    mids = list(dict.fromkeys(m for m, _ in latest))
    dids = list(dict.fromkeys(d for _, d in latest))
    mvs = {m["_id"]: m for m in db.model_versions.find({"_id": {"$in": mids}})}
    dvs = {d["_id"]: d for d in db.dataset_versions.find({"_id": {"$in": dids}})}
    cells = [{"model_version_id": m, "dataset_version_id": d, "run_id": r["_id"], "value": r["summary"].get(metric),
              "images": r.get("dataset_images"), "instances": r.get("dataset_instances")} for (m, d), r in latest.items()]
    return {"metric": metric, "lower_is_better": metric in an.LOWER_IS_BETTER,
            "models": [{"id": m, "label": f"{mvs[m]['name']} {mvs[m]['version']}"} for m in mids if m in mvs],
            "datasets": [{"id": d, "label": f"{dvs[d]['name']} {dvs[d]['version']}"} for d in dids if d in dvs],
            "cells": cells}


@router.get("/analytics/tradeoff")
def tradeoff(project_id: str, metric: str = "map50_95", user: dict = Depends(get_current_user)):
    """Accuracy vs latency / size / memory per model version (macro mean across its latest runs)."""
    require_project(project_id, user)
    db = get_db()
    latest = an.latest_completed_runs(db, project_id)
    by_model = {}
    for (m, _), r in latest.items():
        by_model.setdefault(m, []).append(r)
    mvs = {m["_id"]: m for m in db.model_versions.find({"_id": {"$in": list(by_model)}})}
    out = []
    for m, rs in by_model.items():
        def mean(k):
            v = [r["summary"][k] for r in rs if r["summary"].get(k) is not None]
            return sum(v) / len(v) if v else None
        mv = mvs.get(m)
        if not mv:
            continue
        out.append({"model_version_id": m, "label": f"{mv['name']} {mv['version']}", "datasets": len(rs), "metric": mean(metric),
                    "latency_ms": mean("latency_total_ms"), "throughput_ips": mean("throughput_ips"),
                    "peak_gpu_mb": mean("peak_gpu_mb"), "num_params": mean("num_params") or mv.get("num_params"),
                    "size_mb": mv["size_bytes"] / 1e6, "duration_s": mean("eval_duration_s")})
    return {"metric": metric, "points": out}


@router.get("/analytics/errors")
def errors(project_id: str, experiment_ids: str, user: dict = Depends(get_current_user)):
    """False positive / false negative counts per dataset for selected experiments."""
    require_project(project_id, user)
    ids = [i for i in experiment_ids.split(",") if i]
    db = get_db()
    out = []
    for r in db.evaluation_runs.find({"project_id": project_id, "experiment_id": {"$in": ids}, "status": "completed"}, {"config": 0, "classes": 0}):
        s = r["summary"]
        out.append({"experiment_id": r["experiment_id"], "run_id": r["_id"], "model": f"{r['model_name']} {r['model_version']}",
                    "dataset": f"{r['dataset_name']} {r['dataset_version']}", "false_negatives": s.get("cm_false_negatives"),
                    "false_positives": s.get("cm_false_positives"), "missed": s.get("cm_missed_objects"),
                    "background_fp": s.get("cm_background_false_positives"), "class_confusions": s.get("cm_class_confusions"),
                    "image_fpr": s.get("image_false_positive_rate")})
    return out


@router.get("/analytics/distribution")
def distribution(project_id: str, metric: str = "map50_95", user: dict = Depends(get_current_user)):
    """Dataset-wise distribution of a metric per model version + evaluation duration distribution."""
    require_project(project_id, user)
    db = get_db()
    latest = an.latest_completed_runs(db, project_id)
    by_model = {}
    for (m, _), r in latest.items():
        by_model.setdefault(f"{r['model_name']} {r['model_version']}", []).append(
            {"dataset": f"{r['dataset_name']} {r['dataset_version']}", "value": r["summary"].get(metric),
             "duration_s": r["summary"].get("eval_duration_s"), "latency_ms": r["summary"].get("latency_total_ms")})
    return {"metric": metric, "models": by_model}


@router.get("/alerts")
def list_alerts(project_id: str, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    return ser(list(get_db().alerts.find({"project_id": project_id}).sort("created_at", -1).limit(200)))


@router.post("/alerts/{alert_id}/resolve")
def resolve_alert(project_id: str, alert_id: str, user: dict = Depends(get_current_user)):
    require_project(project_id, user, "ml_engineer")
    r = get_db().alerts.update_one({"_id": alert_id, "project_id": project_id}, {"$set": {"resolved": True}})
    if not r.matched_count:
        raise HTTPException(404, "Alert not found")
    return {"resolved": True}
