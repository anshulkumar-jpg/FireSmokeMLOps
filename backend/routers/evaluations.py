import json

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from .. import storage
from ..config import get_settings
from ..db import get_db
from ..deps import audit, get_current_user, get_member, load_owned, require_project, ser
from ..services import runs as rs

router = APIRouter(prefix="/api/v1", tags=["evaluations"])


class BatchIn(BaseModel):
    project_id: str
    model_version_ids: list[str] = []
    dataset_version_ids: list[str] = []
    pairs: list[dict] | None = None          # explicit model/dataset pairs instead of the full matrix
    overrides: dict | None = None            # explicit run overrides (highest precedence)
    tags: list[str] = []
    notes: str = ""
    group: str | None = None
    priority: int = Field(default=0, ge=-10, le=10)
    confirm: bool = False
    idempotency_key: str | None = Field(default=None, max_length=128)


def _batch_out(db, b: dict) -> dict:
    d = ser(b)
    d["experiments"] = ser(list(db.experiments.find({"batch_id": b["_id"]}).sort("number", 1)))
    return d


@router.post("/projects/{project_id}/evaluation-estimate")
def estimate(project_id: str, body: BatchIn, user: dict = Depends(get_current_user)):
    project = require_project(project_id, user)
    db = get_db()
    pconf = db.project_configs.find_one({"project_id": project_id, "version": project["config_version"]})
    if body.pairs:
        wanted = [(p["model_version_id"], p["dataset_version_id"]) for p in body.pairs]
    else:
        wanted = [(m, d) for m in dict.fromkeys(body.model_version_ids) for d in dict.fromkeys(body.dataset_version_ids)]
    mids = {m for m, _ in wanted}
    dids = {d for _, d in wanted}
    models = {m["_id"]: m for m in db.model_versions.find({"_id": {"$in": list(mids)}, "project_id": project_id})}
    dsets = {d["_id"]: d for d in db.dataset_versions.find({"_id": {"$in": list(dids)}, "project_id": project_id})}
    problems = []
    for m, d in wanted:
        if m not in models or d not in dsets:
            problems.append({"model_version_id": m, "dataset_version_id": d, "reason": "unknown id"})
            continue
        why = rs.check_pair(pconf.get("classes") or {}, models[m], dsets[d], True)
        if why:
            problems.append({"model_version_id": m, "dataset_version_id": d, "reason": why})
    images = sum((dsets[d].get("image_count") or 0) for _, d in wanted if d in dsets)
    return {"jobs": len(wanted), "images_total": images, "problems": problems,
            "needs_confirmation": len(wanted) > rs.LARGE_BATCH, "large_batch_threshold": rs.LARGE_BATCH}


@router.post("/evaluation-batches", status_code=201)
def create_batch(body: BatchIn, request: Request, user: dict = Depends(get_current_user)):
    project = require_project(body.project_id, user, "ml_engineer")
    db = get_db()
    batch, created = rs.create_batch(
        db, user, project, body.model_version_ids, body.dataset_version_ids, body.pairs, body.overrides,
        {"tags": body.tags, "notes": body.notes, "group": body.group, "priority": body.priority},
        trigger="manual", confirm=body.confirm, idempotency_key=body.idempotency_key)
    if created:
        audit(user, "evaluation_batch.create", body.project_id, batch["_id"],
              {"jobs": batch["pairs_requested"], "models": batch["model_version_ids"]}, request)
    out = _batch_out(db, db.evaluation_batches.find_one({"_id": batch["_id"]}))
    out["created"] = created
    return out


@router.get("/projects/{project_id}/evaluation-batches")
def list_batches(project_id: str, limit: int = 50, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    return ser(list(get_db().evaluation_batches.find({"project_id": project_id}).sort("created_at", -1).limit(min(limit, 200))))


@router.get("/evaluation-batches/{batch_id}")
def get_batch(batch_id: str, user: dict = Depends(get_current_user)):
    b = load_owned("evaluation_batches", batch_id, user)
    db = get_db()
    out = _batch_out(db, b)
    out["runs"] = ser(list(db.evaluation_runs.find({"batch_id": batch_id}, {"config": 0, "classes": 0}).sort("created_at", 1)))
    return out


@router.post("/evaluation-batches/{batch_id}/cancel")
def cancel_batch(batch_id: str, request: Request, user: dict = Depends(get_current_user)):
    b = load_owned("evaluation_batches", batch_id, user, "ml_engineer")
    db = get_db()
    n = 0
    for run in db.evaluation_runs.find({"batch_id": batch_id, "status": {"$in": list(rs.ACTIVE)}}):
        rs.cancel_run(db, run, f"batch cancelled by {user['email']}")
        n += 1
    audit(user, "evaluation_batch.cancel", b["project_id"], batch_id, {"runs": n}, request)
    return {"cancelling": n}


@router.get("/projects/{project_id}/runs")
def list_runs(project_id: str, status: str | None = None, model_version_id: str | None = None,
              dataset_version_id: str | None = None, experiment_id: str | None = None, batch_id: str | None = None,
              limit: int = 100, skip: int = 0, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    q = {"project_id": project_id}
    for k, v in (("status", status), ("model_version_id", model_version_id), ("dataset_version_id", dataset_version_id),
                 ("experiment_id", experiment_id), ("batch_id", batch_id)):
        if v:
            q[k] = v
    cur = get_db().evaluation_runs.find(q, {"config": 0, "classes": 0}).sort("created_at", -1).skip(skip).limit(min(limit, 500))
    return ser(list(cur))


@router.get("/projects/{project_id}/experiments")
def list_experiments(project_id: str, status: str | None = None, q: str | None = None, limit: int = 100,
                     user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    f = {"project_id": project_id}
    if status:
        f["status"] = status
    exps = list(get_db().experiments.find(f).sort("number", -1).limit(min(limit, 500)))
    if q:
        ql = q.lower()
        exps = [e for e in exps if ql in f"run {e['number']} {e['model_name']} {e['model_version']} {' '.join(e.get('tags', []))} {e.get('group') or ''}".lower()
                or ql == str(e["number"])]
    return ser(exps)


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str, user: dict = Depends(get_current_user)):
    e = load_owned("experiments", experiment_id, user)
    out = ser(e)
    out["runs"] = ser(list(get_db().evaluation_runs.find({"experiment_id": experiment_id}, {"config": 0, "classes": 0}).sort("dataset_name", 1)))
    return out


@router.get("/runs/{run_id}")
def get_run(run_id: str, user: dict = Depends(get_current_user)):
    run = load_owned("evaluation_runs", run_id, user)
    out = ser(run)
    out["attempt_history"] = ser(list(get_db().run_attempts.find({"run_id": run_id}).sort("attempt", 1)))
    return out


@router.post("/runs/{run_id}/cancel")
def cancel(run_id: str, request: Request, user: dict = Depends(get_current_user)):
    run = load_owned("evaluation_runs", run_id, user, "ml_engineer")
    state = rs.cancel_run(get_db(), run, f"cancelled by {user['email']}")
    audit(user, "run.cancel", run["project_id"], run_id, {}, request)
    return {"state": state}


@router.post("/runs/{run_id}/retry")
def retry(run_id: str, request: Request, user: dict = Depends(get_current_user)):
    run = load_owned("evaluation_runs", run_id, user, "ml_engineer")
    rs.retry_run(get_db(), run, user)
    audit(user, "run.retry", run["project_id"], run_id, {}, request)
    return {"state": "queued"}


@router.get("/runs/{run_id}/metrics")
def metrics(run_id: str, key: str | None = None, aggregation: str | None = None, user: dict = Depends(get_current_user)):
    load_owned("evaluation_runs", run_id, user)
    q = {"run_id": run_id}
    if key:
        q["metric_key"] = key
    if aggregation:
        q["aggregation"] = aggregation
    rows = get_db().run_metrics.find(q, {"project_id": 0, "experiment_id": 0, "model_version_id": 0, "dataset_version_id": 0}).sort(
        [("metric_key", 1), ("class_id", 1)])
    return ser(list(rows))


@router.get("/runs/{run_id}/confusion-matrix")
def confusion(run_id: str, user: dict = Depends(get_current_user)):
    load_owned("evaluation_runs", run_id, user)
    cm = get_db().confusion_matrices.find_one({"run_id": run_id})
    if not cm:
        raise HTTPException(404, "No confusion matrix for this run")
    return ser(cm)


@router.get("/runs/{run_id}/curves")
def curves(run_id: str, user: dict = Depends(get_current_user)):
    load_owned("evaluation_runs", run_id, user)
    a = get_db().run_artifacts.find_one({"run_id": run_id, "kind": "curves"})
    if not a:
        raise HTTPException(404, "No curves for this run")
    return json.loads(storage.read_bytes(a["storage_key"]))


@router.get("/runs/{run_id}/artifacts")
def artifacts(run_id: str, user: dict = Depends(get_current_user)):
    load_owned("evaluation_runs", run_id, user)
    out = []
    for a in get_db().run_artifacts.find({"run_id": run_id}).sort("kind", 1):
        d = ser(a)
        d["url"] = storage.signed_url(a["storage_key"])
        d.pop("storage_key", None)
        out.append(d)
    return out


@router.get("/runs/{run_id}/events")
def events(run_id: str, limit: int = 200, user: dict = Depends(get_current_user)):
    load_owned("evaluation_runs", run_id, user)
    return ser(list(get_db().run_events.find({"run_id": run_id}).sort("ts", 1).limit(min(limit, 1000))))


@router.get("/runs/{run_id}/log")
def log(run_id: str, tail: int = 20000, user: dict = Depends(get_current_user)):
    run = load_owned("evaluation_runs", run_id, user)
    a = get_db().run_artifacts.find_one({"run_id": run_id, "kind": "log"})
    text = ""
    if a:
        text = storage.read_bytes(a["storage_key"]).decode(errors="replace")
    else:  # live log of the running attempt
        p = get_settings().jobs_root / run_id / f"attempt-{run.get('current_attempt', 1)}" / "job.log"
        if p.exists():
            text = p.read_text(errors="replace")
    return {"log": text[-min(tail, 200000):]}


@router.get("/model-versions/{version_id}/runs")
def version_runs(version_id: str, limit: int = 100, user: dict = Depends(get_current_user)):
    load_owned("model_versions", version_id, user)
    return ser(list(get_db().evaluation_runs.find({"model_version_id": version_id}, {"config": 0, "classes": 0}).sort("created_at", -1).limit(limit)))
