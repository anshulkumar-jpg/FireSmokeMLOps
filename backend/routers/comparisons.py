import json

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from .. import storage
from ..db import get_db, new_id, now
from ..deps import audit, get_current_user, load_owned, require_project, ser
from ..services import analytics

router = APIRouter(prefix="/api/v1", tags=["comparisons"])


class CompareIn(BaseModel):
    experiment_ids: list[str] = Field(min_length=1, max_length=20)
    dataset_version_ids: list[str] | None = None
    include_per_class: bool = False


class ComparisonIn(BaseModel):
    project_id: str
    name: str = Field(min_length=1, max_length=120)
    experiment_ids: list[str] = Field(min_length=1, max_length=20)
    dataset_version_ids: list[str] | None = None
    metric: str = "map50_95"
    notes: str = ""


def _check_exps(db, project_id, ids):
    found = db.experiments.count_documents({"_id": {"$in": ids}, "project_id": project_id})
    if found != len(set(ids)):
        raise HTTPException(404, "Unknown experiment id(s) for this project")


@router.get("/projects/{project_id}/comparisons/default")
def default_comparison(project_id: str, n: int = 3, mode: str = "latest_compatible", model_name: str | None = None,
                       user: dict = Depends(get_current_user)):
    """Latest N completed experiments. Modes: latest_compatible (default) | latest | model."""
    require_project(project_id, user)
    if mode not in ("latest_compatible", "latest", "model"):
        raise HTTPException(422, "mode must be latest_compatible, latest or model")
    exps = analytics.default_selection(get_db(), project_id, n, mode, model_name)
    return {"mode": mode, "experiment_ids": [e["_id"] for e in exps], "experiments": ser(exps)}


@router.post("/projects/{project_id}/comparisons/data")
def comparison_data(project_id: str, body: CompareIn, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    db = get_db()
    _check_exps(db, project_id, body.experiment_ids)
    return ser(analytics.compare(db, project_id, body.experiment_ids, body.dataset_version_ids, body.include_per_class))


@router.post("/projects/{project_id}/comparisons/curves")
def comparison_curves(project_id: str, body: CompareIn, user: dict = Depends(get_current_user)):
    """PR/F1 curves for the selected experiments on ONE dataset version (curves are dataset-specific)."""
    require_project(project_id, user)
    db = get_db()
    _check_exps(db, project_id, body.experiment_ids)
    if not body.dataset_version_ids or len(body.dataset_version_ids) != 1:
        raise HTTPException(422, "Select exactly one dataset version for curve comparison")
    out = []
    for eid in body.experiment_ids:
        e = db.experiments.find_one({"_id": eid})
        run = db.evaluation_runs.find_one({"experiment_id": eid, "dataset_version_id": body.dataset_version_ids[0], "status": "completed"})
        item = {"experiment_id": eid, "label": analytics.label(e), "run_id": run["_id"] if run else None, "curves": None, "confusion": None}
        if run:
            a = db.run_artifacts.find_one({"run_id": run["_id"], "kind": "curves"})
            if a:
                item["curves"] = json.loads(storage.read_bytes(a["storage_key"]))
            cm = db.confusion_matrices.find_one({"run_id": run["_id"]})
            item["confusion"] = ser(cm) if cm else None
        out.append(item)
    return out


# ---- saved comparisons -----------------------------------------------------------------------------------------

@router.post("/comparisons", status_code=201)
def save_comparison(body: ComparisonIn, request: Request, user: dict = Depends(get_current_user)):
    require_project(body.project_id, user, "ml_engineer")
    db = get_db()
    _check_exps(db, body.project_id, body.experiment_ids)
    doc = {"_id": new_id(), "project_id": body.project_id, "name": body.name, "experiment_ids": body.experiment_ids,
           "dataset_version_ids": body.dataset_version_ids, "metric": body.metric, "notes": body.notes,
           "created_by": user["_id"], "created_at": now(), "updated_at": now()}
    db.comparisons.insert_one(doc)
    audit(user, "comparison.create", body.project_id, doc["_id"], {"name": body.name}, request)
    return ser(doc)


@router.get("/projects/{project_id}/comparisons")
def list_comparisons(project_id: str, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    return ser(list(get_db().comparisons.find({"project_id": project_id}).sort("created_at", -1)))


@router.get("/comparisons/{comparison_id}")
def get_comparison(comparison_id: str, user: dict = Depends(get_current_user)):
    return ser(load_owned("comparisons", comparison_id, user))


@router.put("/comparisons/{comparison_id}")
def update_comparison(comparison_id: str, body: ComparisonIn, user: dict = Depends(get_current_user)):
    c = load_owned("comparisons", comparison_id, user, "ml_engineer")
    _check_exps(get_db(), c["project_id"], body.experiment_ids)
    get_db().comparisons.update_one({"_id": comparison_id}, {"$set": {
        "name": body.name, "experiment_ids": body.experiment_ids, "dataset_version_ids": body.dataset_version_ids,
        "metric": body.metric, "notes": body.notes, "updated_at": now()}})
    return ser(get_db().comparisons.find_one({"_id": comparison_id}))


@router.delete("/comparisons/{comparison_id}")
def delete_comparison(comparison_id: str, request: Request, user: dict = Depends(get_current_user)):
    c = load_owned("comparisons", comparison_id, user, "ml_engineer")
    get_db().comparisons.delete_one({"_id": comparison_id})
    audit(user, "comparison.delete", c["project_id"], comparison_id, {}, request)
    return {"deleted": True}
