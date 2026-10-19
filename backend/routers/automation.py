from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from ..db import get_db, new_id, now
from ..deps import audit, get_current_user, load_owned, require_project, ser
from ..services import automation as au

router = APIRouter(prefix="/api/v1", tags=["automation"])


class ScheduleIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    kind: str                                   # interval | nightly | on_new_dataset
    interval_minutes: int | None = Field(default=None, ge=5, le=60 * 24 * 30)
    at_time: str | None = None                  # HH:MM (UTC) for nightly
    model_selection: str | list[str] = "approved"   # approved | enabled | [ids]
    dataset_selection: str | list[str] = "all_test"
    overrides: dict | None = None
    enabled: bool = True


class PromoteIn(BaseModel):
    note: str = ""


def _validate(body: ScheduleIn):
    if body.kind not in ("interval", "nightly", "on_new_dataset"):
        raise HTTPException(422, "kind must be interval, nightly or on_new_dataset")
    if body.kind == "interval" and not body.interval_minutes:
        raise HTTPException(422, "interval_minutes is required for interval schedules")
    if body.kind == "nightly":
        try:
            h, m = (int(x) for x in (body.at_time or "02:00").split(":"))
            assert 0 <= h < 24 and 0 <= m < 60
        except (ValueError, AssertionError):
            raise HTTPException(422, "at_time must be HH:MM")
    if isinstance(body.model_selection, str) and body.model_selection not in ("approved", "enabled"):
        raise HTTPException(422, "model_selection must be approved, enabled or a list of ids")
    if isinstance(body.dataset_selection, str) and body.dataset_selection != "all_test":
        raise HTTPException(422, "dataset_selection must be all_test or a list of ids")


@router.post("/projects/{project_id}/schedules", status_code=201)
def create_schedule(project_id: str, body: ScheduleIn, request: Request, user: dict = Depends(get_current_user)):
    require_project(project_id, user, "admin")
    _validate(body)
    doc = {"_id": new_id(), "project_id": project_id, **body.model_dump(), "created_by": user["_id"], "created_at": now(),
           "last_run_at": None, "last_batch_id": None}
    doc["next_run_at"] = au.next_run_time(doc)
    get_db().schedules.insert_one(doc)
    audit(user, "schedule.create", project_id, doc["_id"], {"name": body.name, "kind": body.kind}, request)
    return ser(doc)


@router.get("/projects/{project_id}/schedules")
def list_schedules(project_id: str, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    return ser(list(get_db().schedules.find({"project_id": project_id}).sort("created_at", -1)))


@router.put("/schedules/{schedule_id}")
def update_schedule(schedule_id: str, body: ScheduleIn, request: Request, user: dict = Depends(get_current_user)):
    s = load_owned("schedules", schedule_id, user, "admin")
    _validate(body)
    upd = body.model_dump()
    upd["next_run_at"] = au.next_run_time({**s, **upd}) if body.enabled else None
    get_db().schedules.update_one({"_id": schedule_id}, {"$set": upd})
    audit(user, "schedule.update", s["project_id"], schedule_id, {"enabled": body.enabled}, request)
    return ser(get_db().schedules.find_one({"_id": schedule_id}))


@router.delete("/schedules/{schedule_id}")
def delete_schedule(schedule_id: str, request: Request, user: dict = Depends(get_current_user)):
    s = load_owned("schedules", schedule_id, user, "admin")
    get_db().schedules.delete_one({"_id": schedule_id})
    audit(user, "schedule.delete", s["project_id"], schedule_id, {}, request)
    return {"deleted": True}


@router.post("/schedules/{schedule_id}/run-now")
def run_now(schedule_id: str, request: Request, user: dict = Depends(get_current_user)):
    s = load_owned("schedules", schedule_id, user, "ml_engineer")
    batch = au._fire(get_db(), s, key=None)
    if not batch:
        raise HTTPException(409, "Nothing to evaluate: no compatible model/dataset pairs match this schedule")
    audit(user, "schedule.run_now", s["project_id"], schedule_id, {"batch": batch["_id"]}, request)
    return {"batch_id": batch["_id"]}


# ---- quality gates / promotion ---------------------------------------------------------------------------------

@router.get("/model-versions/{version_id}/gates")
def gates(version_id: str, user: dict = Depends(get_current_user)):
    mv = load_owned("model_versions", version_id, user)
    return ser(au.evaluate_gates(get_db(), mv))


@router.post("/model-versions/{version_id}/promote")
def promote(version_id: str, body: PromoteIn, request: Request, user: dict = Depends(get_current_user)):
    """Promotion is a deliberate, audited admin action; it never happens just because a score is highest."""
    mv = load_owned("model_versions", version_id, user, "admin")
    db = get_db()
    if mv["status"] != "approved":
        raise HTTPException(409, "Only approved model versions can be promoted (approval is a separate action)")
    report = au.evaluate_gates(db, mv)
    if not report["passed"]:
        raise HTTPException(409, {"error": "quality gates not satisfied", "gates": jsonable_encoder(ser(report))})
    db.model_versions.update_many({"model_id": mv["model_id"], "stage": "production"}, {"$set": {"stage": "previous"}})
    db.model_versions.update_one({"_id": version_id}, {"$set": {
        "stage": "production", "promoted_at": now(), "promoted_by": user["_id"], "promotion_note": body.note,
        "promotion_gate_report": report}})
    audit(user, "model_version.promote", mv["project_id"], version_id, {"note": body.note}, request)
    return ser(db.model_versions.find_one({"_id": version_id}, {"storage_key": 0}))
