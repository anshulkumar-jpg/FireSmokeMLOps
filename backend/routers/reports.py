import hashlib

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from .. import storage
from ..config import get_settings
from ..db import get_db, new_id, now
from ..deps import audit, get_current_user, load_owned, require_project, ser
from ..services import reports as rp

router = APIRouter(prefix="/api/v1", tags=["reports"])
CONTENT = {"json": "application/json", "csv": "text/csv", "pdf": "application/pdf"}


class ReportIn(BaseModel):
    project_id: str
    kind: str                        # run | experiment | comparison
    ids: list[str] = Field(min_length=1, max_length=20)
    format: str = "json"


@router.post("/reports", status_code=201)
def create_report(body: ReportIn, request: Request, user: dict = Depends(get_current_user)):
    project = require_project(body.project_id, user, "viewer")
    if body.kind not in ("run", "experiment", "comparison") or body.format not in CONTENT:
        raise HTTPException(422, "kind must be run|experiment|comparison and format json|csv|pdf")
    db = get_db()
    coll = {"run": "evaluation_runs", "experiment": "experiments", "comparison": "experiments"}[body.kind]
    if db[coll].count_documents({"_id": {"$in": body.ids}, "project_id": body.project_id}) != len(set(body.ids)):
        raise HTTPException(404, "Unknown id(s) for this project")
    if body.kind == "run" and db.evaluation_runs.count_documents({"_id": {"$in": body.ids}, "status": "completed"}) != len(set(body.ids)):
        raise HTTPException(409, "Reports can only be generated for completed runs")
    payload = rp.build_payload(db, project, body.kind, body.ids)
    data = {"json": rp.to_json, "csv": rp.to_csv}.get(body.format, lambda p: rp.to_pdf(db, p))(payload)
    rid = new_id()
    key = f"reports/{body.project_id}/{rid}.{body.format}"
    storage.put_bytes(key, data)
    doc = {"_id": rid, "project_id": body.project_id, "kind": body.kind, "format": body.format, "source_ids": body.ids,
           "status": "ready", "storage_key": key, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
           "metric_protocols": payload["meta"]["protocols"], "created_at": now(), "created_by": user["_id"]}
    db.reports.insert_one(doc)
    audit(user, "report.export", body.project_id, rid, {"kind": body.kind, "format": body.format, "ids": body.ids}, request)
    return _out(doc)


def _out(r: dict) -> dict:
    d = ser(r)
    d["url"] = storage.signed_url(r["storage_key"]) if r.get("storage_key") else None
    d["expires_in"] = get_settings().signed_url_ttl_seconds
    d.pop("storage_key", None)
    return d


@router.get("/reports/{report_id}")
def get_report(report_id: str, user: dict = Depends(get_current_user)):
    return _out(load_owned("reports", report_id, user))


@router.get("/projects/{project_id}/reports")
def list_reports(project_id: str, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    return [_out(r) for r in get_db().reports.find({"project_id": project_id}).sort("created_at", -1).limit(100)]
