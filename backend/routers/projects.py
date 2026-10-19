import re

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError

from .. import storage
from ..db import get_db, new_id, now
from ..deps import ROLES, audit, get_current_user, get_member, require_project, ser
from ..services import config_resolver as cr

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])

PROJECT_OWNED = ["project_members", "project_configs", "models", "model_versions", "datasets", "dataset_versions",
                 "evaluation_configs", "evaluation_batches", "experiments", "evaluation_runs", "run_attempts",
                 "run_metrics", "confusion_matrices", "run_artifacts", "run_events", "comparisons", "reports",
                 "schedules", "alerts", "audit_logs"]


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "project"


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    task: str = "detect"
    classes: dict[str, str] | list[str] | None = None


class ConfigIn(BaseModel):
    task: str | None = None
    classes: dict[str, str] | list[str] | None = None
    ranking_metric: str | None = None
    evaluation: dict | None = None
    alerts: dict | None = None
    quality_gates: dict | None = None
    retention_days: int | None = None
    auto_evaluate_new_models: bool | None = None
    note: str | None = None


class MemberIn(BaseModel):
    email: str
    role: str = "viewer"


def _new_config(project_id, user, base: dict | None, patch: dict, version: int):
    cfg = {
        "task": "detect", "classes": {}, "ranking_metric": "map50_95", "evaluation": {},
        "alerts": dict(cr.DEFAULT_ALERTS), "quality_gates": dict(cr.DEFAULT_GATES),
        "retention_days": None, "auto_evaluate_new_models": False,
    }
    if base:
        for k in cfg:
            cfg[k] = base.get(k, cfg[k])
    for k, v in patch.items():
        if v is None or k == "note":
            continue
        if k == "classes":
            v = cr.normalize_classes(v)
        elif k == "evaluation":
            v = {**cfg["evaluation"], **cr.clean_overrides(v)}
        elif k in ("alerts", "quality_gates"):
            v = {**cfg[k], **v}
        cfg[k] = v
    if cfg["ranking_metric"] not in cr.RANKING_METRICS:
        raise HTTPException(422, f"ranking_metric must be one of {cr.RANKING_METRICS}")
    if cfg["task"] not in ("detect", "classify", "segment", "other"):
        raise HTTPException(422, "unsupported task")
    errs = cr.validate_eval(cr.resolve(cfg["evaluation"], None, None))
    if errs:
        raise HTTPException(422, errs)
    return {"_id": new_id(), "project_id": project_id, "version": version, "created_at": now(),
            "created_by": user["_id"], "note": patch.get("note"), **cfg}


def _with_config(p: dict) -> dict:
    out = ser(p)
    cfg = get_db().project_configs.find_one({"project_id": p["_id"], "version": p["config_version"]})
    out["config"] = ser(cfg)
    m = get_db().project_members.find_one({"project_id": p["_id"]})
    return out


@router.post("", status_code=201)
def create_project(body: ProjectIn, request: Request, user: dict = Depends(get_current_user)):
    db = get_db()
    pid = new_id()
    slug = slugify(body.name)
    proj = {"_id": pid, "name": body.name.strip(), "slug": slug, "description": body.description,
            "owner_id": user["_id"], "archived": False, "config_version": 1,
            "created_at": now(), "updated_at": now()}
    try:
        db.projects.insert_one(proj)
    except DuplicateKeyError:
        proj["slug"] = f"{slug}-{pid[:6]}"
        db.projects.insert_one(proj)
    cfg = _new_config(pid, user, None, {"task": body.task, "classes": body.classes or {}}, 1)
    db.project_configs.insert_one(cfg)
    db.project_members.insert_one({"_id": new_id(), "project_id": pid, "user_id": user["_id"],
                                   "email": user["email"], "role": "owner", "added_at": now()})
    audit(user, "project.create", pid, pid, {"name": body.name}, request)
    return _with_config(proj)


@router.get("")
def list_projects(include_archived: bool = False, user: dict = Depends(get_current_user)):
    db = get_db()
    ids = [m["project_id"] for m in db.project_members.find({"user_id": user["_id"]})]
    q = {"_id": {"$in": ids}}
    if not include_archived:
        q["archived"] = False
    out = []
    for p in db.projects.find(q).sort("created_at", -1):
        d = ser(p)
        d["role"] = next(m["role"] for m in db.project_members.find({"project_id": p["_id"], "user_id": user["_id"]}))
        out.append(d)
    return out


@router.get("/{project_id}")
def get_project(project_id: str, user: dict = Depends(get_current_user)):
    p = require_project(project_id, user)
    out = _with_config(p)
    out["role"] = get_member(project_id, user)["role"]
    return out


@router.patch("/{project_id}")
def update_project(project_id: str, body: dict, request: Request, user: dict = Depends(get_current_user)):
    p = require_project(project_id, user, "admin")
    upd = {k: body[k] for k in ("name", "description") if k in body and isinstance(body[k], str) and body[k].strip()}
    if "archived" in body:
        upd["archived"] = bool(body["archived"])
    if not upd:
        raise HTTPException(422, "nothing to update")
    upd["updated_at"] = now()
    get_db().projects.update_one({"_id": project_id}, {"$set": upd})
    audit(user, "project.update", project_id, project_id, upd, request)
    return _with_config(get_db().projects.find_one({"_id": project_id}))


@router.post("/{project_id}/config", status_code=201)
def new_config_version(project_id: str, body: ConfigIn, request: Request, user: dict = Depends(get_current_user)):
    """Config is versioned: changing classes/protocol never rewrites the meaning of old runs."""
    p = require_project(project_id, user, "admin")
    db = get_db()
    base = db.project_configs.find_one({"project_id": project_id, "version": p["config_version"]})
    cfg = _new_config(project_id, user, base, body.model_dump(exclude_unset=True), p["config_version"] + 1)
    db.project_configs.insert_one(cfg)
    db.projects.update_one({"_id": project_id}, {"$set": {"config_version": cfg["version"], "updated_at": now()}})
    audit(user, "project.config_version", project_id, project_id, {"version": cfg["version"]}, request)
    return ser(cfg)


@router.get("/{project_id}/config/history")
def config_history(project_id: str, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    return ser(list(get_db().project_configs.find({"project_id": project_id}).sort("version", -1)))


@router.delete("/{project_id}")
def delete_project(project_id: str, confirm: str, request: Request, user: dict = Depends(get_current_user)):
    p = require_project(project_id, user, "owner")
    if confirm != p["name"]:
        raise HTTPException(422, "confirm must equal the project name")
    db = get_db()
    for c in PROJECT_OWNED:
        if c != "audit_logs":
            db[c].delete_many({"project_id": project_id})
    db.jobs.delete_many({"project_id": project_id})
    for bucket in ("models", "datasets", "artifacts", "reports", "manifests", "quarantine"):
        storage.delete_prefix(f"{bucket}/{project_id}")
    db.projects.delete_one({"_id": project_id})
    audit(user, "project.delete", project_id, project_id, {"name": p["name"]}, request)
    return {"deleted": True}


# ---- members -------------------------------------------------------------------------------------------------

@router.get("/{project_id}/members")
def list_members(project_id: str, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    return ser(list(get_db().project_members.find({"project_id": project_id})))


@router.put("/{project_id}/members")
def upsert_member(project_id: str, body: MemberIn, request: Request, user: dict = Depends(get_current_user)):
    require_project(project_id, user, "admin")
    if body.role not in ROLES:
        raise HTTPException(422, f"role must be one of {list(ROLES)}")
    my_role = get_member(project_id, user)["role"]
    if body.role == "owner" and my_role != "owner":
        raise HTTPException(403, "Only an owner can grant owner")
    db = get_db()
    target = db.users.find_one({"email": body.email.strip().lower()})
    if not target:
        raise HTTPException(404, "No user with that email (they must register first)")
    existing = db.project_members.find_one({"project_id": project_id, "user_id": target["_id"]})
    if existing and existing["role"] == "owner" and my_role != "owner":
        raise HTTPException(403, "Only an owner can change an owner")
    if existing and existing["role"] == "owner" and body.role != "owner":
        if db.project_members.count_documents({"project_id": project_id, "role": "owner"}) < 2:
            raise HTTPException(409, "Project must keep at least one owner")
    db.project_members.update_one(
        {"project_id": project_id, "user_id": target["_id"]},
        {"$set": {"role": body.role, "email": target["email"]},
         "$setOnInsert": {"_id": new_id(), "added_at": now()}}, upsert=True)
    audit(user, "member.upsert", project_id, target["_id"], {"role": body.role}, request)
    return ser(db.project_members.find_one({"project_id": project_id, "user_id": target["_id"]}))


@router.delete("/{project_id}/members/{user_id}")
def remove_member(project_id: str, user_id: str, request: Request, user: dict = Depends(get_current_user)):
    require_project(project_id, user, "admin")
    db = get_db()
    m = db.project_members.find_one({"project_id": project_id, "user_id": user_id})
    if not m:
        raise HTTPException(404, "Member not found")
    if m["role"] == "owner":
        if get_member(project_id, user)["role"] != "owner":
            raise HTTPException(403, "Only an owner can remove an owner")
        if db.project_members.count_documents({"project_id": project_id, "role": "owner"}) < 2:
            raise HTTPException(409, "Project must keep at least one owner")
    db.project_members.delete_one({"_id": m["_id"]})
    audit(user, "member.remove", project_id, user_id, {}, request)
    return {"removed": True}


@router.get("/{project_id}/audit")
def audit_log(project_id: str, limit: int = 100, user: dict = Depends(get_current_user)):
    require_project(project_id, user, "admin")
    return ser(list(get_db().audit_logs.find({"project_id": project_id}).sort("ts", -1).limit(min(limit, 500))))
