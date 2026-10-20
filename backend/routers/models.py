import os
import re
import tempfile
from pathlib import Path

import yaml
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError

from .. import storage
from ..config import REPO_ROOT, get_settings
from ..db import get_db, new_id, now
from ..deps import audit, get_current_user, get_member, load_owned, require_project, ser
from ..services import config_resolver as cr
from ..services.sandbox import inspect_model
from evaluator.pickle_scan import scan_checkpoint

router = APIRouter(prefix="/api/v1", tags=["models"])
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
STATUSES = ("pending", "approved", "rejected", "deprecated")


class ModelIn(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = ""
    tags: list[str] = []


class VersionPatch(BaseModel):
    enabled: bool | None = None
    status: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    overrides: dict | None = None


def _get_or_create_model(project_id: str, name: str, user: dict, description="", tags=None) -> dict:
    db = get_db()
    if not NAME_RE.match(name):
        raise HTTPException(422, "name must match [A-Za-z0-9_.-] and start alphanumeric (max 64)")
    m = db.models.find_one({"project_id": project_id, "name": name})
    if m:
        return m
    m = {"_id": new_id(), "project_id": project_id, "name": name, "description": description, "tags": tags or [],
         "created_at": now(), "created_by": user["_id"]}
    try:
        db.models.insert_one(m)
    except DuplicateKeyError:
        return db.models.find_one({"project_id": project_id, "name": name})
    return m


def finalize_inspection(version_id: str):
    """Background task: sandboxed load of the checkpoint to learn class names / params."""
    db = get_db()
    v = db.model_versions.find_one({"_id": version_id})
    if not v:
        return
    res = inspect_model(storage.resolve_key(v["storage_key"]))
    if res.get("ok"):
        classes = cr.normalize_classes(res["names"])
        upd = {"load_status": "loaded", "classes": classes, "num_params": res.get("num_params"),
               "task": res.get("task"), "load_error": None}
        if not v.get("imgsz") and res.get("imgsz"):
            upd["imgsz"] = res["imgsz"]
    else:
        upd = {"load_status": "failed", "load_error": res.get("error")}
    db.model_versions.update_one({"_id": version_id}, {"$set": upd})
    # first model adopts class mapping into the project (versioned, audited)
    if res.get("ok"):
        p = db.projects.find_one({"_id": v["project_id"]})
        cfg = db.project_configs.find_one({"project_id": p["_id"], "version": p["config_version"]})
        if p and cfg and not cfg.get("classes"):
            new = {**{k: x for k, x in cfg.items() if k not in ("_id",)},
                   "version": cfg["version"] + 1, "classes": classes, "created_at": now(),
                   "note": f"classes adopted from first model {v['name']}:{v['version']}"}
            new["_id"] = new_id()
            try:
                db.project_configs.insert_one(new)
                db.projects.update_one({"_id": p["_id"]}, {"$set": {"config_version": new["version"]}})
                audit(None, "project.classes_adopted", p["_id"], version_id, {"classes": classes})
            except DuplicateKeyError:
                pass
    try:
        from ..services import automation
        automation.on_model_version_ready(version_id)
    except ImportError:
        pass


def register_checkpoint(project_id: str, user: dict, model_name: str, version: str, src: Path, meta: dict,
                        move: bool, source: str) -> dict:
    """Validate and store a checkpoint as an immutable model version."""
    db = get_db()
    s = get_settings()
    if not NAME_RE.match(version):
        raise HTTPException(422, "version must match [A-Za-z0-9_.-]")
    size = src.stat().st_size
    if size == 0 or size > s.max_model_bytes:
        raise HTTPException(413, f"checkpoint size must be between 1 byte and {s.max_model_bytes} bytes")
    scan = scan_checkpoint(src)
    if not scan.safe:
        raise HTTPException(422, {"error": "checkpoint rejected by static pickle scan", "dangerous": scan.dangerous})
    sha = storage.sha256_file(src)
    model = _get_or_create_model(project_id, model_name, user)
    if db.model_versions.find_one({"model_id": model["_id"], "version": version}):
        raise HTTPException(409, f"Version {version} of {model_name} already exists; versions are immutable")
    dup = db.model_versions.find_one({"model_id": model["_id"], "sha256": sha})
    if dup:
        raise HTTPException(409, f"Identical checkpoint already registered as version {dup['version']}")
    vid = new_id()
    key = f"models/{project_id}/{model['_id']}/{version}/best.pt"
    storage.put_file(key, src, move=move)
    doc = {
        "_id": vid, "project_id": project_id, "model_id": model["_id"], "name": model_name, "version": version,
        "framework": meta.get("framework") or "ultralytics", "architecture": meta.get("architecture"),
        "imgsz": meta.get("imgsz"), "confidence_threshold": meta.get("confidence_threshold"),
        "nms_iou_threshold": meta.get("nms_iou_threshold"), "source_revision": meta.get("source_revision"),
        "training_dataset": meta.get("training_dataset"), "description": meta.get("description", ""),
        "tags": meta.get("tags", []), "overrides": meta.get("overrides") or {},
        "storage_key": key, "sha256": sha, "size_bytes": size, "enabled": bool(meta.get("enabled", True)),
        "status": "pending", "load_status": "pending", "load_error": None, "classes": {}, "num_params": None,
        "scan": {"globals": scan.globals, "unknown": scan.unknown}, "source": source,
        "created_at": now(), "created_by": user["_id"],
    }
    db.model_versions.insert_one(doc)
    return doc


def _out(v: dict) -> dict:
    d = ser(v)
    d.pop("storage_key", None)
    return d


@router.post("/projects/{project_id}/models", status_code=201)
def create_model(project_id: str, body: ModelIn, request: Request, user: dict = Depends(get_current_user)):
    require_project(project_id, user, "ml_engineer")
    if get_db().models.find_one({"project_id": project_id, "name": body.name}):
        raise HTTPException(409, "Model name already exists")
    m = _get_or_create_model(project_id, body.name, user, body.description, body.tags)
    audit(user, "model.create", project_id, m["_id"], {"name": body.name}, request)
    return ser(m)


@router.get("/projects/{project_id}/models")
def list_models(project_id: str, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    db = get_db()
    out = []
    for m in db.models.find({"project_id": project_id}).sort("name", 1):
        d = ser(m)
        d["versions"] = [_out(v) for v in db.model_versions.find({"model_id": m["_id"]}).sort("created_at", -1)]
        out.append(d)
    return out


@router.get("/projects/{project_id}/model-versions")
def list_versions(project_id: str, enabled: bool | None = None, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    q = {"project_id": project_id}
    if enabled is not None:
        q["enabled"] = enabled
    return [_out(v) for v in get_db().model_versions.find(q).sort("created_at", -1)]


@router.post("/models/{model_id}/versions", status_code=201)
async def upload_version(model_id: str, request: Request, background: BackgroundTasks,
                         file: UploadFile = File(...), version: str = Form(...), architecture: str | None = Form(None),
                         imgsz: int | None = Form(None), confidence_threshold: float | None = Form(None),
                         nms_iou_threshold: float | None = Form(None), source_revision: str | None = Form(None),
                         training_dataset: str | None = Form(None), description: str = Form(""),
                         tags: str = Form(""), user: dict = Depends(get_current_user)):
    model = load_owned("models", model_id, user, "ml_engineer")
    if not (file.filename or "").lower().endswith(".pt"):
        raise HTTPException(422, "Only .pt checkpoints are accepted")
    s = get_settings()
    qdir = s.storage_root / "quarantine" / model["project_id"]
    qdir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=qdir, suffix=".pt")
    os.close(fd)
    tmp = Path(name)
    total = 0
    try:
        with open(tmp, "wb") as out:
            while chunk := await file.read(1 << 20):
                total += len(chunk)
                if total > s.max_model_bytes:
                    raise HTTPException(413, "Checkpoint exceeds the maximum allowed size")
                out.write(chunk)
        meta = {"architecture": architecture, "imgsz": imgsz, "confidence_threshold": confidence_threshold,
                "nms_iou_threshold": nms_iou_threshold, "source_revision": source_revision,
                "training_dataset": training_dataset, "description": description,
                "tags": [t.strip() for t in tags.split(",") if t.strip()]}
        doc = register_checkpoint(model["project_id"], user, model["name"], version, tmp, meta, move=False, source="upload")
    finally:
        tmp.unlink(missing_ok=True)
    audit(user, "model_version.upload", model["project_id"], doc["_id"], {"sha256": doc["sha256"], "version": version}, request)
    background.add_task(finalize_inspection, doc["_id"])
    return _out(doc)


@router.get("/model-versions/{version_id}")
def get_version(version_id: str, user: dict = Depends(get_current_user)):
    v = load_owned("model_versions", version_id, user)
    return _out(v)


@router.patch("/model-versions/{version_id}")
def patch_version(version_id: str, body: VersionPatch, request: Request, user: dict = Depends(get_current_user)):
    v = load_owned("model_versions", version_id, user, "ml_engineer")
    upd = {}
    if body.status is not None:
        if body.status not in STATUSES:
            raise HTTPException(422, f"status must be one of {STATUSES}")
        get_member(v["project_id"], user, "admin")  # approval is an admin action
        upd["status"] = body.status
        upd["status_changed_by"] = user["_id"]
        upd["status_changed_at"] = now()
    for k in ("enabled", "description", "tags", "overrides"):
        val = getattr(body, k)
        if val is not None:
            upd[k] = cr.clean_overrides(val) if k == "overrides" else val
    if not upd:
        raise HTTPException(422, "nothing to update")
    get_db().model_versions.update_one({"_id": version_id}, {"$set": upd})
    audit(user, "model_version.update", v["project_id"], version_id, {k: upd[k] for k in upd if k != "status_changed_at"}, request)
    return _out(get_db().model_versions.find_one({"_id": version_id}))


@router.delete("/model-versions/{version_id}")
def delete_version(version_id: str, request: Request, user: dict = Depends(get_current_user)):
    """Delete a wrong/unused upload. Versions referenced by evaluation runs cannot be deleted (disable/deprecate instead)."""
    v = load_owned("model_versions", version_id, user, "ml_engineer")
    db = get_db()
    if db.evaluation_runs.find_one({"model_version_id": version_id}):
        raise HTTPException(409, "This version has evaluation runs; disable or deprecate it instead of deleting")
    storage.delete(v["storage_key"])
    db.model_versions.delete_one({"_id": version_id})
    audit(user, "model_version.delete", v["project_id"], version_id, {"name": v["name"], "version": v["version"]}, request)
    return {"deleted": True}


@router.delete("/models/{model_id}")
def delete_model(model_id: str, request: Request, user: dict = Depends(get_current_user)):
    m = load_owned("models", model_id, user, "ml_engineer")
    db = get_db()
    vers = list(db.model_versions.find({"model_id": model_id}))
    if db.evaluation_runs.find_one({"model_version_id": {"$in": [v["_id"] for v in vers]}}):
        raise HTTPException(409, "This model has evaluation runs; disable or deprecate its versions instead of deleting")
    for v in vers:
        storage.delete(v["storage_key"])
    db.model_versions.delete_many({"model_id": model_id})
    db.models.delete_one({"_id": model_id})
    audit(user, "model.delete", m["project_id"], model_id, {"name": m["name"], "versions": len(vers)}, request)
    return {"deleted": True, "versions": len(vers)}


@router.get("/model-versions/{version_id}/download-url")
def download_url(version_id: str, request: Request, user: dict = Depends(get_current_user)):
    v = load_owned("model_versions", version_id, user, "ml_engineer")
    audit(user, "model_version.download", v["project_id"], version_id, {}, request)
    return {"url": storage.signed_url(v["storage_key"]), "expires_in": get_settings().signed_url_ttl_seconds}


@router.post("/model-versions/{version_id}/reinspect")
def reinspect(version_id: str, background: BackgroundTasks, user: dict = Depends(get_current_user)):
    load_owned("model_versions", version_id, user, "ml_engineer")
    get_db().model_versions.update_one({"_id": version_id}, {"$set": {"load_status": "pending"}})
    background.add_task(finalize_inspection, version_id)
    return {"queued": True}


# ---- directory scanner / YAML import ---------------------------------------------------------------------------

def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


@router.post("/projects/{project_id}/models/scan")
def scan_models_dir(project_id: str, request: Request, background: BackgroundTasks, user: dict = Depends(get_current_user)):
    """Scan the administrator-configured models root. Never accepts a client-supplied path."""
    require_project(project_id, user, "ml_engineer")
    root = get_settings().models_root
    registered, skipped, errors = [], [], []
    if not root.is_dir():
        raise HTTPException(404, "Configured models root does not exist")
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink()):
        weights = [w for w in d.glob("*.pt") if w.is_file() and not w.is_symlink() and _within(w, root)]
        if not weights:
            continue
        w = next((x for x in weights if x.name == "best.pt"), weights[0])
        meta = {}
        my = d / "model.yaml"
        if my.is_file():
            meta = yaml.safe_load(my.read_text()) or {}
        name = str(meta.get("name") or d.name)
        version = str(meta.get("version") or "v1")
        try:
            doc = register_checkpoint(project_id, user, name, version, w, meta, move=False, source=f"scan:{d.name}")
            registered.append(f"{name}:{version}")
            background.add_task(finalize_inspection, doc["_id"])
        except HTTPException as e:
            (skipped if e.status_code == 409 else errors).append({"folder": d.name, "reason": e.detail})
    audit(user, "model.scan", project_id, None, {"registered": registered, "skipped": len(skipped)}, request)
    return {"registered": registered, "skipped": skipped, "errors": errors}


class ImportIn(BaseModel):
    yaml_path: str = "configs/models.yaml"


@router.post("/projects/{project_id}/models/import-config")
def import_models_yaml(project_id: str, body: ImportIn, request: Request, background: BackgroundTasks,
                       user: dict = Depends(get_current_user)):
    require_project(project_id, user, "ml_engineer")
    cfgp = (REPO_ROOT / body.yaml_path).resolve()
    if not _within(cfgp, REPO_ROOT / "configs") or not cfgp.is_file():
        raise HTTPException(422, "yaml_path must be a file under the repository configs/ directory")
    data = yaml.safe_load(cfgp.read_text()) or {}
    registered, skipped, errors = [], [], []
    for m in data.get("models") or []:
        if not m.get("enabled", True):
            continue
        w = (REPO_ROOT / str(m.get("path", ""))).resolve()
        if not (_within(w, get_settings().models_root) and w.is_file()):
            errors.append({"model": m.get("name"), "reason": "path must be an existing file under the models root"})
            continue
        try:
            doc = register_checkpoint(project_id, user, str(m["name"]), str(m["version"]), w, m, move=False, source=f"yaml:{body.yaml_path}")
            registered.append(f"{m['name']}:{m['version']}")
            background.add_task(finalize_inspection, doc["_id"])
        except HTTPException as e:
            (skipped if e.status_code == 409 else errors).append({"model": m.get("name"), "reason": e.detail})
        except KeyError as e:
            errors.append({"model": m.get("name"), "reason": f"missing field {e}"})
    audit(user, "model.import_config", project_id, None, {"registered": registered}, request)
    return {"registered": registered, "skipped": skipped, "errors": errors}
