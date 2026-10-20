import io
import os
import re
import tempfile
import zipfile
from pathlib import Path

import yaml
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError

from .. import storage
from ..config import REPO_ROOT, get_settings
from ..db import get_db, new_id, now
from ..deps import audit, get_current_user, get_member, load_owned, require_project, ser
from ..security import sign_storage_key, verify_storage_signature
from ..services import config_resolver as cr
from ..services import datasets as dsvc
from evaluator import dataset_validator as dv

router = APIRouter(prefix="/api/v1", tags=["datasets"])
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\- ]{0,63}$")
VER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,31}$")


class DatasetIn(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = ""
    tags: list[str] = []
    kind: str = "test"   # test | train | validation  (kept distinguishable)


class ClassesIn(BaseModel):
    classes: dict[str, str]


def _vout(v: dict, full=False) -> dict:
    d = ser(v)
    for k in ("zip_key", "manifest_key"):
        d.pop(k, None)
    if not full and d.get("report"):
        r = d["report"]
        d["report"] = {k: r.get(k) for k in ("status", "errors", "warnings", "image_count", "annotation_count",
                                              "empty_label_images", "missing_label_files", "duplicate_images")}
    d.pop("yaml_text", None) if not full else None
    return d


def create_dataset_record(project_id, user, name, description="", tags=None, kind="test"):
    if not NAME_RE.match(name):
        raise HTTPException(422, "invalid dataset name")
    if kind not in ("test", "train", "validation"):
        raise HTTPException(422, "kind must be test, train or validation")
    ds = {"_id": new_id(), "project_id": project_id, "name": name, "description": description, "tags": tags or [],
          "kind": kind, "archived": False, "created_at": now(), "created_by": user["_id"]}
    try:
        get_db().datasets.insert_one(ds)
    except DuplicateKeyError:
        raise HTTPException(409, "Dataset name already exists")
    return ds


def register_zip(ds: dict, user: dict, zip_path: Path, version: str | None, missing_labels: str, split: str | None,
                 source: str, move: bool) -> dict:
    db = get_db()
    s = get_settings()
    if missing_labels not in ("error", "negative"):
        raise HTTPException(422, "missing_labels must be 'error' or 'negative'")
    size = zip_path.stat().st_size
    if size == 0 or size > s.max_zip_bytes:
        raise HTTPException(413, "ZIP size outside allowed range")
    with open(zip_path, "rb") as f:
        if f.read(4) not in (b"PK\x03\x04", b"PK\x05\x06"):
            raise HTTPException(422, "File is not a ZIP archive (bad signature)")
    sha = storage.sha256_file(zip_path)
    if version is None:
        version = f"v{db.dataset_versions.count_documents({'dataset_id': ds['_id']}) + 1}"
    if not VER_RE.match(version):
        raise HTTPException(422, "invalid version string")
    if db.dataset_versions.find_one({"dataset_id": ds["_id"], "version": version}):
        raise HTTPException(409, f"Version {version} already exists; dataset versions are immutable")
    vid = new_id()
    key = f"datasets/{ds['project_id']}/{ds['_id']}/{version}/dataset.zip"
    storage.put_file(key, zip_path, move=move)
    doc = {"_id": vid, "project_id": ds["project_id"], "dataset_id": ds["_id"], "name": ds["name"], "version": version,
           "kind": ds["kind"], "zip_key": key, "sha256": sha, "size_bytes": size, "status": "uploaded",
           "missing_labels": missing_labels, "split_hint": split, "source": source, "report": None,
           "image_count": 0, "annotation_count": 0, "classes": {}, "class_overrides": None, "archived": False,
           "created_at": now(), "created_by": user["_id"]}
    try:
        db.dataset_versions.insert_one(doc)
    except DuplicateKeyError:
        storage.delete(key)
        raise HTTPException(409, f"Version {version} already exists")
    return doc


@router.post("/projects/{project_id}/datasets", status_code=201)
def create_dataset(project_id: str, body: DatasetIn, request: Request, user: dict = Depends(get_current_user)):
    require_project(project_id, user, "ml_engineer")
    ds = create_dataset_record(project_id, user, body.name, body.description, body.tags, body.kind)
    audit(user, "dataset.create", project_id, ds["_id"], {"name": body.name}, request)
    return ser(ds)


@router.get("/projects/{project_id}/datasets")
def list_datasets(project_id: str, include_archived: bool = False, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    db = get_db()
    q = {"project_id": project_id}
    if not include_archived:
        q["archived"] = False
    out = []
    for ds in db.datasets.find(q).sort("name", 1):
        d = ser(ds)
        vq = {"dataset_id": ds["_id"]}
        if not include_archived:
            vq["archived"] = False
        d["versions"] = [_vout(v) for v in db.dataset_versions.find(vq).sort("created_at", -1)]
        out.append(d)
    return out


@router.get("/projects/{project_id}/dataset-versions")
def list_dataset_versions(project_id: str, status: str | None = None, user: dict = Depends(get_current_user)):
    require_project(project_id, user)
    q = {"project_id": project_id, "archived": False}
    if status:
        q["status"] = status
    return [_vout(v) for v in get_db().dataset_versions.find(q).sort("created_at", -1)]


@router.post("/datasets/{dataset_id}/versions", status_code=201)
async def upload_dataset_version(dataset_id: str, request: Request, background: BackgroundTasks,
                                 file: UploadFile = File(...), version: str | None = Form(None),
                                 missing_labels: str = Form("error"), split: str | None = Form(None),
                                 user: dict = Depends(get_current_user)):
    ds = load_owned("datasets", dataset_id, user, "ml_engineer")
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(422, "Only .zip datasets are accepted")
    s = get_settings()
    qdir = s.storage_root / "quarantine" / ds["project_id"]
    qdir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=qdir, suffix=".zip")
    os.close(fd)
    tmp = Path(name)
    total = 0
    try:
        with open(tmp, "wb") as out:
            while chunk := await file.read(1 << 20):
                total += len(chunk)
                if total > s.max_zip_bytes:
                    raise HTTPException(413, "ZIP exceeds the maximum allowed size")
                out.write(chunk)
        doc = register_zip(ds, user, tmp, version, missing_labels, split, "upload", move=False)
    finally:
        tmp.unlink(missing_ok=True)
    audit(user, "dataset_version.upload", ds["project_id"], doc["_id"], {"sha256": doc["sha256"]}, request)
    background.add_task(dsvc.process_version, doc["_id"])
    return _vout(doc)


@router.get("/dataset-versions/{version_id}")
def get_dataset_version(version_id: str, user: dict = Depends(get_current_user)):
    return _vout(load_owned("dataset_versions", version_id, user), full=True)


@router.post("/dataset-versions/{version_id}/validate")
def revalidate(version_id: str, background: BackgroundTasks, user: dict = Depends(get_current_user)):
    load_owned("dataset_versions", version_id, user, "ml_engineer")
    background.add_task(dsvc.process_version, version_id)
    return {"queued": True}


@router.patch("/dataset-versions/{version_id}/classes")
def edit_classes(version_id: str, body: ClassesIn, request: Request, user: dict = Depends(get_current_user)):
    """Override the class mapping (e.g. fix wrong names). Blocked once any run used this version."""
    v = load_owned("dataset_versions", version_id, user, "ml_engineer")
    if get_db().evaluation_runs.find_one({"dataset_version_id": version_id}):
        raise HTTPException(409, "Dataset version already used by runs; create a new version instead")
    base = v.get("classes") or {}
    new = cr.normalize_classes(body.classes)
    if sorted(map(int, new)) != sorted(map(int, base)):
        raise HTTPException(422, "class override must keep the same class ids as the dataset")
    get_db().dataset_versions.update_one({"_id": version_id}, {"$set": {"class_overrides": new}})
    audit(user, "dataset_version.classes", v["project_id"], version_id, {"classes": new}, request)
    return _vout(get_db().dataset_versions.find_one({"_id": version_id}))


@router.patch("/dataset-versions/{version_id}")
def archive_restore(version_id: str, body: dict, request: Request, user: dict = Depends(get_current_user)):
    v = load_owned("dataset_versions", version_id, user, "admin")
    if "archived" not in body:
        raise HTTPException(422, "archived is required")
    get_db().dataset_versions.update_one({"_id": version_id}, {"$set": {"archived": bool(body["archived"])}})
    audit(user, "dataset_version.archive" if body["archived"] else "dataset_version.restore", v["project_id"], version_id, {}, request)
    return _vout(get_db().dataset_versions.find_one({"_id": version_id}))


@router.delete("/dataset-versions/{version_id}")
def delete_version(version_id: str, request: Request, user: dict = Depends(get_current_user)):
    v = load_owned("dataset_versions", version_id, user, "ml_engineer")
    if get_db().evaluation_runs.find_one({"dataset_version_id": version_id}):
        raise HTTPException(409, "Dataset version is referenced by evaluation runs; archive it instead")
    storage.delete(v["zip_key"])
    if v.get("manifest_key"):
        storage.delete(v["manifest_key"])
    get_db().dataset_versions.delete_one({"_id": version_id})
    audit(user, "dataset_version.delete", v["project_id"], version_id, {}, request)
    return {"deleted": True}


@router.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str, request: Request, user: dict = Depends(get_current_user)):
    """Delete a dataset and all its versions (e.g. a wrong upload). Refused if any version was used by a run."""
    ds = load_owned("datasets", dataset_id, user, "ml_engineer")
    db = get_db()
    vers = list(db.dataset_versions.find({"dataset_id": dataset_id}))
    if db.evaluation_runs.find_one({"dataset_version_id": {"$in": [v["_id"] for v in vers]}}):
        raise HTTPException(409, "Dataset has evaluation runs; archive it instead of deleting")
    for v in vers:
        storage.delete(v["zip_key"])
        if v.get("manifest_key"):
            storage.delete(v["manifest_key"])
    db.dataset_versions.delete_many({"dataset_id": dataset_id})
    db.datasets.delete_one({"_id": dataset_id})
    audit(user, "dataset.delete", ds["project_id"], dataset_id, {"name": ds["name"], "versions": len(vers)}, request)
    return {"deleted": True, "versions": len(vers)}


@router.get("/dataset-versions/{version_id}/overlap")
def overlap(version_id: str, other: str, user: dict = Depends(get_current_user)):
    """Exact image overlap (SHA-256) between two dataset versions, e.g. test vs training reference."""
    a = load_owned("dataset_versions", version_id, user)
    b = load_owned("dataset_versions", other, user)
    ha, hb = dsvc.load_hashes(a), dsvc.load_hashes(b)
    sa, sb = set(ha.values()), set(hb.values())
    common = sa & sb
    inv = {}
    for rel, h in ha.items():
        if h in common:
            inv.setdefault(h, rel)
    return {"a": version_id, "b": other, "a_images": len(sa), "b_images": len(sb), "overlap": len(common),
            "overlap_ratio_a": (len(common) / len(sa)) if sa else None, "examples": list(inv.values())[:20]}


# ---- preview gallery -----------------------------------------------------------------------------------------

def _image_entries(v: dict):
    rep = v.get("report") or {}
    root = dsvc.dataset_root(v)
    images_dir = root / rep["images_dir"]
    labels_dir = root / rep["labels_dir"]
    return root, images_dir, labels_dir


def _read_boxes(label_file: Path) -> list[tuple]:
    out = []
    if label_file.is_file():
        for ln in label_file.read_text().splitlines():
            t = ln.split()
            if len(t) == 5:
                out.append((int(t[0]), *map(float, t[1:])))
    return out


@router.get("/dataset-versions/{version_id}/preview")
def preview(version_id: str, limit: int = 24, offset: int = 0, class_id: int | None = None,
            user: dict = Depends(get_current_user)):
    v = load_owned("dataset_versions", version_id, user)
    if v["status"] != "valid":
        raise HTTPException(409, "Dataset version is not valid")
    _, images_dir, labels_dir = _image_entries(v)
    imgs = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in dv.IMAGE_EXTS)
    items = []
    for p in imgs:
        rel = str(p.relative_to(images_dir)).replace(os.sep, "/")
        boxes = _read_boxes((labels_dir / p.relative_to(images_dir)).with_suffix(".txt"))
        if class_id is not None and not any(b[0] == class_id for b in boxes):
            continue
        items.append((rel, boxes))
    page = items[offset: offset + min(limit, 100)]
    return {"total": len(items), "items": [
        {"name": rel, "boxes": len(b), "classes": sorted({x[0] for x in b}),
         "url": f"/api/v1/dataset-versions/{version_id}/image?name={rel}&sig={sign_storage_key(f'dsimg/{version_id}/{rel}')}"}
        for rel, b in page]}


@router.get("/dataset-versions/{version_id}/image")
def preview_image(version_id: str, name: str, sig: str, annotate: bool = True, max_side: int = 640):
    if not verify_storage_signature(f"dsimg/{version_id}/{name}", sig):
        raise HTTPException(403, "Invalid or expired signature")
    v = get_db().dataset_versions.find_one({"_id": version_id})
    if not v or v["status"] != "valid":
        raise HTTPException(404, "Not found")
    _, images_dir, labels_dir = _image_entries(v)
    p = (images_dir / name).resolve()
    if images_dir.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404, "Image not found")
    names = v.get("class_overrides") or v.get("classes") or {}
    with Image.open(p) as im:
        im = im.convert("RGB")
        if annotate:
            d = ImageDraw.Draw(im)
            w, h = im.size
            for c, x, y, bw, bh in _read_boxes((labels_dir / p.relative_to(images_dir)).with_suffix(".txt")):
                x1, y1, x2, y2 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
                col = ((c * 67) % 200 + 40, (c * 131) % 200 + 40, (c * 29) % 200 + 40)
                d.rectangle([x1, y1, x2, y2], outline=col, width=3)
                d.text((x1 + 3, y1 + 2), names.get(str(c), str(c)), fill=col)
        im.thumbnail((max(64, min(max_side, 1600)),) * 2)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg")


# ---- import from local registry YAML -------------------------------------------------------------------------

class ImportIn(BaseModel):
    yaml_path: str = "configs/datasets.yaml"


@router.post("/projects/{project_id}/datasets/import-config")
def import_datasets_yaml(project_id: str, body: ImportIn, request: Request, background: BackgroundTasks,
                         user: dict = Depends(get_current_user)):
    require_project(project_id, user, "ml_engineer")
    cfgp = (REPO_ROOT / body.yaml_path).resolve()
    if (REPO_ROOT / "configs").resolve() not in cfgp.parents or not cfgp.is_file():
        raise HTTPException(422, "yaml_path must be a file under configs/")
    data = yaml.safe_load(cfgp.read_text()) or {}
    droot = (REPO_ROOT / "datasets").resolve()
    registered, errors = [], []
    for d in data.get("datasets") or []:
        if not d.get("enabled", True):
            continue
        try:
            yp = (REPO_ROOT / d["yaml_path"]).resolve()
            if droot not in yp.parents or not yp.is_file():
                raise HTTPException(422, "yaml_path must be under the datasets/ directory")
            ds = get_db().datasets.find_one({"project_id": project_id, "name": d["name"]}) or \
                create_dataset_record(project_id, user, d["name"], d.get("description", ""))
            with tempfile.TemporaryDirectory() as t:
                zp = Path(t) / "ds.zip"
                with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
                    for f in yp.parent.rglob("*"):
                        if f.is_file() and not f.is_symlink():
                            z.write(f, f.relative_to(yp.parent).as_posix())
                doc = register_zip(ds, user, zp, str(d.get("version") or "v1"), d.get("missing_labels", "error"),
                                   d.get("split"), f"yaml:{body.yaml_path}", move=False)
            background.add_task(dsvc.process_version, doc["_id"])
            registered.append(f"{d['name']}:{doc['version']}")
        except HTTPException as e:
            errors.append({"dataset": d.get("name"), "reason": e.detail})
        except KeyError as e:
            errors.append({"dataset": d.get("name"), "reason": f"missing field {e}"})
    audit(user, "dataset.import_config", project_id, None, {"registered": registered}, request)
    return {"registered": registered, "errors": errors}
