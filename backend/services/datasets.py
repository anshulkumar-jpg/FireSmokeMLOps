"""Dataset ingestion: quarantine -> safe extraction -> validation -> approved artifact."""
import json
import shutil
from pathlib import Path

from evaluator import dataset_validator as dv

from .. import storage
from ..config import get_settings
from ..db import get_db, now
from . import config_resolver as cr


def limits() -> dv.Limits:
    s = get_settings()
    return dv.Limits(max_files=s.max_zip_files, max_extracted_bytes=s.max_extracted_bytes,
                     max_ratio=s.max_compression_ratio, max_image_pixels=s.max_image_pixels)


def cache_dir(version: dict) -> Path:
    return get_settings().cache_root / "datasets" / version["sha256"]


def dataset_root(version: dict) -> Path:
    """Return the extracted dataset root (directory holding data.yaml), extracting from the stored ZIP if needed."""
    d = cache_dir(version)
    marker = d / ".verified"
    if not marker.exists():
        shutil.rmtree(d, ignore_errors=True)
        zpath = storage.resolve_key(version["zip_key"])
        if storage.sha256_file(zpath) != version["sha256"]:
            raise RuntimeError("stored dataset ZIP checksum mismatch (artifact corrupted or tampered)")
        dv.safe_extract(zpath, d, limits())
        marker.write_text(version["sha256"])
    root = dv.find_dataset_root(d)
    if root is None:
        raise RuntimeError("data.yaml missing from stored dataset")
    if version.get("missing_labels") == "negative":
        # explicit empty label files so evaluators treat unlabeled images as background
        rep = version.get("report") or {}
        dv.materialize_missing_labels(root, {"images_dir": rep.get("images_dir"), "labels_dir": rep.get("labels_dir")})
    return root


def process_version(version_id: str):
    """Background job: validate an uploaded ZIP. Updates the version doc with status and report."""
    db = get_db()
    v = db.dataset_versions.find_one({"_id": version_id})
    if not v:
        return
    db.dataset_versions.update_one({"_id": version_id}, {"$set": {"status": "validating"}})
    d = cache_dir(v)
    try:
        shutil.rmtree(d, ignore_errors=True)
        zpath = storage.resolve_key(v["zip_key"])
        dv.safe_extract(zpath, d, limits())
        root = dv.find_dataset_root(d)
        if root is None:
            report = {"status": "invalid", "errors": ["data.yaml not found at archive root"], "warnings": []}
        else:
            report = dv.validate_dataset(d, limits(), v.get("missing_labels", "error"), v.get("split_hint"))
    except dv.UnsafeArchive as e:
        report = {"status": "invalid", "errors": [f"unsafe archive: {e}"], "warnings": []}
    except Exception as e:  # noqa: BLE001
        report = {"status": "invalid", "errors": [f"validation crashed: {type(e).__name__}: {e}"[:300]], "warnings": []}
    hashes = report.pop("image_hashes", {})
    yaml_text = report.pop("yaml_text", None)
    manifest_key = f"manifests/{v['project_id']}/{v['dataset_id']}/{v['version']}/manifest.json"
    storage.put_bytes(manifest_key, json.dumps({"dataset_version_id": version_id, "sha256": v["sha256"],
                                                "image_hashes": hashes, "report": report}).encode())
    upd = {"status": report["status"], "report": report, "validated_at": now(), "manifest_key": manifest_key,
           "yaml_text": yaml_text, "image_count": report.get("image_count", 0),
           "annotation_count": report.get("annotation_count", 0),
           "classes": cr.normalize_classes(report.get("names") or {}), "split": report.get("split")}
    db.dataset_versions.update_one({"_id": version_id}, {"$set": upd})
    if report["status"] == "valid":
        (d / ".verified").write_text(v["sha256"])
    else:
        shutil.rmtree(d, ignore_errors=True)
    try:
        from . import automation
        automation.on_dataset_version_ready(version_id)
    except ImportError:
        pass


def load_hashes(version: dict) -> dict:
    if not version.get("manifest_key") or not storage.exists(version["manifest_key"]):
        return {}
    return json.loads(storage.read_bytes(version["manifest_key"])).get("image_hashes", {})
