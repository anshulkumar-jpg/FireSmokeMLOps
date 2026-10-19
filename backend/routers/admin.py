import shutil

from fastapi import APIRouter, Depends

from ..config import get_settings
from ..db import get_db, now
from ..deps import get_current_user

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/queue")
def queue_status(user: dict = Depends(get_current_user)):
    """Queue depth and active workers, limited to the caller's projects."""
    db = get_db()
    pids = [m["project_id"] for m in db.project_members.find({"user_id": user["_id"]})]
    counts = {r["_id"]: r["n"] for r in db.jobs.aggregate([{"$match": {"project_id": {"$in": pids}}},
                                                           {"$group": {"_id": "$status", "n": {"$sum": 1}}}])}
    workers = sorted({j["worker_id"] for j in db.jobs.find({"status": "running", "project_id": {"$in": pids}}) if j.get("worker_id")})
    return {"jobs": counts, "active_workers": workers, "checked_at": now()}


@router.get("/info")
def info(user: dict = Depends(get_current_user)):
    s = get_settings()
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = {"name": torch.cuda.get_device_name(0), "memory_mb": torch.cuda.get_device_properties(0).total_memory // 2**20}
    except Exception:  # noqa: BLE001
        pass
    free = shutil.disk_usage(s.storage_root if s.storage_root.exists() else s.data_dir.parent).free
    return {"gpu": gpu, "storage_free_gb": round(free / 2**30, 1), "limits": {
        "max_model_mb": s.max_model_bytes // 2**20, "max_zip_mb": s.max_zip_bytes // 2**20, "max_zip_files": s.max_zip_files},
        "max_attempts": s.max_attempts, "registration_open": s.allow_register}
