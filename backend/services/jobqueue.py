"""Durable job queue on MongoDB (replaces Redis/Celery).

Delivery is at-least-once: jobs are claimed atomically, kept alive by heartbeats, and re-queued if a worker
dies. Idempotency comes from the unique `run_id` index and from guarded, upserting result writes in the worker.
"""
from datetime import timedelta

from ..config import get_settings
from ..db import new_id, now
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError


def enqueue(db, run: dict) -> dict:
    job = {"_id": new_id(), "run_id": run["_id"], "project_id": run["project_id"], "status": "queued",
           "priority": run.get("priority", 0), "attempts": 0, "max_attempts": get_settings().max_attempts,
           "available_at": now(), "created_at": now(), "worker_id": None, "heartbeat_at": None, "overrides": {}}
    try:
        db.jobs.insert_one(job)
    except DuplicateKeyError:
        return db.jobs.find_one({"run_id": run["_id"]})
    return job


def requeue_run(db, run: dict):
    """Manual retry: reset the job for a run (new attempts budget)."""
    db.jobs.update_one({"run_id": run["_id"]},
                       {"$set": {"status": "queued", "attempts": 0, "available_at": now(), "worker_id": None,
                                 "heartbeat_at": None, "overrides": {}}}, upsert=False)


def claim(db, worker_id: str):
    return db.jobs.find_one_and_update(
        {"status": "queued", "available_at": {"$lte": now()}},
        {"$set": {"status": "running", "worker_id": worker_id, "claimed_at": now(), "heartbeat_at": now()},
         "$inc": {"attempts": 1}},
        sort=[("priority", -1), ("created_at", 1)], return_document=ReturnDocument.AFTER)


def heartbeat(db, job_id: str, worker_id: str) -> bool:
    return db.jobs.update_one({"_id": job_id, "worker_id": worker_id, "status": "running"},
                              {"$set": {"heartbeat_at": now()}}).matched_count == 1


def finish(db, job_id: str, worker_id: str, status: str = "done"):
    db.jobs.update_one({"_id": job_id, "worker_id": worker_id}, {"$set": {"status": status, "finished_at": now()}})


def retry_later(db, job_id: str, worker_id: str, attempts: int, overrides: dict | None = None):
    """Bounded exponential backoff: 2s, 4s, 8s ... capped at 60s."""
    delay = min(60, 2 ** attempts)
    upd = {"status": "queued", "available_at": now() + timedelta(seconds=delay), "worker_id": None}
    if overrides:
        upd["overrides"] = overrides
    db.jobs.update_one({"_id": job_id, "worker_id": worker_id}, {"$set": upd})
    return delay


def cancel_queued(db, run_id: str) -> bool:
    return db.jobs.update_one({"run_id": run_id, "status": "queued"},
                              {"$set": {"status": "cancelled", "finished_at": now()}}).modified_count == 1


def requeue_stale(db, stale_seconds: int) -> list[dict]:
    """Return jobs whose worker stopped heart-beating. They are re-queued or failed by the caller's policy."""
    cutoff = now() - timedelta(seconds=stale_seconds)
    out = []
    while True:
        job = db.jobs.find_one_and_update(
            {"status": "running", "heartbeat_at": {"$lt": cutoff}},
            {"$set": {"status": "stale", "worker_id": None}}, return_document=ReturnDocument.AFTER)
        if not job:
            return out
        out.append(job)
