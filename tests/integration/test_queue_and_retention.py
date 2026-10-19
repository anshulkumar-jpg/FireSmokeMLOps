import threading
from datetime import timedelta

from backend import storage
from backend.db import get_db, new_id, now
from backend.services import automation as au
from backend.services import jobqueue


def _quiesce(db, keep_pid):
    db.jobs.update_many({"status": {"$in": ["queued", "running", "stale"]}, "project_id": {"$ne": keep_pid}}, {"$set": {"status": "done"}})


def test_concurrent_claims_never_double_deliver():
    db = get_db()
    pid = new_id()
    _quiesce(db, pid)
    ids = [new_id() for _ in range(40)]
    for rid in ids:
        jobqueue.enqueue(db, {"_id": rid, "project_id": pid, "priority": 0})
    claimed, lock = [], threading.Lock()

    def worker(name):
        while (j := jobqueue.claim(db, name)) is not None:
            with lock:
                claimed.append(j["run_id"])

    ts = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(claimed) == sorted(ids) and len(set(claimed)) == 40   # every job delivered exactly once
    db.jobs.update_many({"project_id": pid}, {"$set": {"status": "done"}})


def test_priority_and_bounded_backoff():
    db = get_db()
    pid = new_id()
    _quiesce(db, pid)
    jobqueue.enqueue(db, {"_id": "low-" + pid, "project_id": pid, "priority": 0})
    jobqueue.enqueue(db, {"_id": "high-" + pid, "project_id": pid, "priority": 5})
    first = jobqueue.claim(db, "w")
    assert first["run_id"] == "high-" + pid
    assert (jobqueue.retry_later(db, first["_id"], "w", 1), jobqueue.retry_later(db, first["_id"], "w", 3),
            jobqueue.retry_later(db, first["_id"], "w", 20)) == (2, 8, 60)
    assert jobqueue.claim(db, "w")["run_id"] == "low-" + pid       # the backed-off job is not yet available
    assert jobqueue.claim(db, "w") is None
    db.jobs.update_many({"project_id": pid}, {"$set": {"status": "done"}})


def _running_job(db, run, attempts):
    jobqueue.enqueue(db, run)
    return db.jobs.find_one_and_update({"run_id": run["_id"]}, {"$set": {"status": "running", "worker_id": "oomtest", "attempts": attempts}},
                                       return_document=True)


def _run(pid):
    return {"_id": new_id(), "project_id": pid, "batch_id": new_id(), "experiment_id": new_id(), "status": "running_inference",
            "config": {"batch_size": 16}, "model_version_id": "m", "dataset_version_id": "d"}


def test_oom_halves_batch_deterministic_never_retries_and_exhaustion_fails():
    from worker.worker import Worker
    db = get_db()
    pid = new_id()
    w = Worker("oomtest")
    r1 = _run(pid)
    db.evaluation_runs.insert_one(r1)
    j1 = _running_job(db, r1, 1)
    w.fail_job(j1, "oom", "CUDA out of memory", retryable=True, run=r1, oom=True)
    j = db.jobs.find_one({"_id": j1["_id"]})
    assert j["status"] == "queued" and j["overrides"]["batch_size"] == 8
    assert db.evaluation_runs.find_one({"_id": r1["_id"]})["status"] == "queued"

    r2 = _run(pid)
    db.evaluation_runs.insert_one(r2)
    w.fail_job(_running_job(db, r2, 1), "class_mismatch", "bad classes", retryable=True, run=r2)
    got = db.evaluation_runs.find_one({"_id": r2["_id"]})
    assert got["status"] == "failed" and got["error"]["kind"] == "class_mismatch"

    r3 = _run(pid)
    db.evaluation_runs.insert_one(r3)
    w.fail_job(_running_job(db, r3, 3), "worker_crash", "boom", retryable=True, run=r3)   # attempts == max_attempts
    assert db.evaluation_runs.find_one({"_id": r3["_id"]})["status"] == "failed"
    db.jobs.update_many({"project_id": pid}, {"$set": {"status": "done"}})


def test_retention_purges_files_but_keeps_metrics(client, auth):
    db = get_db()
    pid = client.post("/api/v1/projects", json={"name": f"ret-{new_id()[:5]}"}, headers=auth).json()["id"]
    rid = new_id()
    key = f"artifacts/{pid}/{rid}/pr_curve.png"
    storage.put_bytes(key, b"png")
    db.evaluation_runs.insert_one({"_id": rid, "project_id": pid, "batch_id": new_id(), "status": "completed",
                                   "finished_at": now() - timedelta(days=40)})
    db.run_artifacts.insert_one({"_id": new_id(), "run_id": rid, "project_id": pid, "kind": "pr_curve", "storage_key": key})
    db.run_metrics.insert_one({"_id": new_id(), "run_id": rid, "project_id": pid, "metric_key": "map50", "value": 0.5, "class_id": None,
                               "iou_threshold": 0.5, "confidence_threshold": None, "aggregation": "macro"})
    base = au.purge_expired(db)
    assert not db.evaluation_runs.find_one({"_id": rid}).get("artifacts_purged")     # no retention configured for this project
    assert client.post(f"/api/v1/projects/{pid}/config", json={"retention_days": 30}, headers=auth).status_code == 201
    assert au.purge_expired(db) >= 1
    assert not storage.exists(key) and db.run_metrics.count_documents({"run_id": rid}) == 1
    assert db.evaluation_runs.find_one({"_id": rid})["artifacts_purged"] is True
    assert au.purge_expired(db) == 0                                                   # idempotent
