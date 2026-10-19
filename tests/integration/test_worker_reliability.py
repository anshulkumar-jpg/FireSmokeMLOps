import sys
import threading
import time
import uuid
from datetime import timedelta

import pytest

from backend import storage
from backend.db import get_db, now
from backend.services import jobqueue
from backend.services.sandbox import scrubbed_env
from tests.conftest import ROOT, make_user
from tests.integration.test_evaluation_flow import run_worker_until_idle, sample_zips  # noqa: F401

sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def env(client, sample_zips):  # noqa: F811
    auth, _ = make_user(client, "rel")
    pid = client.post("/api/v1/projects", json={"name": f"rel-{uuid.uuid4().hex[:5]}"}, headers=auth).json()["id"]
    client.post(f"/api/v1/projects/{pid}/models/scan", headers=auth)
    models = {m["name"]: m for m in client.get(f"/api/v1/projects/{pid}/model-versions", headers=auth).json()}
    z = sample_zips[0]
    ds = client.post(f"/api/v1/projects/{pid}/datasets", json={"name": "d"}, headers=auth).json()
    dv = client.post(f"/api/v1/datasets/{ds['id']}/versions", headers=auth, files={"file": (z.name, z.read_bytes(), "application/zip")}).json()
    return {"auth": auth, "pid": pid, "models": models, "dv": dv["id"]}


def new_run(client, env, model="yolov8n", **overrides):
    body = {"project_id": env["pid"], "model_version_ids": [env["models"][model]["id"]],
            "dataset_version_ids": [env["dv"]], "overrides": {"image_size": 320, **overrides}}
    b = client.post("/api/v1/evaluation-batches", json=body, headers=env["auth"])
    assert b.status_code == 201, b.text
    return client.get(f"/api/v1/evaluation-batches/{b.json()['id']}", headers=env["auth"]).json()["runs"][0]["id"]


def test_worker_crash_recovery_has_no_duplicate_metrics(client, env):
    db = get_db()
    rid = new_run(client, env)
    dead = jobqueue.claim(db, "dead-worker")           # a worker claims the job and then dies
    assert dead["run_id"] == rid and dead["attempts"] == 1
    db.jobs.update_one({"_id": dead["_id"]}, {"$set": {"heartbeat_at": now() - timedelta(minutes=10)}})
    db.evaluation_runs.update_one({"_id": rid}, {"$set": {"status": "running_inference"}})
    run_worker_until_idle()
    run = client.get(f"/api/v1/runs/{rid}", headers=env["auth"]).json()
    assert run["status"] == "completed" and run["attempts"] == 2
    rows = list(db.run_metrics.find({"run_id": rid}))
    idents = {(r["metric_key"], r["class_id"], r["iou_threshold"], r["confidence_threshold"], r["aggregation"]) for r in rows}
    assert len(idents) == len(rows) and rows
    assert db.confusion_matrices.count_documents({"run_id": rid}) == 1
    msgs = [e["message"] for e in db.run_events.find({"run_id": rid})]
    assert any("heartbeat lost" in m for m in msgs)


def test_completed_results_are_immutable(client, env):
    from worker.worker import Worker
    db = get_db()
    rid = new_run(client, env)
    run_worker_until_idle()
    before = db.run_metrics.count_documents({"run_id": rid})
    run = db.evaluation_runs.find_one({"_id": rid})
    w = Worker("late")
    # a late duplicate delivery must not rewrite a terminal run
    job = db.jobs.find_one({"run_id": rid})
    w.persist_success(job, run, run["current_attempt"], {"metrics": [{"metric_key": "map50", "value": 0.0, "class_id": None,
                      "iou_threshold": 0.5, "confidence_threshold": None, "aggregation": "macro", "unit": None,
                      "metric_metadata": {}}], "provenance": {"evaluator": "x"}, "n_images": 1, "files": []}, __import__("pathlib").Path("."), __import__("pathlib").Path("none"))
    assert db.run_metrics.count_documents({"run_id": rid}) == before
    assert db.run_metrics.find_one({"run_id": rid, "metric_key": "map50"})["value"] > 0


def test_cancel_running_job(client, env):
    from worker.worker import Worker
    db = get_db()
    rid = new_run(client, env, device="cpu", image_size=1280, batch_size=1)
    w = Worker("cancel-test", poll=0.2)
    t = threading.Thread(target=w.run_forever, kwargs={"once": True}, daemon=True)
    t.start()
    deadline = time.time() + 120
    while time.time() < deadline:
        s = db.evaluation_runs.find_one({"_id": rid})["status"]
        if s in ("running_inference", "calculating_metrics"):
            break
        time.sleep(0.2)
    assert client.post(f"/api/v1/runs/{rid}/cancel", headers=env["auth"]).json()["state"] == "cancelling"
    t.join(180)
    run = client.get(f"/api/v1/runs/{rid}", headers=env["auth"]).json()
    assert run["status"] == "cancelled", run["status"]
    assert run["terminal_reason"] and run["finished_at"]
    assert db.run_metrics.count_documents({"run_id": rid}) == 0
    batch = client.get(f"/api/v1/evaluation-batches/{run['batch_id']}", headers=env["auth"]).json()
    assert batch["status"] == "cancelled"


def test_timeout_is_enforced_and_not_retried(client, env):
    db = get_db()
    rid = new_run(client, env, device="cpu", image_size=1280, batch_size=1)
    db.evaluation_runs.update_one({"_id": rid}, {"$set": {"config.max_run_seconds": 1}})
    run_worker_until_idle()
    run = client.get(f"/api/v1/runs/{rid}", headers=env["auth"]).json()
    assert run["status"] == "failed" and run["error"]["kind"] == "timeout" and run["attempts"] == 1
    assert client.get(f"/api/v1/runs/{rid}/log", headers=env["auth"]).status_code == 200
    # a failed run can be retried and then completes (new attempt, same logical run)
    db.evaluation_runs.update_one({"_id": rid}, {"$set": {"config.max_run_seconds": 600, "config.device": "auto"}})
    assert client.post(f"/api/v1/runs/{rid}/retry", headers=env["auth"]).status_code == 200
    run_worker_until_idle()
    assert client.get(f"/api/v1/runs/{rid}", headers=env["auth"]).json()["status"] == "completed"


def test_tampered_model_checkpoint_is_rejected(client, env):
    db = get_db()
    rid = new_run(client, env, model="yolo11n")
    mv = db.model_versions.find_one({"_id": db.evaluation_runs.find_one({"_id": rid})["model_version_id"]})
    p = storage.resolve_key(mv["storage_key"])
    original = p.read_bytes()
    p.write_bytes(original + b"tamper")
    try:
        run_worker_until_idle()
    finally:
        p.write_bytes(original)
    run = client.get(f"/api/v1/runs/{rid}", headers=env["auth"]).json()
    assert run["status"] == "failed" and run["error"]["kind"] == "checksum_mismatch"


def test_child_environment_has_no_secrets(monkeypatch):
    monkeypatch.setenv("AUTOMLOPS_SECRET", "s3cret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "k")
    monkeypatch.setenv("MONGO_PASSWORD", "p")
    env = scrubbed_env()
    assert not any(k.startswith(("AUTOMLOPS", "AWS", "MONGO")) for k in env)
    assert "PATH" in env
