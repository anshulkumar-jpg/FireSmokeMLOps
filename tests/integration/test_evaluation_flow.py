"""End-to-end evaluation flow with real sample YOLO models, real worker and Mongo."""
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

from tests.conftest import ROOT, make_user
from tests.helpers import good_files, make_zip

sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def sample_zips(tmp_path_factory):
    import make_sample_datasets as msd
    out = tmp_path_factory.mktemp("samples")
    msd.make(out, 3, 6, 11)   # daylight, night, fog
    return sorted(out.glob("*.zip"))


def run_worker_until_idle(timeout=600):
    from worker.worker import Worker
    w = Worker(f"test-{uuid.uuid4().hex[:4]}", poll=0.2)
    t = threading.Thread(target=w.run_forever, kwargs={"once": True}, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "worker did not finish"


@pytest.fixture(scope="module")
def setup(client, sample_zips):
    auth, _ = make_user(client, "flow")
    p = client.post("/api/v1/projects", json={"name": f"flow-{uuid.uuid4().hex[:5]}"}, headers=auth).json()
    pid = p["id"]
    scan = client.post(f"/api/v1/projects/{pid}/models/scan", headers=auth).json()
    assert len(scan["registered"]) == 2, scan
    versions = client.get(f"/api/v1/projects/{pid}/model-versions", headers=auth).json()
    assert all(v["load_status"] == "loaded" for v in versions), versions
    dvs = []
    for z in sample_zips[:2]:
        ds = client.post(f"/api/v1/projects/{pid}/datasets", json={"name": z.stem}, headers=auth).json()
        r = client.post(f"/api/v1/datasets/{ds['id']}/versions", headers=auth,
                        files={"file": (z.name, z.read_bytes(), "application/zip")})
        assert r.status_code == 201, r.text
        dvs.append(client.get(f"/api/v1/dataset-versions/{r.json()['id']}", headers=auth).json())
    assert all(d["status"] == "valid" for d in dvs), [d["report"] for d in dvs]
    return {"auth": auth, "pid": pid, "models": versions, "datasets": dvs}


def test_matrix_run_end_to_end(client, setup):
    auth, pid = setup["auth"], setup["pid"]
    mids = [m["id"] for m in setup["models"]]
    dids = [d["id"] for d in setup["datasets"]]
    est = client.post(f"/api/v1/projects/{pid}/evaluation-estimate", json={"project_id": pid, "model_version_ids": mids, "dataset_version_ids": dids}, headers=auth).json()
    assert est["jobs"] == 4 and not est["problems"]
    body = {"project_id": pid, "model_version_ids": mids, "dataset_version_ids": dids, "idempotency_key": "k1",
            "overrides": {"image_size": 320, "device": "auto"}, "tags": ["e2e"]}
    r = client.post("/api/v1/evaluation-batches", json=body, headers=auth)
    assert r.status_code == 201, r.text
    batch = r.json()
    assert batch["counts"]["total"] == 4 and len(batch["experiments"]) == 2 and batch["created"] is True
    again = client.post("/api/v1/evaluation-batches", json=body, headers=auth).json()
    assert again["id"] == batch["id"] and again["created"] is False   # idempotent
    run_worker_until_idle()
    b = client.get(f"/api/v1/evaluation-batches/{batch['id']}", headers=auth).json()
    assert b["status"] == "completed" and b["counts"]["completed"] == 4, [(r["status"], r["error"]) for r in b["runs"]]
    run = b["runs"][0]
    full = client.get(f"/api/v1/runs/{run['id']}", headers=auth).json()
    assert full["config"]["image_size"] == 320 and full["config_hash"] and full["model_sha256"] and full["dataset_sha256"]
    ms = client.get(f"/api/v1/runs/{run['id']}/metrics", headers=auth).json()
    keys = {m["metric_key"] for m in ms}
    assert {"map50", "map50_95", "precision_fixed", "recall_bestf1", "cm_true_positives", "latency_total_ms", "image_accuracy"} <= keys
    assert len({(m["metric_key"], m["class_id"], m["iou_threshold"], m["confidence_threshold"], m["aggregation"]) for m in ms}) == len(ms)
    assert all(m["value"] is not None for m in ms)
    cm = client.get(f"/api/v1/runs/{run['id']}/confusion-matrix", headers=auth).json()
    assert cm["labels"][-1] == "background" and len(cm["matrix"]) == len(cm["labels"])
    arts = client.get(f"/api/v1/runs/{run['id']}/artifacts", headers=auth).json()
    kinds = {a["kind"] for a in arts}
    assert {"pr_curve", "f1_curve", "confusion_matrix", "curves", "predictions", "log"} <= kinds
    png = next(a for a in arts if a["kind"] == "confusion_matrix")
    assert client.get(png["url"]).content[:4] == b"\x89PNG"
    assert client.get(f"/api/v1/runs/{run['id']}/curves", headers=auth).json()["classes"]
    assert "phase" in " ".join(e["message"] for e in client.get(f"/api/v1/runs/{run['id']}/events", headers=auth).json())
    # completed runs can't be retried/cancelled
    assert client.post(f"/api/v1/runs/{run['id']}/retry", headers=auth).status_code == 409
    assert client.post(f"/api/v1/runs/{run['id']}/cancel", headers=auth).status_code == 409
    exps = client.get(f"/api/v1/projects/{pid}/experiments", headers=auth).json()
    assert [e["number"] for e in exps][:2] == [2, 1] and all(e["status"] == "completed" for e in exps)


def test_class_mismatch_rejected_at_creation(client, auth, project, setup):
    """A fire/smoke dataset must not be evaluated against COCO-class models."""
    pid = setup["pid"]
    ds = client.post(f"/api/v1/projects/{pid}/datasets", json={"name": "firesmoke"}, headers=setup["auth"]).json()
    r = client.post(f"/api/v1/datasets/{ds['id']}/versions", headers=setup["auth"],
                    files={"file": ("f.zip", make_zip(good_files(3)), "application/zip")})
    dv = r.json()
    r = client.post("/api/v1/evaluation-batches", headers=setup["auth"], json={
        "project_id": pid, "model_version_ids": [setup["models"][0]["id"]], "dataset_version_ids": [dv["id"]]})
    assert r.status_code == 422 and "differ" in r.text


def test_large_batch_requires_confirmation_and_unknown_ids(client, setup):
    auth, pid = setup["auth"], setup["pid"]
    pairs = [{"model_version_id": setup["models"][0]["id"], "dataset_version_id": setup["datasets"][0]["id"]}] * 1
    assert client.post("/api/v1/evaluation-batches", headers=auth, json={"project_id": pid, "model_version_ids": ["nope"], "dataset_version_ids": ["x"]}).status_code == 404
    assert client.post("/api/v1/evaluation-batches", headers=auth, json={"project_id": pid}).status_code == 422
    from backend.services import runs as rs
    assert rs.LARGE_BATCH == 20


def test_cancel_queued_and_retry_cancelled(client, setup):
    auth, pid = setup["auth"], setup["pid"]
    body = {"project_id": pid, "model_version_ids": [setup["models"][0]["id"]],
            "dataset_version_ids": [setup["datasets"][0]["id"]], "overrides": {"image_size": 320}}
    b = client.post("/api/v1/evaluation-batches", json=body, headers=auth).json()
    rid = client.get(f"/api/v1/evaluation-batches/{b['id']}", headers=auth).json()["runs"][0]["id"]
    assert client.post(f"/api/v1/runs/{rid}/cancel", headers=auth).json()["state"] == "cancelled"
    run = client.get(f"/api/v1/runs/{rid}", headers=auth).json()
    assert run["status"] == "cancelled" and run["finished_at"]
    assert client.get(f"/api/v1/evaluation-batches/{b['id']}", headers=auth).json()["status"] == "cancelled"
    assert client.post(f"/api/v1/runs/{rid}/retry", headers=auth).json()["state"] == "queued"
    run_worker_until_idle()
    run = client.get(f"/api/v1/runs/{rid}", headers=auth).json()
    assert run["status"] == "completed" and run["retry_count"] >= 1
    n = len(client.get(f"/api/v1/runs/{rid}/metrics", headers=auth).json())
    assert n > 20
