import copy
import uuid
from datetime import timedelta

from backend.db import get_db, new_id, now
from backend.services import automation as au
from tests.conftest import make_user
from tests.helpers import good_files, make_zip


def cancel_queued(client, auth, pid):
    for r in client.get(f"/api/v1/projects/{pid}/runs?status=queued", headers=auth).json():
        client.post(f"/api/v1/runs/{r['id']}/cancel", headers=auth)


def set_config(client, auth, pid, **patch):
    r = client.post(f"/api/v1/projects/{pid}/config", headers=auth, json=patch)
    assert r.status_code == 201, r.text


def test_alerts_for_low_map_recall_latency_and_failures(client, done):
    auth, pid = done["auth"], done["pid"]
    db = get_db()
    set_config(client, auth, pid, alerts={"min_map50_95": 0.999, "min_recall": 0.999, "max_latency_ms": 0.0001})
    run = db.evaluation_runs.find_one({"project_id": pid, "status": "completed", "dataset_name": {"$regex": "daylight"}})
    au.on_run_finished(db, run["_id"])
    au.on_run_finished(db, run["_id"])    # idempotent: no duplicate alerts
    kinds = [a["kind"] for a in client.get(f"/api/v1/projects/{pid}/alerts", headers=auth).json() if a["run_id"] == run["_id"]]
    assert sorted(kinds) == sorted(set(kinds)) and {"low_map", "latency_budget"} <= set(kinds)
    alert = client.get(f"/api/v1/projects/{pid}/alerts", headers=auth).json()[0]
    assert client.post(f"/api/v1/projects/{pid}/alerts/{alert['id']}/resolve", headers=auth).status_code == 200
    # failed run -> run_failed alert
    failed = copy.deepcopy(run)
    failed.update({"_id": new_id(), "batch_id": new_id(), "status": "failed", "error": {"kind": "timeout", "message": "boom"}})
    au.on_run_finished(db, failed["_id"]) if db.evaluation_runs.insert_one(failed) else None
    assert any(a["kind"] == "run_failed" for a in client.get(f"/api/v1/projects/{pid}/alerts", headers=auth).json())
    db.evaluation_runs.delete_one({"_id": failed["_id"]})
    set_config(client, auth, pid, alerts={"min_map50_95": None, "min_recall": None, "max_latency_ms": None})


def test_regression_vs_approved_version_is_flagged(client, done):
    auth, pid = done["auth"], done["pid"]
    db = get_db()
    run = db.evaluation_runs.find_one({"project_id": pid, "status": "completed", "model_name": "yolov8n", "dataset_name": {"$regex": "night"}})
    mv = db.model_versions.find_one({"_id": run["model_version_id"]})
    old = {**mv, "_id": new_id(), "version": "v0-approved", "status": "approved", "sha256": "f" * 64}
    db.model_versions.insert_one(old)
    ref = copy.deepcopy(run)
    ref.update({"_id": new_id(), "batch_id": new_id(), "model_version_id": old["_id"], "finished_at": now() - timedelta(days=1),
                "summary": {**run["summary"], "map50_95": min(1.0, run["summary"]["map50_95"] + 0.2)}})
    db.evaluation_runs.insert_one(ref)
    try:
        db.alerts.delete_many({"run_id": run["_id"], "kind": "regression"})
        au.on_run_finished(db, run["_id"])
        al = [a for a in client.get(f"/api/v1/projects/{pid}/alerts", headers=auth).json() if a["kind"] == "regression" and a["run_id"] == run["_id"]]
        assert al and al[0]["severity"] == "critical" and "approved v0-approved" in al[0]["message"]
        ov = client.get(f"/api/v1/projects/{pid}/overview", headers=auth).json()
        assert any(r["kind"] == "regression" for r in ov["regressions"])
    finally:
        db.evaluation_runs.delete_one({"_id": ref["_id"]})
        db.model_versions.delete_one({"_id": old["_id"]})


def test_gates_and_explicit_promotion(client, done):
    auth, pid = done["auth"], done["pid"]
    mv = done["models"]["yolo11n"]
    # not approved yet -> promotion refused
    assert client.post(f"/api/v1/model-versions/{mv['id']}/promote", headers=auth, json={}).status_code == 409
    assert client.patch(f"/api/v1/model-versions/{mv['id']}", headers=auth, json={"status": "approved"}).status_code == 200
    set_config(client, auth, pid, quality_gates={"min_map50_95": 0.9999, "min_recall_per_class": 0.9999})
    g = client.get(f"/api/v1/model-versions/{mv['id']}/gates", headers=auth).json()
    assert g["passed"] is False and any(c["name"] == "min_map50_95" and not c["passed"] for c in g["checks"])
    r = client.post(f"/api/v1/model-versions/{mv['id']}/promote", headers=auth, json={"note": "try"})
    assert r.status_code == 409 and "gates" in r.text
    set_config(client, auth, pid, quality_gates={"min_map50_95": 0.0, "min_recall_per_class": 0.0, "max_latency_ms": 10_000})
    g = client.get(f"/api/v1/model-versions/{mv['id']}/gates", headers=auth).json()
    assert g["passed"] is True, g
    r = client.post(f"/api/v1/model-versions/{mv['id']}/promote", headers=auth, json={"note": "ship it"})
    assert r.status_code == 200 and r.json()["stage"] == "production" and r.json()["promotion_gate_report"]["passed"]
    audit = client.get(f"/api/v1/projects/{pid}/audit", headers=auth).json()
    assert any(a["action"] == "model_version.promote" for a in audit)
    # an ml_engineer cannot promote
    eng, eu = make_user(client, "eng")
    client.put(f"/api/v1/projects/{pid}/members", headers=auth, json={"email": eu["email"], "role": "ml_engineer"})
    assert client.post(f"/api/v1/model-versions/{mv['id']}/promote", headers=eng, json={}).status_code == 403


def test_schedules_tick_is_idempotent_and_run_now(client, done):
    auth, pid = done["auth"], done["pid"]
    db = get_db()
    assert client.post(f"/api/v1/projects/{pid}/schedules", headers=auth, json={"name": "bad", "kind": "weekly"}).status_code == 422
    assert client.post(f"/api/v1/projects/{pid}/schedules", headers=auth, json={"name": "x", "kind": "interval"}).status_code == 422
    r = client.post(f"/api/v1/projects/{pid}/schedules", headers=auth, json={
        "name": "nightly-regression", "kind": "interval", "interval_minutes": 60, "model_selection": "approved",
        "overrides": {"image_size": 320}})
    assert r.status_code == 201
    sid = r.json()["id"]
    before = db.evaluation_batches.count_documents({"project_id": pid})
    db.schedules.update_one({"_id": sid}, {"$set": {"next_run_at": now() - timedelta(minutes=1)}})
    au.tick(db)
    au.tick(db)                                        # second tick: not due anymore -> no duplicate batch
    assert db.evaluation_batches.count_documents({"project_id": pid}) == before + 1
    b = db.evaluation_batches.find_one({"project_id": pid, "trigger": "schedule:nightly-regression"})
    assert b and b["pairs_requested"] == 3 and "scheduled" in b["tags"]       # approved yolo11n x 3 datasets
    assert db.schedules.find_one({"_id": sid})["next_run_at"] > now()
    sch = client.get(f"/api/v1/projects/{pid}/schedules", headers=auth).json()[0]
    assert sch["last_batch_id"] == b["_id"]
    cancel_queued(client, auth, pid)
    assert client.post(f"/api/v1/schedules/{sid}/run-now", headers=auth).status_code == 200
    cancel_queued(client, auth, pid)
    assert client.put(f"/api/v1/schedules/{sid}", headers=auth, json={"name": "n", "kind": "nightly", "at_time": "03:30", "enabled": False}).json()["next_run_at"] is None
    assert client.delete(f"/api/v1/schedules/{sid}", headers=auth).status_code == 200


def test_auto_evaluate_new_models_and_new_datasets(client, sample_zips):
    auth, _ = make_user(client, "auto")
    pid = client.post("/api/v1/projects", json={"name": f"auto-{uuid.uuid4().hex[:5]}"}, headers=auth).json()["id"]
    db = get_db()
    # one model first (adopts COCO classes), then a tiny matching dataset
    from tests.conftest import SAMPLE_MODEL
    m = client.post(f"/api/v1/projects/{pid}/models", json={"name": "m"}, headers=auth).json()
    client.post(f"/api/v1/models/{m['id']}/versions", headers=auth, files={"file": ("best.pt", SAMPLE_MODEL.read_bytes(), "x")}, data={"version": "v1"})
    names = {int(k): v for k, v in client.get(f"/api/v1/projects/{pid}", headers=auth).json()["config"]["classes"].items()}
    ds = client.post(f"/api/v1/projects/{pid}/datasets", json={"name": "tiny"}, headers=auth).json()
    client.post(f"/api/v1/datasets/{ds['id']}/versions", headers=auth, files={"file": ("t.zip", make_zip(good_files(3, names=names)), "x")})
    set_config(client, auth, pid, auto_evaluate_new_models=True)
    sch = client.post(f"/api/v1/projects/{pid}/schedules", headers=auth, json={"name": "on-ds", "kind": "on_new_dataset", "model_selection": "enabled"})
    assert sch.status_code == 201
    # upload a second model version -> automatically evaluated on all compatible test datasets
    from tests.conftest import ROOT
    other = (ROOT / "models" / "yolo11n-sample" / "best.pt").read_bytes()
    m2 = client.post(f"/api/v1/projects/{pid}/models", json={"name": "m2"}, headers=auth).json()
    r = client.post(f"/api/v1/models/{m2['id']}/versions", headers=auth, files={"file": ("best.pt", other, "x")}, data={"version": "v1"})
    assert r.status_code == 201
    auto = list(db.evaluation_batches.find({"project_id": pid, "trigger": "auto"}))
    assert len(auto) == 1 and auto[0]["pairs_requested"] == 1 and "new-model" in auto[0]["tags"]
    # a new dataset version triggers the on_new_dataset schedule for enabled models
    ds2 = client.post(f"/api/v1/projects/{pid}/datasets", json={"name": "tiny2"}, headers=auth).json()
    client.post(f"/api/v1/datasets/{ds2['id']}/versions", headers=auth, files={"file": ("t.zip", make_zip(good_files(4, names=names)), "x")})
    trig = list(db.evaluation_batches.find({"project_id": pid, "trigger": "schedule:on-ds"}))
    assert len(trig) == 1 and trig[0]["pairs_requested"] == 2
    cancel_queued(client, auth, pid)
    assert db.evaluation_runs.count_documents({"project_id": pid, "status": "queued"}) == 0
