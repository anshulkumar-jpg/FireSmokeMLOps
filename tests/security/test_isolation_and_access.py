"""Security tests: cross-project isolation on every project-owned route, role limits, signed URLs, traversal."""
import time

import pytest

from backend.security import sign_storage_key, verify_storage_signature
from tests.conftest import SAMPLE_MODEL, make_user


def owned_get_paths(client, done):
    auth, pid = done["auth"], done["pid"]
    exp = done["experiments"][0]["id"]
    run = client.get(f"/api/v1/projects/{pid}/runs?status=completed", headers=auth).json()[0]
    mv = done["models"]["yolov8n"]["id"]
    dv = done["datasets"][0]
    batch = client.get(f"/api/v1/projects/{pid}/evaluation-batches", headers=auth).json()[0]["id"]
    return [
        f"/projects/{pid}", f"/projects/{pid}/members", f"/projects/{pid}/audit", f"/projects/{pid}/config/history",
        f"/projects/{pid}/models", f"/projects/{pid}/model-versions", f"/projects/{pid}/datasets", f"/projects/{pid}/dataset-versions",
        f"/projects/{pid}/runs", f"/projects/{pid}/experiments", f"/projects/{pid}/evaluation-batches", f"/projects/{pid}/comparisons",
        f"/projects/{pid}/comparisons/default", f"/projects/{pid}/overview", f"/projects/{pid}/analytics/heatmap",
        f"/projects/{pid}/analytics/trends", f"/projects/{pid}/analytics/tradeoff", f"/projects/{pid}/analytics/distribution",
        f"/projects/{pid}/alerts", f"/projects/{pid}/reports", f"/projects/{pid}/schedules",
        f"/evaluation-batches/{batch}", f"/experiments/{exp}", f"/runs/{run['id']}", f"/runs/{run['id']}/metrics",
        f"/runs/{run['id']}/confusion-matrix", f"/runs/{run['id']}/curves", f"/runs/{run['id']}/artifacts",
        f"/runs/{run['id']}/events", f"/runs/{run['id']}/log", f"/model-versions/{mv}", f"/model-versions/{mv}/runs",
        f"/model-versions/{mv}/gates", f"/model-versions/{mv}/download-url", f"/dataset-versions/{dv}",
        f"/dataset-versions/{dv}/preview", f"/dataset-versions/{dv}/overlap?other={dv}",
    ]


def test_every_project_route_hides_data_from_non_members(client, done):
    auth = done["auth"]
    outsider, _ = make_user(client, "outsider")
    paths = owned_get_paths(client, done)
    assert len(paths) > 30
    for p in paths:
        ok = client.get(f"/api/v1{p}", headers=auth)
        assert ok.status_code == 200, (p, ok.status_code, ok.text[:200])
        bad = client.get(f"/api/v1{p}", headers=outsider)
        assert bad.status_code == 404, (p, bad.status_code)
        anon = client.get(f"/api/v1{p}")
        assert anon.status_code == 401, (p, anon.status_code)


def test_outsider_cannot_mutate(client, done):
    auth, pid = done["auth"], done["pid"]
    outsider, _ = make_user(client, "mut")
    run_id = client.get(f"/api/v1/projects/{pid}/runs?status=completed", headers=auth).json()[0]["id"]
    mv = done["models"]["yolov8n"]["id"]
    attempts = [
        ("post", f"/projects/{pid}/models", {"name": "x"}), ("post", f"/projects/{pid}/datasets", {"name": "x"}),
        ("post", "/evaluation-batches", {"project_id": pid, "model_version_ids": [mv], "dataset_version_ids": done["datasets"][:1]}),
        ("post", f"/runs/{run_id}/cancel", None), ("post", f"/runs/{run_id}/retry", None),
        ("patch", f"/model-versions/{mv}", {"enabled": False}), ("post", f"/model-versions/{mv}/promote", {}),
        ("post", "/reports", {"project_id": pid, "kind": "run", "ids": [run_id], "format": "json"}),
        ("post", f"/projects/{pid}/schedules", {"name": "x", "kind": "interval", "interval_minutes": 10}),
        ("put", f"/projects/{pid}/members", {"email": "a@b.co", "role": "owner"}),
        ("post", f"/projects/{pid}/config", {"note": "x"}), ("post", f"/projects/{pid}/models/scan", None),
    ]
    for method, path, body in attempts:
        r = getattr(client, method)(f"/api/v1{path}", headers=outsider, **({"json": body} if body is not None else {}))
        assert r.status_code in (403, 404), (method, path, r.status_code)


def test_viewer_is_read_only_but_can_export(client, done):
    auth, pid = done["auth"], done["pid"]
    viewer, vu = make_user(client, "ro")
    assert client.put(f"/api/v1/projects/{pid}/members", headers=auth, json={"email": vu["email"], "role": "viewer"}).status_code == 200
    mv = done["models"]["yolov8n"]
    run_id = client.get(f"/api/v1/projects/{pid}/runs?status=completed", headers=viewer).json()[0]["id"]
    assert client.get(f"/api/v1/runs/{run_id}/metrics", headers=viewer).status_code == 200
    assert client.post("/api/v1/reports", headers=viewer, json={"project_id": pid, "kind": "run", "ids": [run_id], "format": "csv"}).status_code == 201
    forbidden = [
        client.post("/api/v1/evaluation-batches", headers=viewer, json={"project_id": pid, "model_version_ids": [mv["id"]], "dataset_version_ids": done["datasets"][:1]}),
        client.post(f"/api/v1/runs/{run_id}/cancel", headers=viewer), client.post(f"/api/v1/runs/{run_id}/retry", headers=viewer),
        client.post(f"/api/v1/projects/{pid}/models/scan", headers=viewer), client.patch(f"/api/v1/model-versions/{mv['id']}", headers=viewer, json={"enabled": False}),
        client.get(f"/api/v1/model-versions/{mv['id']}/download-url", headers=viewer),
        client.post(f"/api/v1/projects/{pid}/datasets", headers=viewer, json={"name": "nope"}),
        client.post(f"/api/v1/models/{mv['model_id']}/versions", headers=viewer, files={"file": ("a.pt", b"x")}, data={"version": "z"}),
        client.post(f"/api/v1/projects/{pid}/schedules", headers=viewer, json={"name": "x", "kind": "interval", "interval_minutes": 10}),
        client.get(f"/api/v1/projects/{pid}/audit", headers=viewer), client.delete(f"/api/v1/projects/{pid}?confirm=x", headers=viewer),
    ]
    assert [r.status_code for r in forbidden] == [403] * len(forbidden)


def test_ml_engineer_cannot_administer(client, done):
    auth, pid = done["auth"], done["pid"]
    eng, eu = make_user(client, "mle")
    client.put(f"/api/v1/projects/{pid}/members", headers=auth, json={"email": eu["email"], "role": "ml_engineer"})
    mv = done["models"]["yolov8n"]["id"]
    assert client.patch(f"/api/v1/model-versions/{mv}", headers=eng, json={"status": "approved"}).status_code == 403   # approval = admin
    assert client.put(f"/api/v1/projects/{pid}/members", headers=eng, json={"email": eu["email"], "role": "owner"}).status_code == 403
    assert client.post(f"/api/v1/projects/{pid}/config", headers=eng, json={"note": "x"}).status_code == 403


def test_signed_urls_expire_and_are_bound_to_key():
    key = "artifacts/p/r/pr_curve.png"
    tok = sign_storage_key(key, ttl=1)
    assert verify_storage_signature(key, tok)
    assert not verify_storage_signature("artifacts/p/r/other.png", tok)
    time.sleep(1.2)
    assert not verify_storage_signature(key, tok)
    assert not verify_storage_signature(key, "garbage") and not verify_storage_signature(key, "1.2.3")


@pytest.mark.parametrize("key", ["models/../../etc/passwd", "../secret", "models//x", "nope/x", "models/a\\..\\b", "datasets/%2e%2e/x"])
def test_storage_endpoint_rejects_traversal_even_with_valid_signature(client, key):
    sig = sign_storage_key(key)
    r = client.get(f"/api/v1/storage/{key}?sig={sig}")
    assert r.status_code in (400, 404, 403), (key, r.status_code)


def test_jwt_tampering_and_expiry(client, auth):
    token = auth["Authorization"].split()[1]
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token[:-3]}abc"}).status_code == 401
    import jwt as pyjwt
    from datetime import datetime, timedelta, timezone
    expired = pyjwt.encode({"sub": "x", "exp": datetime.now(timezone.utc) - timedelta(minutes=1)}, "test-secret-0123456789abcdef0123456789abcdef", algorithm="HS256")
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
    forged = pyjwt.encode({"sub": "x"}, "wrong-secret-wrong-secret-wrong-secret-1", algorithm="HS256")
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401
    none_alg = pyjwt.encode({"sub": "x"}, None, algorithm="none")
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {none_alg}"}).status_code == 401


def test_model_name_and_version_injection_rejected(client, auth, project):
    pid = project["id"]
    for bad in ["../x", "a/b", "x" * 80, "a b;rm", ""]:
        r = client.post(f"/api/v1/projects/{pid}/models", json={"name": bad}, headers=auth)
        assert r.status_code in (422,), (bad, r.status_code)
    m = client.post(f"/api/v1/projects/{pid}/models", json={"name": "ok"}, headers=auth).json()
    r = client.post(f"/api/v1/models/{m['id']}/versions", headers=auth, files={"file": ("best.pt", SAMPLE_MODEL.read_bytes())}, data={"version": "../../evil"})
    assert r.status_code == 422


def test_mongo_operator_injection_in_login_and_ids(client):
    r = client.post("/api/v1/auth/login", json={"email": {"$ne": ""}, "password": "password123"})
    assert r.status_code == 422
    assert client.get("/api/v1/runs/%7B%22%24ne%22%3A1%7D", headers={"Authorization": "Bearer x"}).status_code == 401
