"""User journey as the UI performs it: pages are served, then the same API sequence the SPA drives."""
from backend.config import REPO_ROOT


def test_spa_and_deep_links_are_served(client):
    dist = REPO_ROOT / "frontend" / "dist"
    if not dist.exists():
        import pytest
        pytest.skip("frontend not built (npm run build)")
    root = client.get("/")
    assert root.status_code == 200 and "<div id=\"root\">" in root.text
    assert client.get("/comparisons").text == root.text          # client-side route -> index.html
    assert client.get("/runs/abc").text == root.text
    assert client.get("/api/v1/does-not-exist").status_code == 404
    assert client.get("/../../etc/passwd").status_code in (200, 404)  # never serves files outside dist
    assert "root:" not in client.get("/%2e%2e/%2e%2e/etc/passwd").text
    asset = next((dist / "assets").glob("*.js")).name
    assert client.get(f"/assets/{asset}").status_code == 200


def test_comparison_workflow_and_reopening_a_run(client, done):
    auth, pid = done["auth"], done["pid"]
    # 1. Comparisons opens with the default selection (latest compatible completed runs)
    default = client.get(f"/api/v1/projects/{pid}/comparisons/default?n=3", headers=auth).json()
    assert 1 <= len(default["experiment_ids"]) <= 3
    # 2. the user drags another run in -> data endpoint with the new selection, with a protocol warning if incompatible
    all_exps = client.get(f"/api/v1/projects/{pid}/experiments", headers=auth).json()
    sel = default["experiment_ids"] + [e["id"] for e in all_exps if e["id"] not in default["experiment_ids"]][:1]
    cmp1 = client.post(f"/api/v1/projects/{pid}/comparisons/data", headers=auth, json={"experiment_ids": sel}).json()
    assert [e["id"] for e in cmp1["experiments"]] == sel          # order preserved (reordering is supported)
    rev = client.post(f"/api/v1/projects/{pid}/comparisons/data", headers=auth, json={"experiment_ids": sel[::-1]}).json()
    assert [e["id"] for e in rev["experiments"]] == sel[::-1]
    # 3. save the named comparison, reload it
    saved = client.post("/api/v1/comparisons", headers=auth, json={"project_id": pid, "name": "journey", "experiment_ids": sel}).json()
    assert client.get(f"/api/v1/comparisons/{saved['id']}", headers=auth).json()["experiment_ids"] == sel
    # 4. a single dataset / subset selection keeps per-dataset scores visible
    d0 = done["datasets"][0]
    sub = client.post(f"/api/v1/projects/{pid}/comparisons/data", headers=auth, json={"experiment_ids": sel, "dataset_version_ids": [d0]}).json()
    assert [d["id"] for d in sub["datasets"]] == [d0]
    # 5. reopening a previous run shows identical stored results and configuration
    run = client.get(f"/api/v1/projects/{pid}/runs?status=completed", headers=auth).json()[-1]
    a = client.get(f"/api/v1/runs/{run['id']}", headers=auth).json()
    ma = client.get(f"/api/v1/runs/{run['id']}/metrics", headers=auth).json()
    # ... even after the project's configuration has since changed
    client.post(f"/api/v1/projects/{pid}/config", headers=auth, json={"evaluation": {"image_size": 1280}, "note": "journey"})
    b = client.get(f"/api/v1/runs/{run['id']}", headers=auth).json()
    mb = client.get(f"/api/v1/runs/{run['id']}/metrics", headers=auth).json()
    assert a["config"] == b["config"] and a["config_hash"] == b["config_hash"] and a["summary"] == b["summary"]
    assert ma == mb and b["config"]["image_size"] != 1280
    client.post(f"/api/v1/projects/{pid}/config", headers=auth, json={"evaluation": {"image_size": 640}})
    # 6. export matches database
    rep = client.post("/api/v1/reports", headers=auth, json={"project_id": pid, "kind": "comparison", "ids": sel, "format": "json"}).json()
    import json
    payload = json.loads(client.get(rep["url"]).content)
    assert [e["id"] for e in payload["comparison"]["experiments"]] == sel
    assert payload["meta"]["protocols"]


def test_failed_run_is_visible_with_reason_and_batch_is_partial(client, done):
    """49/50-style behaviour: a batch with one failed job is 'partial', never 'completed'."""
    from backend.db import get_db
    from backend.services import runs as rs
    db = get_db()
    batch_id = db.evaluation_batches.find_one({"project_id": done["pid"]})["_id"]
    victim = db.evaluation_runs.find_one({"batch_id": batch_id, "status": "completed"})
    db.evaluation_runs.update_one({"_id": victim["_id"]}, {"$set": {"status": "failed", "error": {"kind": "inference_failed", "message": "x"}}})
    try:
        assert rs.refresh_batch(db, batch_id) == "partial"
        b = client.get(f"/api/v1/evaluation-batches/{batch_id}", headers=done["auth"]).json()
        assert b["status"] == "partial" and b["counts"]["failed"] == 1 and b["counts"]["completed"] == b["counts"]["total"] - 1
    finally:
        db.evaluation_runs.update_one({"_id": victim["_id"]}, {"$set": {"status": "completed", "error": None}})
        assert rs.refresh_batch(db, batch_id) == "completed"
