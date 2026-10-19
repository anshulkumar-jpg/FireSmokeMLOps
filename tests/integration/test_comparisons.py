from tests.conftest import make_user


def ids(exps):
    return [e["id"] for e in exps]


def test_default_is_latest_three_compatible_completed(client, done):
    auth, pid = done["auth"], done["pid"]
    r = client.get(f"/api/v1/projects/{pid}/comparisons/default", headers=auth).json()
    nums = [e["number"] for e in r["experiments"]]
    # experiment 3 (imgsz 416) is newest, so only protocol-compatible runs with it are kept -> just #3
    assert nums == [3]
    r = client.get(f"/api/v1/projects/{pid}/comparisons/default?mode=latest", headers=auth).json()
    assert [e["number"] for e in r["experiments"]] == [3, 2, 1]
    r = client.get(f"/api/v1/projects/{pid}/comparisons/default?mode=model&model_name=yolo11n", headers=auth).json()
    assert [e["number"] for e in r["experiments"]] == [2]
    assert client.get(f"/api/v1/projects/{pid}/comparisons/default?mode=bogus", headers=auth).status_code == 422


def test_comparison_data_per_dataset_and_aggregates(client, done):
    auth, pid = done["auth"], done["pid"]
    exps = {e["number"]: e for e in done["experiments"]}
    r = client.post(f"/api/v1/projects/{pid}/comparisons/data", headers=auth,
                    json={"experiment_ids": [exps[1]["id"], exps[2]["id"]], "include_per_class": True})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["comparable"] is True and not [w for w in d["warnings"] if w["code"] == "protocol_mismatch"]
    assert len(d["datasets"]) == 3 and len(d["common_datasets"]) == 3
    c = d["cells"][exps[1]["id"]][d["datasets"][0]["id"]]
    assert c["status"] == "completed" and 0 <= c["metrics"]["map50_95"] <= 1 and c["images"] == 6
    # per-dataset scores stay visible and aggregates are explicit macro means
    agg = d["aggregates"][exps[1]["id"]]["map50_95"]
    vals = [d["cells"][exps[1]["id"]][x["id"]]["metrics"]["map50_95"] for x in d["datasets"]]
    assert agg == sum(vals) / 3 and "macro" in d["aggregate_note"]
    assert d["per_class"][c["run_id"]]
    # a dataset only evaluated by experiment 3 -> unavailable for others, aggregate over common sets only
    d3 = client.post(f"/api/v1/projects/{pid}/comparisons/data", headers=auth,
                     json={"experiment_ids": [exps[1]["id"], exps[3]["id"]]}).json()
    codes = {w["code"] for w in d3["warnings"]}
    assert "protocol_mismatch" in codes and "missing_runs" in codes
    assert d3["comparable"] is False and d3["aggregates"][exps[1]["id"]] == {}
    assert "image_size" in next(w for w in d3["warnings"] if w["code"] == "protocol_mismatch")["message"]
    # dataset filter -> a single dataset
    one = client.post(f"/api/v1/projects/{pid}/comparisons/data", headers=auth,
                      json={"experiment_ids": [exps[1]["id"], exps[2]["id"]], "dataset_version_ids": [done["datasets"][0]]}).json()
    assert len(one["datasets"]) == 1


def test_curves_require_single_dataset(client, done):
    auth, pid = done["auth"], done["pid"]
    ex = [e["id"] for e in done["experiments"]][:2]
    assert client.post(f"/api/v1/projects/{pid}/comparisons/curves", headers=auth, json={"experiment_ids": ex}).status_code == 422
    r = client.post(f"/api/v1/projects/{pid}/comparisons/curves", headers=auth,
                    json={"experiment_ids": ex, "dataset_version_ids": [done["datasets"][0]]}).json()
    assert len(r) == 2 and all(i["curves"]["classes"] and i["confusion"]["labels"] for i in r)


def test_saved_comparisons_crud_and_isolation(client, done):
    auth, pid = done["auth"], done["pid"]
    ex = [e["id"] for e in done["experiments"]]
    r = client.post("/api/v1/comparisons", headers=auth, json={"project_id": pid, "name": "baseline", "experiment_ids": ex[:2]})
    assert r.status_code == 201
    cid = r.json()["id"]
    assert client.get(f"/api/v1/comparisons/{cid}", headers=auth).json()["experiment_ids"] == ex[:2]
    r = client.put(f"/api/v1/comparisons/{cid}", headers=auth, json={"project_id": pid, "name": "renamed", "experiment_ids": ex[::-1]})
    assert r.json()["experiment_ids"] == ex[::-1]          # reorder is persisted
    assert "renamed" in [c["name"] for c in client.get(f"/api/v1/projects/{pid}/comparisons", headers=auth).json()]
    other, _ = make_user(client, "cmpiso")
    assert client.get(f"/api/v1/comparisons/{cid}", headers=other).status_code == 404
    assert client.post(f"/api/v1/projects/{pid}/comparisons/data", headers=other, json={"experiment_ids": ex}).status_code == 404
    assert client.post("/api/v1/comparisons", headers=auth, json={"project_id": pid, "name": "x", "experiment_ids": ["nope"]}).status_code == 404
    assert client.delete(f"/api/v1/comparisons/{cid}", headers=auth).status_code == 200


def test_analytics_endpoints(client, done):
    auth, pid = done["auth"], done["pid"]
    ov = client.get(f"/api/v1/projects/{pid}/overview", headers=auth).json()
    assert ov["models"] == 2 and ov["completed_runs"] == 8 and ov["dataset_coverage"] == {"tested": 3, "available": 3}
    assert ov["best"]["label"].startswith("Run ") and 0 <= ov["best"]["score"] <= 1 and ov["trend"]["points"]
    hm = client.get(f"/api/v1/projects/{pid}/analytics/heatmap?metric=map50", headers=auth).json()
    assert len(hm["models"]) == 2 and len(hm["datasets"]) == 3 and len(hm["cells"]) == 6
    tr = client.get(f"/api/v1/projects/{pid}/analytics/tradeoff", headers=auth).json()
    assert len(tr["points"]) == 2 and all(p["latency_ms"] > 0 and p["size_mb"] > 1 for p in tr["points"])
    er = client.get(f"/api/v1/projects/{pid}/analytics/errors?experiment_ids={','.join(e['id'] for e in done['experiments'])}", headers=auth).json()
    assert len(er) == 8 and all(e["false_negatives"] is not None for e in er)
    dist = client.get(f"/api/v1/projects/{pid}/analytics/distribution", headers=auth).json()
    assert len(dist["models"]) == 2
    tr = client.get(f"/api/v1/projects/{pid}/analytics/trends?metric=recall", headers=auth).json()
    assert len(tr["points"]) == 3
