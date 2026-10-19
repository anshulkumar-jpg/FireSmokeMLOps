import csv
import io
import json

from tests.conftest import make_user


def test_json_csv_pdf_reports_match_stored_results(client, done):
    auth, pid = done["auth"], done["pid"]
    runs = client.get(f"/api/v1/projects/{pid}/runs?status=completed", headers=auth).json()
    run = runs[0]
    stored = {(m["metric_key"], m["class_id"], m["aggregation"]): m["value"]
              for m in client.get(f"/api/v1/runs/{run['id']}/metrics", headers=auth).json()}
    # JSON
    r = client.post("/api/v1/reports", headers=auth, json={"project_id": pid, "kind": "run", "ids": [run["id"]], "format": "json"})
    assert r.status_code == 201, r.text
    rep = r.json()
    assert len(rep["sha256"]) == 64 and rep["metric_protocols"]
    body = client.get(rep["url"]).content
    data = json.loads(body)
    assert data["meta"]["source_ids"] == [run["id"]] and data["meta"]["protocols"] and data["meta"]["created_at"]
    rows = {(m["metric_key"], m["class_id"], m["aggregation"]): m["value"] for m in data["runs"][0]["metrics"]}
    assert rows == stored                                  # export == database records
    assert data["runs"][0]["model"]["sha256"] and data["runs"][0]["dataset"]["sha256"]
    # CSV
    csv_rep = client.post("/api/v1/reports", headers=auth, json={"project_id": pid, "kind": "run", "ids": [run["id"]], "format": "csv"}).json()
    rows = list(csv.DictReader(io.StringIO(client.get(csv_rep["url"]).text)))
    assert len(rows) == len(stored)
    m = next(x for x in rows if x["metric_key"] == "map50" and x["aggregation"] == "macro")
    assert abs(float(m["value"]) - stored[("map50", None, "macro")]) < 1e-12
    # PDF (run + comparison)
    pdf = client.post("/api/v1/reports", headers=auth, json={"project_id": pid, "kind": "run", "ids": [run["id"]], "format": "pdf"}).json()
    assert client.get(pdf["url"]).content[:5] == b"%PDF-"
    exps = [e["id"] for e in done["experiments"]][:2]
    cp = client.post("/api/v1/reports", headers=auth, json={"project_id": pid, "kind": "comparison", "ids": exps, "format": "pdf"}).json()
    assert client.get(cp["url"]).content[:5] == b"%PDF-"
    cj = client.post("/api/v1/reports", headers=auth, json={"project_id": pid, "kind": "comparison", "ids": exps, "format": "csv"}).json()
    assert "map50_95" in client.get(cj["url"]).text
    assert client.get(f"/api/v1/reports/{rep['id']}", headers=auth).json()["status"] == "ready"
    assert len(client.get(f"/api/v1/projects/{pid}/reports", headers=auth).json()) >= 5


def test_report_validation_and_access(client, done):
    auth, pid = done["auth"], done["pid"]
    other, _ = make_user(client, "repiso")
    run_id = client.get(f"/api/v1/projects/{pid}/runs?status=completed", headers=auth).json()[0]["id"]
    ok = {"project_id": pid, "kind": "run", "ids": [run_id], "format": "json"}
    assert client.post("/api/v1/reports", headers=other, json=ok).status_code == 404
    assert client.post("/api/v1/reports", headers=auth, json={**ok, "format": "docx"}).status_code == 422
    assert client.post("/api/v1/reports", headers=auth, json={**ok, "ids": ["nope"]}).status_code == 404
    rid = client.post("/api/v1/reports", headers=auth, json=ok).json()["id"]
    assert client.get(f"/api/v1/reports/{rid}", headers=other).status_code == 404
