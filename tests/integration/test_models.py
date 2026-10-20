import io
import os
import pickle
import zipfile

from tests.conftest import SAMPLE_MODEL, make_user


def upload(client, auth, model_id, version, data=None, name="best.pt"):
    data = data if data is not None else SAMPLE_MODEL.read_bytes()
    return client.post(f"/api/v1/models/{model_id}/versions", headers=auth,
                       files={"file": (name, data, "application/octet-stream")},
                       data={"version": version, "architecture": "yolov8n", "imgsz": "640"})


def test_upload_inspect_immutability_and_approval(client, auth, project):
    pid = project["id"]
    m = client.post(f"/api/v1/projects/{pid}/models", json={"name": "yolov8n"}, headers=auth).json()
    r = upload(client, auth, m["id"], "v1")
    assert r.status_code == 201, r.text
    v = r.json()
    assert len(v["sha256"]) == 64 and "storage_key" not in v
    got = client.get(f"/api/v1/model-versions/{v['id']}", headers=auth).json()
    assert got["load_status"] == "loaded", got
    assert got["classes"]["0"] == "person" and got["num_params"] > 1000
    # project adopted the model's class mapping as a new config version
    assert client.get(f"/api/v1/projects/{pid}", headers=auth).json()["config"]["classes"]["0"] == "person"
    # immutable: same version or same checkpoint again -> 409
    assert upload(client, auth, m["id"], "v1").status_code == 409
    assert upload(client, auth, m["id"], "v2").status_code == 409
    # approval requires admin; viewer can't
    viewer, vu = make_user(client, "viewer")
    client.put(f"/api/v1/projects/{pid}/members", json={"email": vu["email"], "role": "ml_engineer"}, headers=auth)
    assert client.patch(f"/api/v1/model-versions/{v['id']}", json={"status": "approved"}, headers=viewer).status_code == 403
    r = client.patch(f"/api/v1/model-versions/{v['id']}", json={"status": "approved", "enabled": False}, headers=auth)
    assert r.json()["status"] == "approved" and r.json()["enabled"] is False
    assert client.patch(f"/api/v1/model-versions/{v['id']}", json={"status": "bogus"}, headers=auth).status_code == 422
    # signed download url
    url = client.get(f"/api/v1/model-versions/{v['id']}/download-url", headers=auth).json()["url"]
    d = client.get(url)
    assert d.status_code == 200 and len(d.content) == SAMPLE_MODEL.stat().st_size
    assert client.get(url[:-3] + "abc").status_code == 403


def test_malicious_and_invalid_checkpoints_rejected(client, auth, project):
    pid = project["id"]
    m = client.post(f"/api/v1/projects/{pid}/models", json={"name": "evil"}, headers=auth).json()

    class E:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("archive/data.pkl", pickle.dumps(E(), protocol=4))
    r = upload(client, auth, m["id"], "v1", buf.getvalue())
    assert r.status_code == 422 and "pickle" in r.text
    assert upload(client, auth, m["id"], "v2", b"not a zip at all").status_code == 422
    assert upload(client, auth, m["id"], "v3", b"x", name="weights.exe").status_code == 422
    assert upload(client, auth, m["id"], "../etc", b"x").status_code in (404, 422)


def test_scan_models_dir_and_cross_project_isolation(client, auth, project):
    pid = project["id"]
    r = client.post(f"/api/v1/projects/{pid}/models/scan", headers=auth).json()
    assert len(r["registered"]) >= 2, r
    again = client.post(f"/api/v1/projects/{pid}/models/scan", headers=auth).json()
    assert again["registered"] == [] and len(again["skipped"]) >= 2
    other, _ = make_user(client, "iso")
    vid = client.get(f"/api/v1/projects/{pid}/model-versions", headers=auth).json()[0]["id"]
    assert client.get(f"/api/v1/model-versions/{vid}", headers=other).status_code == 404
    assert client.get(f"/api/v1/projects/{pid}/models", headers=other).status_code == 404


def test_import_config_yaml_path_restricted(client, auth, project):
    pid = project["id"]
    bad = client.post(f"/api/v1/projects/{pid}/models/import-config", json={"yaml_path": "../../etc/passwd"}, headers=auth)
    assert bad.status_code == 422
    ok = client.post(f"/api/v1/projects/{pid}/models/import-config", json={}, headers=auth)
    assert ok.status_code == 200 and len(ok.json()["registered"]) == 2


def test_delete_wrong_model_upload_and_reupload(client, auth, project):
    pid = project["id"]
    m = client.post(f"/api/v1/projects/{pid}/models", json={"name": "wrongmodel"}, headers=auth).json()
    v = upload(client, auth, m["id"], "v1").json()
    assert client.delete(f"/api/v1/model-versions/{v['id']}", headers=auth).status_code == 200
    assert upload(client, auth, m["id"], "v1").status_code == 201           # same checkpoint + version are free again
    assert client.delete(f"/api/v1/models/{m['id']}", headers=auth).json()["versions"] == 1
    assert client.get(f"/api/v1/projects/{pid}/models", headers=auth).json() == []
    other, _ = make_user(client, "mdelother")
    assert client.delete(f"/api/v1/models/{m['id']}", headers=other).status_code == 404


def test_model_with_runs_cannot_be_deleted(client, done):
    mv = done["models"]["yolov8n"]
    assert client.delete(f"/api/v1/model-versions/{mv['id']}", headers=done["auth"]).status_code == 409
    assert client.delete(f"/api/v1/models/{mv['model_id']}", headers=done["auth"]).status_code == 409
