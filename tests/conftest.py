import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_tmp = Path(tempfile.mkdtemp(prefix="automlops_test_"))
os.environ["AUTOMLOPS_MONGO_DB"] = "automlops_test"
os.environ["AUTOMLOPS_DATA_DIR"] = str(_tmp / "data")
os.environ["AUTOMLOPS_STORAGE_ROOT"] = str(_tmp / "storage")
os.environ["AUTOMLOPS_CACHE_ROOT"] = str(_tmp / "cache")
os.environ["AUTOMLOPS_JOBS_ROOT"] = str(_tmp / "jobs")
os.environ["AUTOMLOPS_MODELS_ROOT"] = str(ROOT / "models")
os.environ["AUTOMLOPS_SECRET"] = "test-secret-0123456789abcdef0123456789abcdef"

from fastapi.testclient import TestClient  # noqa: E402

from backend.db import ensure_indexes, get_client  # noqa: E402
from backend.main import app  # noqa: E402

SAMPLE_MODEL = ROOT / "models" / "yolov8n-sample" / "best.pt"


@pytest.fixture(scope="session", autouse=True)
def _db():
    c = get_client()
    c.drop_database("automlops_test")
    ensure_indexes()
    yield
    c.drop_database("automlops_test")
    shutil.rmtree(_tmp, ignore_errors=True)


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


def make_user(client, prefix="u"):
    email = f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
    r = client.post("/api/v1/auth/register", json={"email": email, "password": "password123"})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}, r.json()["user"]


@pytest.fixture()
def auth(client):
    return make_user(client)[0]


@pytest.fixture()
def project(client, auth):
    r = client.post("/api/v1/projects", json={"name": f"proj-{uuid.uuid4().hex[:6]}"}, headers=auth)
    assert r.status_code == 201, r.text
    return r.json()


# ---- shared heavy fixtures (real sample YOLO models + real worker) -----------------------------------------------

def run_worker_until_idle(timeout=900):
    import threading
    from worker.worker import Worker
    w = Worker(f"test-{uuid.uuid4().hex[:4]}", poll=0.2)
    t = threading.Thread(target=w.run_forever, kwargs={"once": True}, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "worker did not finish"


@pytest.fixture(scope="session")
def sample_zips(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_sample_datasets as msd
    out = tmp_path_factory.mktemp("samples")
    msd.make(out, 3, 6, 11)   # daylight, night, fog
    return sorted(out.glob("*.zip"))


@pytest.fixture(scope="session")
def done(client, sample_zips):
    """A project with 3 completed experiments: 2 models x 3 datasets (imgsz 320) + 1 run under another protocol."""
    auth, _ = make_user(client, "done")
    pid = client.post("/api/v1/projects", json={"name": f"done-{uuid.uuid4().hex[:5]}"}, headers=auth).json()["id"]
    client.post(f"/api/v1/projects/{pid}/models/scan", headers=auth)
    models = {m["name"]: m for m in client.get(f"/api/v1/projects/{pid}/model-versions", headers=auth).json()}
    dvs = []
    for z in sample_zips:
        ds = client.post(f"/api/v1/projects/{pid}/datasets", json={"name": z.stem}, headers=auth).json()
        r = client.post(f"/api/v1/datasets/{ds['id']}/versions", headers=auth, files={"file": (z.name, z.read_bytes(), "application/zip")})
        assert r.status_code == 201, r.text
        dvs.append(r.json()["id"])
    body = {"project_id": pid, "model_version_ids": [m["id"] for m in models.values()], "dataset_version_ids": dvs,
            "overrides": {"image_size": 320}}
    assert client.post("/api/v1/evaluation-batches", json=body, headers=auth).status_code == 201
    body2 = {"project_id": pid, "model_version_ids": [models["yolov8n"]["id"]], "dataset_version_ids": dvs[:2],
             "overrides": {"image_size": 416}, "tags": ["other-protocol"]}
    assert client.post("/api/v1/evaluation-batches", json=body2, headers=auth).status_code == 201
    run_worker_until_idle()
    exps = client.get(f"/api/v1/projects/{pid}/experiments", headers=auth).json()
    assert len(exps) == 3 and all(e["status"] == "completed" for e in exps), exps
    return {"auth": auth, "pid": pid, "models": models, "datasets": dvs, "experiments": exps}
