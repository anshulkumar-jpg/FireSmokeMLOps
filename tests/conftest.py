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
