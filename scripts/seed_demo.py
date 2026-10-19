"""Seed a running AutoMLOps instance with a demo project, sample YOLO models and 10 sample test datasets.

    python scripts/seed_demo.py [--api http://127.0.0.1:8000] [--email demo@example.com] [--password demo12345]
                                [--no-run]

Requires: API + worker running, sample datasets generated (scripts/make_sample_datasets.py), sample models present
(scripts/download_sample_models.py).
"""
import argparse
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--email", default="demo@example.com")
    ap.add_argument("--password", default="demo12345")
    ap.add_argument("--project", default="SampleDetection")
    ap.add_argument("--no-run", action="store_true", help="only register assets, do not launch evaluations")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.api + "/api/v1", timeout=120)

    r = c.post("/auth/login", json={"email": a.email, "password": a.password})
    if r.status_code != 200:
        r = c.post("/auth/register", json={"email": a.email, "password": a.password})
    r.raise_for_status()
    c.headers["Authorization"] = f"Bearer {r.json()['token']}"

    projects = c.get("/projects").json()
    proj = next((p for p in projects if p["name"] == a.project), None) or c.post("/projects", json={"name": a.project}).json()
    pid = proj["id"]
    print("project", pid)

    print("scanning models directory:", c.post(f"/projects/{pid}/models/scan").json()["registered"])
    time.sleep(1)
    zips = sorted((ROOT / "data" / "sample_datasets").glob("*.zip"))
    if not zips:
        sys.exit("no sample datasets: run scripts/make_sample_datasets.py first")
    existing = {d["name"] for d in c.get(f"/projects/{pid}/datasets").json()}
    for z in zips:
        if z.stem in existing:
            continue
        ds = c.post(f"/projects/{pid}/datasets", json={"name": z.stem}).json()
        with open(z, "rb") as f:
            r = c.post(f"/datasets/{ds['id']}/versions", files={"file": (z.name, f, "application/zip")})
        r.raise_for_status()
        print("uploaded", z.name, r.json()["version"])
    for _ in range(60):
        vs = c.get(f"/projects/{pid}/dataset-versions").json()
        if all(v["status"] in ("valid", "invalid") for v in vs):
            break
        time.sleep(1)
    print({v["name"]: v["status"] for v in vs})
    if a.no_run:
        return
    models = [m for m in c.get(f"/projects/{pid}/model-versions").json() if m["load_status"] == "loaded"]
    dsv = [v["id"] for v in vs if v["status"] == "valid"]
    if not models or not dsv:
        sys.exit("models not loaded yet or no valid datasets; retry in a few seconds")
    body = {"project_id": pid, "model_version_ids": [m["id"] for m in models], "dataset_version_ids": dsv,
            "overrides": {"image_size": 640}, "tags": ["seed"], "confirm": True, "idempotency_key": "seed-640"}
    r = c.post("/evaluation-batches", json=body)
    print("batch 1:", r.status_code, r.json().get("counts", r.text))
    body2 = {**body, "overrides": {"image_size": 320}, "tags": ["seed", "low-res"], "idempotency_key": "seed-320",
             "model_version_ids": [models[0]["id"]]}
    r = c.post("/evaluation-batches", json=body2)
    print("batch 2:", r.status_code, r.json().get("counts", r.text))
    print(f"\nlogin: {a.email} / {a.password}")


if __name__ == "__main__":
    main()
