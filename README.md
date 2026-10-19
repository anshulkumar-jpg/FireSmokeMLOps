# AutoMLOps — automated model testing, evaluation and comparison

A local-first platform for registering YOLO models, uploading independent test datasets, running every model against
every dataset in isolated worker jobs, and comparing runs (latest 3 compatible by default, drag-and-drop for the rest).
Built for the fire & smoke detection project, but class-agnostic.

> **Storage/DB choice:** per project requirements this uses a **local MongoDB** (not Supabase). Auth is local (bcrypt + JWT),
> files live in a private local object store with signed, expiring URLs, and the job queue is a durable Mongo-backed queue.
> See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the full mapping from the original design.

```
React SPA ──► FastAPI (auth · RBAC · validation · audit) ──► MongoDB (metadata · metrics · queue)
                       │                                          ▲
                       ▼                                          │
              private object store   ◄──────  Worker(s) ──────────┘
     (models/datasets/artifacts/reports)        │ one isolated child process per model×dataset job
                                                ▼  (scrubbed env, no DB credentials, timeout, cooperative cancel)
                                       Ultralytics evaluator (GPU/CPU)
```

## Quick start (Windows / Linux / macOS)

Prerequisites: Python 3.11+, Node 20+, a MongoDB server (the script below installs a portable build on Windows),
optionally an NVIDIA GPU (CPU works too).

```bash
pip install -r requirements.txt            # add torch CUDA wheels first if you want GPU: https://pytorch.org
powershell -File scripts/start_mongo.ps1   # Windows: downloads + starts MongoDB 7 on 127.0.0.1:27017
                                           # elsewhere: any mongod / `docker run -p 27017:27017 mongo:7`
python scripts/download_sample_models.py   # yolov8n + yolo11n sample weights -> models/
python scripts/make_sample_datasets.py     # 10 sample YOLO test datasets -> data/sample_datasets/*.zip
(cd frontend && npm install && npm run build)

python -m uvicorn backend.main:app --port 8000      # API + UI  -> http://127.0.0.1:8000
python -m worker.worker                             # evaluation worker (start several for parallelism)
python scripts/seed_demo.py                         # optional: demo user, models, 10 datasets, 20 evaluation jobs
```

Demo login after seeding: `demo@example.com` / `demo12345`. For UI development run `npm run dev` in `frontend/`
(proxies `/api` to port 8000).

Docker: `cp .env.example .env`, edit secrets, then `docker compose up --build` (GPU instructions inside the compose file;
the compose setup is provided but was not exercised in the development environment, which had no running Docker daemon).

### Configuration (environment variables, all optional)

| Variable | Default | Meaning |
| --- | --- | --- |
| `AUTOMLOPS_MONGO_URI` / `AUTOMLOPS_MONGO_DB` | `mongodb://127.0.0.1:27017` / `automlops` | database |
| `AUTOMLOPS_SECRET` | generated into `data/.secret` | JWT + signed-URL key (≥ 32 chars in production) |
| `AUTOMLOPS_STORAGE_ROOT` | `./storage` | private object store |
| `AUTOMLOPS_MODELS_ROOT` | `./models` | the **only** directory the model scanner will read |
| `AUTOMLOPS_ALLOW_REGISTER` | `true` | allow self-registration (disable after creating users) |
| `AUTOMLOPS_MAX_MODEL_BYTES`, `_MAX_ZIP_BYTES`, `_MAX_ZIP_FILES`, `_MAX_COMPRESSION_RATIO` | 1 GiB, 4 GiB, 200 000, 200 | upload / archive limits |
| `AUTOMLOPS_MAX_ATTEMPTS`, `_STALE_JOB_SECONDS` | 3, 60 | retry budget, worker-loss detection |

## What is implemented

* **Projects** — CRUD/archive/delete (typed confirmation), **versioned** configuration (class map, ranking metric, protocol
  defaults, alert thresholds, quality gates), members with roles `viewer < ml_engineer < admin < owner`, audit log.
* **Models** — `.pt` upload (extension, size, ZIP signature, **static pickle scan** that rejects `os`/`subprocess`/… imports),
  SHA-256, immutable versions (re-uploading a version or an identical checkpoint → 409), sandboxed load inspection
  (class names, parameter count), directory scanner restricted to the configured root, `configs/models.yaml` import,
  enable/disable, approve/reject/deprecate, signed download.
* **Datasets** — ZIP upload with progress/retry, **safe extraction** (path traversal, absolute paths, symlinks, nested
  archives, file-count/size/compression-ratio bombs), `yaml.safe_load`, label validation (class ids, normalised coordinates,
  columns), image decoding, **empty-label vs missing-label distinction** (configurable policy), orphan labels, duplicate
  images, cross-dataset overlap, annotated preview gallery with class filter, versioning, archive/restore/guarded delete.
* **Evaluation** — one logical run per model×dataset pair (`N models × M datasets = N·M` jobs), batch/experiment grouping,
  explicit-pair mode, large-batch confirmation, idempotency keys, resolved-config **immutable snapshot**
  (defaults → evaluation.yaml → project → model → run overrides), class-mapping rejection, per-attempt records, heartbeats,
  bounded exponential-backoff retries (never for deterministic failures), OOM retry with smaller batch, cooperative
  cancellation with enforced kill, hard timeout, stale-job recovery, guarded final write (no duplicate/late results).
* **Metrics** (Ultralytics evaluator, pinned version recorded) — mAP50/50-95/75, per-class AP, P/R/F1 at the **best-F1** point
  *and* (separately) at an exact **fixed operating confidence**, confusion matrix (raw matrix + images; fire-as-smoke,
  missed, background-FP breakdown), PR/F1/P/R curves, image-level TP/TN/FP/FN/accuracy (defined separately from detection
  metrics), latency/throughput/peak GPU+RAM, params, predictions, logs, checksums, software versions.
  Undefined metrics are **absent (shown as “n/a”), never zero**.
* **Comparison** — latest-3-compatible default (also: latest, per model), search, add/remove, **drag-and-drop** add and
  reorder, saved comparisons, dataset subset filter, protocol/class-mapping/dataset-version warnings, macro aggregates only
  over datasets common to all runs and only when protocols match, per-dataset tables with image/instance counts, heatmap,
  PR/F1 overlays, confusion matrices, per-class AP, FP/FN, accuracy-vs-speed.
* **Analytics / reports / automation** — trends, model×dataset heatmap, tradeoff scatters, error and distribution views;
  JSON/CSV/PDF exports generated from stored results with protocol + checksums; alerts (low mAP, low per-class recall,
  latency budget, negative-dataset FP rate, failures, **regression vs approved version**); quality gates and an explicit,
  audited promotion action; nightly/interval/on-new-dataset schedules and auto-evaluation of new model versions.

## Tests

```bash
python -m pytest tests -q        # needs MongoDB; ~2–3 min (runs real YOLO sample models through the real worker)
cd frontend && npx tsc --noEmit  # type check
```

`tests/unit` (dataset validator, ZIP attacks, metric formulas against Ultralytics `DetMetrics`/`ConfusionMatrix` on synthetic
ground truth), `tests/integration` (API ↔ Mongo ↔ worker ↔ sample YOLO models; crash recovery, cancel, timeout, tamper
detection, comparisons, reports, automation), `tests/security` (cross-project isolation, malicious archives/checkpoints,
signed URLs), `tests/end_to_end` (UI contract flow).

## Security notes and honest limits

* Every route enforces authentication and project membership; non-members receive **404** (project ids are not credentials).
  Storage is never public; downloads use HMAC-signed URLs that expire in minutes. Secrets are never sent to the browser or
  to the evaluation child (its environment is allow-listed).
* `.pt` files are pickle-based. The platform statically scans them and only loads them in a child process with a scrubbed
  environment, no DB credentials and a timeout — this is **process-level isolation, not a sandbox**. A determined malicious
  checkpoint that passes the scan could still run code as the worker user; for untrusted uploads run workers in the provided
  Docker image (unprivileged user, internal network, read-only model mount) and keep `ALLOW_REGISTER` closed.
* MongoDB in the quick start has no auth on `127.0.0.1`; the compose file enables auth and keeps it off the host network.
* Webhooks/e-mail notifications are not implemented (alerts are in-app) to avoid SSRF surface; the model-training CI trigger
  is the authenticated `POST /api/v1/evaluation-batches` endpoint (use `idempotency_key`).
* The sample datasets are pseudo-labelled by `yolov8n` on two bundled images and then augmented: they exercise the platform,
  they are **not** meaningful benchmarks (yolov8n will look unrealistically good on them).
