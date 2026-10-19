# AutoMLOps — Implementation Plan

Local-first ML evaluation platform for the Fire & Smoke detection project.

## Deviations from the original design (user rules)

| Original design        | This implementation                                                         |
| ---------------------- | --------------------------------------------------------------------------- |
| Supabase Postgres      | **Local MongoDB** (7.x, installed to `~/mongodb`, `scripts/start_mongo.ps1`) |
| Supabase Auth + RLS    | Local users (bcrypt) + JWT; per-project RBAC enforced in every API route     |
| Supabase Storage       | Local private object store (`storage/<bucket>/…`) + HMAC signed, expiring URLs |
| Redis + Celery         | Durable Mongo-backed job queue (atomic claim, heartbeat, retry/backoff, stale recovery) |
| Next.js                | React + TypeScript + Vite SPA, served by FastAPI                             |
| Test models            | Ultralytics sample weights (`yolov8n`, `yolo11n`) via `scripts/download_sample_models.py` |

Everything else (FastAPI, Ultralytics evaluator, isolated worker subprocesses, comparison UI) follows the spec.

## Architecture

```
React SPA ──► FastAPI (auth, RBAC, validation, audit) ──► MongoDB (metadata, metrics, queue)
                         │                                    ▲
                         ▼                                    │
                 Local object store  ◄──── Worker(s) ────────┘
              (models/datasets/artifacts/       │  spawns per job
               reports/manifests)               ▼
                                     Evaluator subprocess (restricted env,
                                     no DB creds, timeout, cooperative cancel)
```

## Task list (each task = one commit)

1.  **Scaffold**: repo layout, configs, plan, ignore rules, MongoDB scripts.
2.  **Core backend**: settings, Mongo layer + indexes, JWT auth, RBAC, audit log, local signed storage.
3.  **Projects**: CRUD, archive, versioned project config (class map, protocol, ranking metric), members/roles.
4.  **Model registry**: upload `.pt` (signature, checksum, size limit), immutable versions, scanner for configured root, YAML import, approve/reject/deprecate, enable/disable, load-inspection in sandbox subprocess.
5.  **Dataset registry**: safe ZIP validator (traversal, symlink, bombs, nesting), YAML + label + image validation, empty-vs-missing labels, duplicates, overlap, versioning, preview with boxes, archive/restore/delete.
6.  **Queue + worker**: Mongo job queue, attempts, heartbeats, retries with backoff, cancel, stale recovery, scheduler loop.
7.  **Evaluator**: Ultralytics adapter, fixed vs best-F1 operating point, per-class metrics, confusion matrix (raw + image), PR/F1 curves, image-level metrics, latency/throughput/memory, predictions, reproducibility snapshot.
8.  **Evaluation API**: config precedence + immutable snapshot, batches, experiments, runs, idempotency, cancel/retry, metrics/artifacts/events/logs, signed downloads.
9.  **Comparison & analytics API**: latest-N compatible default, saved comparisons, protocol/class-mapping warnings, heatmap, trends, accuracy-vs-speed, dashboard overview.
10. **Reports & automation**: JSON/CSV/PDF reports from stored results, alerts, regression detection, quality gates + promotion, schedules, auto-evaluate new versions.
11. **Frontend**: all menus (Overview, Projects, Models, Datasets, Test Runs, Comparisons with drag-and-drop, Analytics, Reports, Schedules, Team, Settings).
12. **Tests**: unit (metrics, parsing), integration (API ↔ Mongo ↔ worker ↔ real YOLO samples), security (ZIP/path traversal, RBAC isolation), E2E.
13. **Packaging**: Docker Compose, README, sample-data scripts, final verification.

## Data model (MongoDB collections)

`users, projects, project_members, project_configs, models, model_versions, datasets, dataset_versions, evaluation_configs, evaluation_batches, experiments, evaluation_runs, run_attempts, run_metrics, confusion_matrices, run_artifacts, run_events, comparisons, reports, schedules, alerts, audit_logs, jobs, counters`

Key rules: string-UUID `_id`; `project_id` on every project-owned doc; numeric metrics with
`(run_id, metric_key, class_id, iou, conf, aggregation)` unique; completed runs immutable (finalize is a guarded
conditional update); big blobs (curves, predictions, plots) in object storage only.

## Status (all tasks complete)

| # | Task | Status | Evidence |
| - | ---- | ------ | -------- |
| 1 | Scaffold | done | repo layout, configs, scripts |
| 2 | Core backend | done | `tests/integration/test_auth.py` |
| 3 | Projects | done | `test_projects.py` |
| 4 | Model registry | done | `test_models.py` (scan, immutability, malicious pickle) |
| 5 | Dataset registry | done | `test_datasets.py`, `tests/unit/test_dataset_validator.py` |
| 6 | Queue + worker | done | `test_worker_reliability.py`, `test_queue_and_retention.py` |
| 7 | Evaluator | done | `tests/unit/test_metrics.py`, real YOLO sample runs in integration tests |
| 8 | Evaluation API | done | `test_evaluation_flow.py` |
| 9 | Comparison & analytics | done | `test_comparisons.py` |
| 10 | Reports & automation | done | `test_reports.py`, `test_automation.py` |
| 11 | Frontend | done | `npm run build`, manually exercised in the browser pane (all routes, drag-and-drop, launch, run detail) |
| 12 | Tests | done | `python -m pytest tests` — unit, integration, security, end-to-end |
| 13 | Packaging | done (compose untested) | `docker/Dockerfile`, `docker-compose.yml`, README |

### Known gaps / deliberate scope decisions

* Docker Compose files were written but not run (no Docker daemon in the dev environment).
* Child-process isolation is not a hardened sandbox (see README security notes); use the Docker worker for untrusted uploads.
* Notifications are in-app only (no e-mail/webhook, to avoid SSRF surface).
* Evaluation backend is Ultralytics detection only; `evaluator/adapters/` is the extension point for other frameworks.
* "Confidence sweep" is delivered as the stored P/R/F1-vs-confidence curves (and fixed vs best-F1 operating points), not as extra re-runs.
* Sample datasets are synthetic pseudo-labelled data for platform testing only.
