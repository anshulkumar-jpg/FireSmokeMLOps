"""MongoDB access + index definitions."""
import uuid
from datetime import datetime, timezone

from pymongo import ASCENDING, DESCENDING, MongoClient

from .config import get_settings

_client = None


def now():
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


def get_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(get_settings().mongo_uri, tz_aware=True, serverSelectionTimeoutMS=5000)
    return _client


def get_db():
    return get_client()[get_settings().mongo_db]


def reset_client():
    global _client
    if _client is not None:
        _client.close()
    _client = None


def next_seq(db, name: str, scope: str) -> int:
    doc = db.counters.find_one_and_update(
        {"_id": f"{name}:{scope}"}, {"$inc": {"seq": 1}}, upsert=True, return_document=True
    )
    return doc["seq"]


def ensure_indexes(db=None):
    db = db if db is not None else get_db()
    A, D = ASCENDING, DESCENDING
    db.users.create_index("email", unique=True)
    db.projects.create_index("slug", unique=True)
    db.project_members.create_index([("project_id", A), ("user_id", A)], unique=True)
    db.project_members.create_index("user_id")
    db.project_configs.create_index([("project_id", A), ("version", A)], unique=True)
    db.models.create_index([("project_id", A), ("name", A)], unique=True)
    db.model_versions.create_index([("model_id", A), ("version", A)], unique=True)
    db.model_versions.create_index([("project_id", A), ("created_at", D)])
    db.datasets.create_index([("project_id", A), ("name", A)], unique=True)
    db.dataset_versions.create_index([("dataset_id", A), ("version", A)], unique=True)
    db.dataset_versions.create_index([("project_id", A), ("created_at", D)])
    db.evaluation_configs.create_index([("project_id", A), ("version", A)], unique=True)
    db.evaluation_batches.create_index([("project_id", A), ("created_at", D)])
    db.evaluation_batches.create_index(
        [("project_id", A), ("idempotency_key", A)],
        unique=True, partialFilterExpression={"idempotency_key": {"$type": "string"}},
    )
    db.experiments.create_index([("project_id", A), ("number", A)], unique=True)
    db.experiments.create_index([("project_id", A), ("created_at", D)])
    db.evaluation_runs.create_index(
        [("batch_id", A), ("model_version_id", A), ("dataset_version_id", A)], unique=True
    )
    db.evaluation_runs.create_index([("project_id", A), ("status", A), ("created_at", D)])
    db.evaluation_runs.create_index("experiment_id")
    db.run_attempts.create_index([("run_id", A), ("attempt", A)], unique=True)
    db.run_metrics.create_index(
        [("run_id", A), ("metric_key", A), ("class_id", A),
         ("iou_threshold", A), ("confidence_threshold", A), ("aggregation", A)],
        unique=True,
    )
    db.run_metrics.create_index([("project_id", A), ("metric_key", A)])
    db.confusion_matrices.create_index("run_id", unique=True)
    db.run_artifacts.create_index([("run_id", A), ("kind", A)])
    db.run_events.create_index([("run_id", A), ("ts", A)])
    db.comparisons.create_index([("project_id", A), ("created_at", D)])
    db.reports.create_index([("project_id", A), ("created_at", D)])
    db.schedules.create_index([("project_id", A)])
    db.alerts.create_index([("project_id", A), ("created_at", D)])
    db.audit_logs.create_index([("project_id", A), ("ts", D)])
    db.jobs.create_index([("status", A), ("priority", D), ("created_at", A)])
    db.jobs.create_index("run_id", unique=True)
