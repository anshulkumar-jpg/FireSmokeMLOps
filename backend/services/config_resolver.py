"""Evaluation configuration defaults and strict precedence resolution.

Precedence (lowest -> highest):
  built-in defaults / configs/evaluation.yaml -> project defaults -> model-specific overrides -> explicit run overrides
The fully resolved config is stored as an immutable snapshot on every run.
"""
import copy
import hashlib
import json
from pathlib import Path

import yaml

from ..config import REPO_ROOT

BUILTIN_EVAL = {
    "protocol_version": "1.0",
    "task": "detect",
    "image_size": 640,
    "confidence_threshold": 0.001,
    "operating_confidence": 0.25,
    "nms_iou_threshold": 0.7,
    "max_detections": 300,
    "batch_size": 16,
    "device": "auto",
    "confidence_sweep": True,
    "save_predictions": True,
    "save_plots": True,
    "fail_on_class_mismatch": True,
    "max_run_seconds": 3600,
    "deterministic": True,
    "benchmark": False,
}

ALLOWED_KEYS = set(BUILTIN_EVAL)
RANKING_METRICS = ["map50_95", "map50", "precision", "recall", "f1"]

DEFAULT_ALERTS = {
    "min_map50_95": None,
    "min_recall": None,
    "max_latency_ms": None,
    "max_negative_fp_images_ratio": None,
    "regression_tolerance": 0.02,
}

DEFAULT_GATES = {
    "min_map50_95": None,
    "min_recall_per_class": None,
    "max_latency_ms": None,
    "max_peak_gpu_mb": None,
    "require_no_failures": True,
}


def file_defaults() -> dict:
    p = REPO_ROOT / "configs" / "evaluation.yaml"
    if p.is_file():
        data = yaml.safe_load(p.read_text()) or {}
        return {k: v for k, v in (data.get("evaluation") or {}).items() if k in ALLOWED_KEYS}
    return {}


def clean_overrides(overrides: dict | None) -> dict:
    return {k: v for k, v in (overrides or {}).items() if k in ALLOWED_KEYS and v is not None}


def validate_eval(cfg: dict) -> list[str]:
    errs = []
    if not (32 <= int(cfg["image_size"]) <= 4096):
        errs.append("image_size must be between 32 and 4096")
    for k in ("confidence_threshold", "operating_confidence", "nms_iou_threshold"):
        if not (0 <= float(cfg[k]) <= 1):
            errs.append(f"{k} must be within [0, 1]")
    if cfg["device"] not in ("auto", "cpu", "gpu") and not str(cfg["device"]).startswith("cuda"):
        errs.append("device must be auto, cpu, gpu or cuda:N")
    if int(cfg["batch_size"]) < 1:
        errs.append("batch_size must be >= 1")
    if int(cfg["max_run_seconds"]) < 10:
        errs.append("max_run_seconds must be >= 10")
    return errs


def resolve(project_eval: dict | None, model_overrides: dict | None, run_overrides: dict | None) -> dict:
    cfg = copy.deepcopy(BUILTIN_EVAL)
    cfg.update(file_defaults())
    for layer in (project_eval, model_overrides, run_overrides):
        cfg.update(clean_overrides(layer))
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def protocol_key(cfg: dict, classes: dict) -> str:
    """Runs are metric-comparable only if this key matches."""
    basis = {
        "protocol_version": cfg["protocol_version"], "image_size": cfg["image_size"],
        "conf": cfg["confidence_threshold"], "iou": cfg["nms_iou_threshold"],
        "max_det": cfg["max_detections"], "classes": {str(k): v for k, v in sorted(classes.items(), key=lambda kv: int(kv[0]))},
    }
    return hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()[:12]


def normalize_classes(names) -> dict:
    """Accept list or {id: name}; return {"0": "fire", ...} with string keys (Mongo-safe)."""
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {str(int(k)): str(v) for k, v in (names or {}).items()}


def classes_compatible(a: dict, b: dict) -> bool:
    na = {k: v.strip().lower() for k, v in normalize_classes(a).items()}
    nb = {k: v.strip().lower() for k, v in normalize_classes(b).items()}
    return na == nb
