"""Ultralytics YOLO detection evaluation adapter.

Runs in a restricted child process. Produces: structured metrics, curves, confusion matrix, rendered plots,
raw predictions, runtime/resource statistics and a reproducibility snapshot.
"""
from __future__ import annotations

import gzip
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

from .. import metrics as M
from .. import plots as P


class EvalError(Exception):
    def __init__(self, kind: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.kind, self.retryable = kind, retryable


class Cancelled(Exception):
    pass


class Progress:
    def __init__(self, path: Path, cancel_file: Path):
        self.path, self.cancel_file = Path(path), Path(cancel_file)
        self.state = {"phase": "starting", "done": 0, "total": 0, "ts": time.time()}

    def update(self, phase=None, done=None, total=None):
        if phase is not None:
            self.state["phase"] = phase
        if done is not None:
            self.state["done"] = done
        if total is not None:
            self.state["total"] = total
        self.state["ts"] = time.time()
        # Progress is best-effort telemetry and must never fail an evaluation. On Windows os.replace can raise
        # PermissionError while the supervising worker has the file open for reading, so retry briefly and then skip.
        tmp = self.path.with_suffix(".tmp")
        for attempt in range(5):
            try:
                tmp.write_text(json.dumps(self.state))
                os.replace(tmp, self.path)
                return
            except OSError:
                time.sleep(0.02 * (attempt + 1))

    def check_cancel(self):
        if self.cancel_file.exists():
            raise Cancelled()


def seed_everything(seed=0, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(pref: str):
    import torch
    cuda = torch.cuda.is_available()
    if pref == "cpu":
        return "cpu"
    if pref in ("gpu",) or str(pref).startswith("cuda"):
        if not cuda:
            raise EvalError("device_unavailable", "GPU requested but CUDA is not available")
        return int(str(pref).split(":")[1]) if ":" in str(pref) else 0
    return 0 if cuda else "cpu"


def versions() -> dict:
    import torch
    import ultralytics
    v = {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
         "numpy": np.__version__, "platform": platform.platform(), "cuda": torch.version.cuda}
    if torch.cuda.is_available():
        v["gpu"] = torch.cuda.get_device_name(0)
    return v


def _peak_ram_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 1e6
    except Exception:  # noqa: BLE001
        return None


def evaluate(spec: dict) -> dict:
    cfg = spec["config"]
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    prog = Progress(spec["progress_file"], spec["cancel_file"])
    t0 = time.time()
    prog.update("validating")

    import torch
    from ultralytics import YOLO

    seed_everything(0, cfg.get("deterministic", True))
    device = resolve_device(cfg.get("device", "auto"))
    dev_name = "cpu" if device == "cpu" else f"cuda:{device}"
    ds = spec["dataset"]
    root = Path(spec["dataset_root"])
    images_dir = root / ds["images_dir"]
    labels_dir = root / ds["labels_dir"]
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise EvalError("dataset_invalid", "dataset directories missing from extracted dataset")
    ds_classes = {int(k): v for k, v in ds["classes"].items()}

    try:
        model = YOLO(spec["weights"])
    except Exception as e:  # noqa: BLE001
        raise EvalError("model_load_failed", f"{type(e).__name__}: {e}"[:400])
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    names = {int(k): v for k, v in names.items()}
    if cfg.get("fail_on_class_mismatch", True):
        a = {k: str(v).strip().lower() for k, v in names.items()}
        b = {k: str(v).strip().lower() for k, v in ds_classes.items()}
        if a != b:
            raise EvalError("class_mismatch", f"model classes {sorted(names.values())[:6]}... do not match dataset classes "
                                              f"{sorted(ds_classes.values())[:6]}...")
    prog.check_cancel()

    # ultralytics wants train+val keys; we point everything at the immutable test split
    data_yaml = out / "eval_data.yaml"
    import yaml
    data_yaml.write_text(yaml.safe_dump({
        "path": str(root.resolve()), "train": ds["images_dir"], "val": ds["images_dir"], "test": ds["images_dir"],
        "names": {int(k): v for k, v in ds_classes.items()},
    }))
    n_images = sum(1 for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"))
    batch = int(cfg.get("batch_size", 16))
    imgsz = int(cfg["image_size"])
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()

    prog.update("running_inference", 0, n_images)

    def on_batch(v):
        prog.check_cancel()
        done = min(n_images, (getattr(v, "batch_i", 0) + 1) * batch)
        prog.update(done=done)

    model.add_callback("on_val_batch_end", on_batch)
    try:
        res = model.val(data=str(data_yaml), split="val", imgsz=imgsz, batch=batch, conf=cfg["confidence_threshold"],
                        iou=cfg["nms_iou_threshold"], max_det=int(cfg["max_detections"]), device=device, workers=0,
                        plots=True, verbose=False, save_json=False, project=str(out / "ultralytics"), name="val",
                        exist_ok=True, half=False, rect=True, deterministic=bool(cfg.get("deterministic", True)))
    except torch.cuda.OutOfMemoryError as e:
        raise EvalError("oom", f"CUDA out of memory: {e}"[:300], retryable=True)
    except Cancelled:
        raise
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise EvalError("oom", str(e)[:300], retryable=True)
        raise EvalError("inference_failed", f"{type(e).__name__}: {e}"[:400])
    prog.check_cancel()

    prog.update("predicting", 0, n_images)
    per_image, preds, cm = predict_pass(model, images_dir, labels_dir, cfg, device, imgsz, batch, prog, names)

    prog.update("calculating_metrics")
    nt = getattr(res, "nt_per_class", None)
    ex = M.extract(res.box, cm, names, float(cfg["operating_confidence"]),
                   nt_per_class=nt, n_images=n_images)
    metrics = ex["metrics"]
    metrics += M.image_level_metrics(per_image, float(cfg["operating_confidence"]))
    params = sum(p.numel() for p in model.model.parameters())
    peak_gpu = torch.cuda.max_memory_allocated() / 1e6 if device != "cpu" else None
    metrics += M.runtime_metrics(dict(res.speed), n_images, peak_gpu, _peak_ram_mb(), params, dev_name, batch)
    if cfg.get("benchmark"):
        metrics += benchmark(model, images_dir, imgsz, device, cfg)
    metrics.append(M.metric("eval_duration_s", time.time() - t0, aggregation="none", unit="s"))

    files: list[dict] = []
    if cfg.get("save_plots", True):
        for p in P.render_curves(ex["curves"], out) + P.render_confusion(ex["confusion"], out) + P.render_per_class_ap(metrics, out):
            files.append({"kind": p.stem, "file": p.name, "content_type": "image/png"})
    if ex["curves"]:
        (out / "curves.json").write_text(json.dumps(ex["curves"]))
        files.append({"kind": "curves", "file": "curves.json", "content_type": "application/json"})
    if ex["confusion"]:
        (out / "confusion_matrix.json").write_text(json.dumps(ex["confusion"]))
        files.append({"kind": "confusion_matrix_data", "file": "confusion_matrix.json", "content_type": "application/json"})
    if cfg.get("save_predictions", True):
        with gzip.open(out / "predictions.json.gz", "wt") as f:
            json.dump(preds, f)
        files.append({"kind": "predictions", "file": "predictions.json.gz", "content_type": "application/gzip"})

    return {
        "ok": True, "metrics": metrics, "confusion": ex["confusion"], "files": files,
        "provenance": {"evaluator": M.EVALUATOR_NAME, "versions": versions(), "device": dev_name,
                       "batch_size": batch, "image_size": imgsz, "best_f1_confidence": ex["best_conf"],
                       "operating_confidence": cfg["operating_confidence"], "present_classes": ex["present_classes"],
                       "matching_policy": "ultralytics greedy IoU matching, 101-point interpolated AP",
                       "deterministic": bool(cfg.get("deterministic", True))},
        "n_images": n_images,
    }


def _read_gt(label_file: Path):
    """Ground truth as (cls[N], xyxy-normalized[N,4]) numpy arrays."""
    rows = []
    if label_file.is_file():
        for ln in label_file.read_text().splitlines():
            t = ln.split()
            if len(t) == 5:
                rows.append([float(v) for v in t])
    if not rows:
        return np.zeros((0,)), np.zeros((0, 4))
    a = np.asarray(rows)
    xy = np.stack([a[:, 1] - a[:, 3] / 2, a[:, 2] - a[:, 4] / 2, a[:, 1] + a[:, 3] / 2, a[:, 2] + a[:, 4] / 2], 1)
    return a[:, 0], xy


def predict_pass(model, images_dir: Path, labels_dir: Path, cfg, device, imgsz, batch, prog: Progress, names: dict):
    """Second pass collecting per-image predictions; builds the confusion matrix at the *operating* confidence
    (Ultralytics' own val matrix is built at the near-zero collection confidence, which is not meaningful)."""
    import torch
    from ultralytics.utils.metrics import ConfusionMatrix
    op_conf = float(cfg["operating_confidence"])
    cm = ConfusionMatrix(names=names, task="detect")
    cm.conf, cm.iou_thres = op_conf, 0.45
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
    files = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    per_image, preds = [], {}
    for start in range(0, len(files), batch):
        prog.check_cancel()
        chunk = files[start:start + batch]
        results = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=cfg["confidence_threshold"],
                                iou=cfg["nms_iou_threshold"], max_det=int(cfg["max_detections"]), device=device,
                                verbose=False, half=False)
        for p, r in zip(chunk, results):
            rel = str(p.relative_to(images_dir)).replace(os.sep, "/")
            b = r.boxes
            confs = b.conf.tolist() if b is not None and len(b) else []
            gt_cls, gt_xy = _read_gt((labels_dir / p.relative_to(images_dir)).with_suffix(".txt"))
            per_image.append({"gt": int(len(gt_cls)), "max_conf": max(confs) if confs else 0.0})
            dets = {"cls": b.cls.cpu().float() if confs else torch.zeros(0), "conf": b.conf.cpu().float() if confs else torch.zeros(0),
                    "bboxes": b.xyxyn.cpu().float() if confs else torch.zeros((0, 4))}
            cm.process_batch(dets, {"cls": torch.as_tensor(gt_cls).float(), "bboxes": torch.as_tensor(gt_xy).float()},
                             conf=op_conf, iou_thres=0.45)
            if cfg.get("save_predictions", True) and confs:
                preds[rel] = [[int(c), round(float(s), 4), *[round(float(v), 5) for v in xy]]
                              for c, s, xy in zip(b.cls.tolist(), confs, b.xyxyn.tolist())]
        prog.update("predicting", min(len(files), start + batch), len(files))
    return per_image, preds, cm


def benchmark(model, images_dir: Path, imgsz, device, cfg) -> list[dict]:
    exts = (".jpg", ".jpeg", ".png")
    files = [str(p) for p in sorted(images_dir.rglob("*")) if p.suffix.lower() in exts][:32]
    out = []
    if not files:
        return out
    import torch
    for bs in (1, 4, 8):
        model.predict(files[:bs], imgsz=imgsz, device=device, verbose=False)  # warmup
        if device != "cpu":
            torch.cuda.synchronize()
        t = time.perf_counter()
        n = 0
        for i in range(0, len(files), bs):
            model.predict(files[i:i + bs], imgsz=imgsz, device=device, verbose=False, conf=cfg["operating_confidence"])
            n += len(files[i:i + bs])
        if device != "cpu":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t
        out.append(M.metric(f"bench_throughput_bs{bs}", n / dt, aggregation="mean", unit="images/s", meta={"batch_size": bs}))
        out.append(M.metric(f"bench_latency_ms_bs{bs}", dt / n * 1000, aggregation="mean", unit="ms", meta={"batch_size": bs}))
    return out
