"""Metric extraction and derived-metric math (pure numpy; no web/DB dependencies).

Conventions (stored with every run as provenance):
* mAP50 / mAP50-95 / mAP75: Ultralytics 101-point interpolated AP, macro-averaged over classes present in GT.
* "bestf1" operating point: confidence maximising the (smoothed) mean-F1 curve; precision/recall/F1 read there.
* "fixed" operating point: user-configured confidence (`operating_confidence`); P/R/F1 read from the same curves.
  The two are stored under different metric keys and must never be mixed in one comparison.
* Confidence boundary: a detection counts at a fixed operating point only if its confidence is STRICTLY greater
  than the threshold (Ultralytics convention), consistently for the confusion matrix and image-level metrics.
* Confusion matrix: rows = ground truth, columns = prediction, last index = background. Ultralytics' native
  [pred][true] orientation is transposed. Matching IoU / confidence thresholds are recorded with the matrix.
"""
from __future__ import annotations

import numpy as np

EVALUATOR_NAME = "ultralytics-val"


def _f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def metric(key, value, *, class_id=None, class_name=None, iou=None, conf=None, aggregation="macro", unit=None, meta=None):
    return {"metric_key": key, "value": _f(value), "class_id": class_id, "class_name": class_name,
            "iou_threshold": iou, "confidence_threshold": _f(conf), "aggregation": aggregation, "unit": unit,
            "metric_metadata": meta or {}}


def smooth(y, f=0.05):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def f1_from(p, r):
    return 2 * p * r / (p + r + 1e-16)


def downsample(arr: np.ndarray, n: int = 201) -> np.ndarray:
    idx = np.linspace(0, arr.shape[-1] - 1, n).round().astype(int)
    return arr[..., idx]


def extract(box, cm, names: dict, operating_conf: float, nt_per_class=None, n_images: int = 0) -> dict:
    """Pull metrics/curves/confusion data out of an Ultralytics DetMetrics.box + ConfusionMatrix."""
    out_metrics = []
    idxs = [int(i) for i in getattr(box, "ap_class_index", [])]
    nm = lambda c: names.get(c, str(c))  # noqa: E731
    if not idxs:  # no ground-truth objects: AP is undefined, so it is reported as unavailable (never as zero)
        confusion = None
        if cm is not None:
            m = np.asarray(cm.matrix, dtype=float).T
            nc = m.shape[0] - 1
            confusion = _confusion_doc(m, nm, cm)
            out_metrics += confusion_metrics(m, nc, nm, confusion["confidence_threshold"], confusion["iou_threshold"])
        return {"metrics": out_metrics, "curves": {}, "confusion": confusion, "best_conf": None, "present_classes": []}

    px = np.asarray(box.px)
    p_curve, r_curve, f1_curve = np.asarray(box.p_curve), np.asarray(box.r_curve), np.asarray(box.f1_curve)
    prec_values = np.asarray(box.prec_values)
    best_i = int(smooth(f1_curve.mean(0), 0.1).argmax())
    best_conf = float(px[best_i])
    fix_i = int(np.abs(px - operating_conf).argmin())

    out_metrics += [
        metric("map50", box.map50, iou=0.5),
        metric("map50_95", box.map),
        metric("map75", box.map75, iou=0.75),
    ]
    tags = [("bestf1", best_i, best_conf)]
    if cm is None:  # fallback: read the fixed operating point off the (interpolated) curves
        tags.append(("fixed", fix_i, float(px[fix_i])))
    for tag, i, conf in tags:
        P, R = p_curve[:, i], r_curve[:, i]
        F = f1_curve[:, i]
        out_metrics += [metric(f"precision_{tag}", P.mean(), conf=conf), metric(f"recall_{tag}", R.mean(), conf=conf),
                        metric(f"f1_{tag}", F.mean(), conf=conf)]
        for j, c in enumerate(idxs):
            out_metrics += [metric(f"precision_{tag}", P[j], class_id=c, class_name=nm(c), conf=conf, aggregation="class"),
                            metric(f"recall_{tag}", R[j], class_id=c, class_name=nm(c), conf=conf, aggregation="class"),
                            metric(f"f1_{tag}", F[j], class_id=c, class_name=nm(c), conf=conf, aggregation="class")]
    if cm is not None:
        out_metrics += fixed_operating_point(np.asarray(cm.matrix, dtype=float).T, nm, getattr(cm, "conf", operating_conf),
                                             getattr(cm, "iou_thres", 0.45))
    # headline aliases at the best-F1 operating point (what Ultralytics reports as P/R)
    out_metrics += [metric("precision", box.mp, conf=best_conf, meta={"operating_point": "bestf1"}),
                    metric("recall", box.mr, conf=best_conf, meta={"operating_point": "bestf1"}),
                    metric("f1", float(np.mean(f1_curve[:, best_i])), conf=best_conf, meta={"operating_point": "bestf1"})]
    all_ap = np.asarray(box.all_ap)  # (n_present, 10)
    for j, c in enumerate(idxs):
        out_metrics += [metric("ap50", all_ap[j, 0], class_id=c, class_name=nm(c), iou=0.5, aggregation="class"),
                        metric("ap50_95", all_ap[j].mean(), class_id=c, class_name=nm(c), aggregation="class")]
        if nt_per_class is not None and c < len(nt_per_class):
            out_metrics.append(metric("instances", int(nt_per_class[c]), class_id=c, class_name=nm(c), aggregation="class", unit="count"))

    curves = {
        "classes": [{"id": c, "name": nm(c)} for c in idxs],
        "px": downsample(px).round(5).tolist(),
        "precision_recall": {"recall": downsample(px).round(5).tolist(), "precision": downsample(prec_values).round(5).tolist(),
                             "ap50": [float(a) for a in all_ap[:, 0]]},
        "f1": downsample(f1_curve).round(5).tolist(),
        "precision": downsample(p_curve).round(5).tolist(),
        "recall": downsample(r_curve).round(5).tolist(),
        "best_conf": best_conf, "operating_conf": float(px[fix_i]),
    }

    confusion = None
    if cm is not None:
        m = np.asarray(cm.matrix, dtype=float).T  # -> [true][pred]
        confusion = _confusion_doc(m, nm, cm)
        out_metrics += confusion_metrics(m, m.shape[0] - 1, nm, confusion["confidence_threshold"], confusion["iou_threshold"])
    return {"metrics": out_metrics, "curves": curves, "confusion": confusion, "best_conf": best_conf,
            "present_classes": idxs}


def fixed_operating_point(m: np.ndarray, nm, conf: float, iou: float) -> list[dict]:
    """Exact P/R/F1 at a fixed confidence from the [true][pred] matrix (no curve interpolation).

    Per class: P=TP/(TP+FP), R=TP/(TP+FN). Undefined values are omitted per class; macro averages use 0 for
    undefined precision of classes that have ground truth (same convention as Ultralytics). Micro sums counts.
    """
    nc = m.shape[0] - 1
    out, Ps, Rs, Fs = [], [], [], []
    meta = {"matching_iou": iou, "source": "confusion matrix at fixed confidence"}
    for c in range(nc):
        gt = m[c, :].sum()
        if gt == 0:
            continue
        tp = m[c, c]
        pred = m[:, c].sum()
        p = tp / pred if pred > 0 else None
        r = tp / gt
        f = f1_from(p, r) if p is not None else 0.0
        Ps.append(p if p is not None else 0.0)
        Rs.append(r)
        Fs.append(f)
        if p is not None:
            out.append(metric("precision_fixed", p, class_id=c, class_name=nm(c), conf=conf, aggregation="class", meta=meta))
        out += [metric("recall_fixed", r, class_id=c, class_name=nm(c), conf=conf, aggregation="class", meta=meta),
                metric("f1_fixed", f, class_id=c, class_name=nm(c), conf=conf, aggregation="class", meta=meta)]
    if Rs:
        out += [metric("precision_fixed", np.mean(Ps), conf=conf, meta=meta), metric("recall_fixed", np.mean(Rs), conf=conf, meta=meta),
                metric("f1_fixed", np.mean(Fs), conf=conf, meta=meta)]
        tp_all = float(np.trace(m[:nc, :nc]))
        pred_all = float(m[:, :nc].sum())
        gt_all = float(m[:nc, :].sum())
        if pred_all:
            out.append(metric("precision_fixed", tp_all / pred_all, conf=conf, aggregation="micro", meta=meta))
        out.append(metric("recall_fixed", tp_all / gt_all, conf=conf, aggregation="micro", meta=meta))
    return out


def _confusion_doc(m: np.ndarray, nm, cm) -> dict:
    nc = m.shape[0] - 1
    return {
        "labels": [nm(c) for c in range(nc)] + ["background"], "label_ids": list(range(nc)) + [-1],
        "matrix": m.round(4).tolist(), "orientation": "rows=ground_truth, cols=prediction, last=background",
        "iou_threshold": getattr(cm, "iou_thres", 0.45), "confidence_threshold": getattr(cm, "conf", 0.25),
        "matching_policy": "ultralytics ConfusionMatrix (greedy IoU matching)",
    }


def confusion_metrics(m: np.ndarray, nc: int, nm, conf, iou) -> list[dict]:
    """TP/FP/FN totals and fire/smoke-style breakdowns from a [true][pred] matrix (last = background)."""
    out = []
    tp = float(np.trace(m[:nc, :nc]))
    fn_bg = float(m[:nc, nc].sum())          # GT objects predicted as background (missed)
    fp_bg = float(m[nc, :nc].sum())          # background predicted as an object (spurious)
    confused = float(m[:nc, :nc].sum() - tp)  # class-to-class confusion
    meta = {"confidence_threshold": conf, "iou_threshold": iou}
    out += [metric("cm_true_positives", tp, aggregation="sum", unit="count", conf=conf, meta=meta),
            metric("cm_false_negatives", fn_bg + confused, aggregation="sum", unit="count", conf=conf, meta=meta),
            metric("cm_false_positives", fp_bg + confused, aggregation="sum", unit="count", conf=conf, meta=meta),
            metric("cm_missed_objects", fn_bg, aggregation="sum", unit="count", conf=conf, meta=meta),
            metric("cm_background_false_positives", fp_bg, aggregation="sum", unit="count", conf=conf, meta=meta),
            metric("cm_class_confusions", confused, aggregation="sum", unit="count", conf=conf, meta=meta)]
    for c in range(nc):
        if m[c].sum() == 0 and m[:, c].sum() == 0:
            continue
        out += [metric("cm_correct", m[c, c], class_id=c, class_name=nm(c), aggregation="class", unit="count", conf=conf),
                metric("cm_missed", m[c, nc], class_id=c, class_name=nm(c), aggregation="class", unit="count", conf=conf),
                metric("cm_background_fp", m[nc, c], class_id=c, class_name=nm(c), aggregation="class", unit="count", conf=conf),
                metric("cm_confused_as_other", m[c, :nc].sum() - m[c, c], class_id=c, class_name=nm(c), aggregation="class", unit="count", conf=conf)]
    return out


def image_level_metrics(per_image: list[dict], conf: float) -> list[dict]:
    """Accuracy-like metrics defined explicitly at image level (any object vs none) at a fixed confidence.

    per_image: [{"gt": int (num GT objects), "max_conf": float (highest prediction confidence or 0)}]
    """
    tp = sum(1 for d in per_image if d["gt"] > 0 and d["max_conf"] > conf)
    fn = sum(1 for d in per_image if d["gt"] > 0 and d["max_conf"] <= conf)
    fp = sum(1 for d in per_image if d["gt"] == 0 and d["max_conf"] > conf)
    tn = sum(1 for d in per_image if d["gt"] == 0 and d["max_conf"] <= conf)
    n = tp + fn + fp + tn
    meta = {"definition": "image is positive if it contains >=1 object / >=1 prediction with confidence > threshold"}
    out = [metric(f"image_{k}", v, aggregation="sum", unit="count", conf=conf, meta=meta)
           for k, v in (("tp", tp), ("fn", fn), ("fp", fp), ("tn", tn))]
    if n:
        out.append(metric("image_accuracy", (tp + tn) / n, aggregation="micro", conf=conf, meta=meta))
    if tp + fp:
        out.append(metric("image_precision", tp / (tp + fp), aggregation="micro", conf=conf, meta=meta))
    if tp + fn:
        out.append(metric("image_recall", tp / (tp + fn), aggregation="micro", conf=conf, meta=meta))
    if tp + fp and tp + fn and tp:
        p, r = tp / (tp + fp), tp / (tp + fn)
        out.append(metric("image_f1", f1_from(p, r), aggregation="micro", conf=conf, meta=meta))
    neg = fp + tn
    if neg:
        out.append(metric("image_false_positive_rate", fp / neg, aggregation="micro", conf=conf, meta=meta))
    return out


def runtime_metrics(speed: dict, n_images: int, peak_gpu_mb, peak_ram_mb, params, device: str, batch: int) -> list[dict]:
    pre, inf, post = speed.get("preprocess", 0.0), speed.get("inference", 0.0), speed.get("postprocess", 0.0)
    total = pre + inf + post
    out = [metric("latency_preprocess_ms", pre, aggregation="mean", unit="ms"),
           metric("latency_inference_ms", inf, aggregation="mean", unit="ms"),
           metric("latency_postprocess_ms", post, aggregation="mean", unit="ms"),
           metric("latency_total_ms", total, aggregation="mean", unit="ms",
                  meta={"device": device, "batch_size": batch})]
    if total > 0:
        out.append(metric("throughput_ips", 1000.0 / total, aggregation="mean", unit="images/s",
                          meta={"device": device, "batch_size": batch}))
    if peak_gpu_mb is not None:
        out.append(metric("peak_gpu_mb", peak_gpu_mb, aggregation="max", unit="MB"))
    if peak_ram_mb is not None:
        out.append(metric("peak_ram_mb", peak_ram_mb, aggregation="max", unit="MB"))
    if params:
        out.append(metric("num_params", params, aggregation="none", unit="count"))
    out.append(metric("images_evaluated", n_images, aggregation="sum", unit="count"))
    return out
