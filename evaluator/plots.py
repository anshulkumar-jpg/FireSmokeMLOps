"""Matplotlib renderers for evaluation artifacts (headless Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MAX_LABELLED = 12


def _finish(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _curve_plot(x, ys, names, mean_label, xlabel, ylabel, title, path: Path, mark_x=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    ys = np.asarray(ys)
    order = range(len(names))
    for j in order:
        ax.plot(x, ys[j], lw=1, alpha=0.8, label=names[j] if len(names) <= MAX_LABELLED else None)
    ax.plot(x, ys.mean(0), color="#1d4ed8", lw=3, label=mean_label)
    if mark_x is not None:
        ax.axvline(mark_x, color="#dc2626", ls="--", lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left" if "Recall" == xlabel else "best", fontsize=8)
    return _finish(fig, path)


def render_curves(curves: dict, out: Path) -> list[Path]:
    if not curves:
        return []
    names = [c["name"] for c in curves["classes"]]
    x = np.asarray(curves["px"])
    files = []
    pr = curves["precision_recall"]
    ap50 = np.mean(pr["ap50"])
    files.append(_curve_plot(np.asarray(pr["recall"]), pr["precision"], names, f"all classes mAP50={ap50:.3f}", "Recall",
                             "Precision", "Precision-Recall curve", out / "pr_curve.png"))
    files.append(_curve_plot(x, curves["f1"], names, f"all classes (best conf={curves['best_conf']:.2f})", "Confidence",
                             "F1", "F1-Confidence curve", out / "f1_curve.png", mark_x=curves["best_conf"]))
    files.append(_curve_plot(x, curves["precision"], names, "all classes", "Confidence", "Precision",
                             "Precision-Confidence curve", out / "p_curve.png"))
    files.append(_curve_plot(x, curves["recall"], names, "all classes", "Confidence", "Recall",
                             "Recall-Confidence curve", out / "r_curve.png"))
    return files


def render_confusion(confusion: dict | None, out: Path) -> list[Path]:
    if not confusion:
        return []
    m = np.asarray(confusion["matrix"], dtype=float)
    labels = confusion["labels"]
    n = m.shape[0]
    active = [i for i in range(n) if m[i].sum() > 0 or m[:, i].sum() > 0 or i == n - 1]
    sub = m[np.ix_(active, active)]
    sl = [labels[i] for i in active]
    files = []
    for norm in (False, True):
        data = sub.copy()
        if norm:
            data = data / np.maximum(data.sum(1, keepdims=True), 1e-9)
        k = len(sl)
        fig, ax = plt.subplots(figsize=(max(5, 0.7 * k + 2), max(4.5, 0.7 * k + 1.5)))
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(k), sl, rotation=45, ha="right")
        ax.set_yticks(range(k), sl)
        ax.set(xlabel="Predicted", ylabel="Ground truth",
               title=("Normalized " if norm else "") + f"Confusion matrix (conf>={confusion['confidence_threshold']}, IoU>={confusion['iou_threshold']})")
        if k <= 20:
            for i in range(k):
                for j in range(k):
                    v = data[i, j]
                    if v > 0:
                        ax.text(j, i, f"{v:.2f}" if norm else f"{int(v)}", ha="center", va="center",
                                color="white" if v > data.max() / 2 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
        files.append(_finish(fig, out / ("confusion_matrix_normalized.png" if norm else "confusion_matrix.png")))
    return files


def render_per_class_ap(metrics: list[dict], out: Path) -> list[Path]:
    rows = {}
    for m in metrics:
        if m["aggregation"] == "class" and m["metric_key"] in ("ap50", "ap50_95") and m["value"] is not None:
            rows.setdefault(m["class_name"], {})[m["metric_key"]] = m["value"]
    if not rows:
        return []
    names = list(rows)[:40]
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(names) + 3), 4.5))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [rows[n].get("ap50", 0) for n in names], 0.4, label="AP50")
    ax.bar(x + 0.2, [rows[n].get("ap50_95", 0) for n in names], 0.4, label="AP50-95")
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set(ylim=(0, 1.05), ylabel="AP", title="Per-class AP")
    ax.legend()
    return [_finish(fig, out / "per_class_ap.png")]
