"""Metric correctness against synthetic ground truth, using Ultralytics' DetMetrics/ConfusionMatrix as the pinned reference."""
from pathlib import Path

import numpy as np
import pytest
import torch
from ultralytics.utils.metrics import ConfusionMatrix, DetMetrics

from evaluator import metrics as M

NAMES = {0: "fire", 1: "smoke"}


def det(tp_rows, conf, pred_cls, target_cls):
    m = DetMetrics(names=NAMES)
    n = len(tp_rows)
    m.update_stats({"tp": np.array(tp_rows, dtype=bool).reshape(n, 10), "conf": np.array(conf, dtype=float),
                    "pred_cls": np.array(pred_cls), "target_cls": np.array(target_cls),
                    "target_img": np.arange(len(target_cls)), "im_name": "x"})
    m.process(save_dir=Path("."), plot=False)
    return m


def by_key(ms, key, cls=None, agg=None):
    for m in ms:
        if m["metric_key"] == key and m["class_id"] == cls and (agg is None or m["aggregation"] == agg):
            return m["value"]
    raise KeyError(key)


def test_perfect_detections():
    d = det([[1] * 10] * 5, [0.9] * 5, [0, 0, 0, 1, 1], [0, 0, 0, 1, 1])
    ex = M.extract(d.box, None, NAMES, 0.25)
    assert by_key(ex["metrics"], "map50", agg="macro") == pytest.approx(0.995, abs=1e-3)
    assert by_key(ex["metrics"], "recall_fixed", agg="macro") == pytest.approx(1.0)
    assert by_key(ex["metrics"], "precision_fixed", agg="macro") == pytest.approx(1.0)
    assert by_key(ex["metrics"], "ap50", cls=1, agg="class") == pytest.approx(0.995, abs=1e-3)


def test_all_predictions_wrong_gives_zero_ap():
    d = det([[0] * 10] * 4, [0.9] * 4, [0, 0, 1, 1], [0, 0, 1, 1])
    ex = M.extract(d.box, None, NAMES, 0.25)
    assert by_key(ex["metrics"], "map50", agg="macro") == 0.0
    assert by_key(ex["metrics"], "precision_fixed", agg="macro") == 0.0


def test_duplicate_detection_counts_as_false_positive():
    # 1 GT fire, two predictions on it: first TP, duplicate FP
    d = det([[1] * 10, [0] * 10], [0.9, 0.8], [0, 0], [0])
    ex = M.extract(d.box, None, NAMES, 0.25)
    assert by_key(ex["metrics"], "precision_fixed", agg="macro") == pytest.approx(0.5)
    assert by_key(ex["metrics"], "recall_fixed", agg="macro") == pytest.approx(1.0)


def test_partial_recall_and_missing_class_instances():
    # fire: 2 GT, 1 found. smoke absent from GT -> not reported (unavailable, not zero)
    d = det([[1] * 10], [0.7], [0], [0, 0])
    ex = M.extract(d.box, None, NAMES, 0.25)
    assert by_key(ex["metrics"], "recall_fixed", agg="macro") == pytest.approx(0.5, abs=0.01)
    with pytest.raises(KeyError):
        by_key(ex["metrics"], "ap50", cls=1, agg="class")
    assert ex["present_classes"] == [0]


def test_confidence_boundary_exact_fixed_operating_point():
    A, B = [0, 0, .2, .2], [.5, .5, .7, .7]
    # two GT fire objects; detections at conf 0.30 (hits A) and 0.20 (hits B)
    dets, gts = [[(0, .30, A), (0, .20, B)]], [[(0, A), (0, B)]]
    d = det([[1] * 10, [1] * 10], [0.30, 0.20], [0, 0], [0, 0])
    for thr, expect_r in ((0.25, 0.5), (0.20, 0.5), (0.30, 0.0), (0.10, 1.0)):   # detections with conf > thr count
        cm = _cm(dets, gts, conf=thr)
        ex = M.extract(d.box, cm, NAMES, thr)
        got = by_key(ex["metrics"], "recall_fixed", agg="macro")
        assert got == pytest.approx(expect_r), (thr, got)
    cm = _cm(dets, gts, conf=0.25)
    ex = M.extract(d.box, cm, NAMES, 0.25)
    assert by_key(ex["metrics"], "precision_fixed", agg="macro") == pytest.approx(1.0)
    assert by_key(ex["metrics"], "recall_fixed", agg="micro") == pytest.approx(0.5)
    assert by_key(ex["metrics"], "f1_fixed", cls=0, agg="class") == pytest.approx(2 * 1 * .5 / 1.5)
    # fixed and best-F1 operating points are stored under different keys
    keys = {m["metric_key"] for m in ex["metrics"]}
    assert "precision_bestf1" in keys and "precision_fixed" in keys


def test_no_ground_truth_means_ap_unavailable_not_zero():
    d = DetMetrics(names=NAMES)
    d.update_stats({"tp": np.zeros((2, 10), bool), "conf": np.array([0.9, 0.8]), "pred_cls": np.array([0, 1]),
                    "target_cls": np.array([]), "target_img": np.array([]), "im_name": "x"})
    d.process(save_dir=Path("."), plot=False)
    ex = M.extract(d.box, None, NAMES, 0.25)
    assert not any(m["metric_key"] in ("map50", "map50_95") for m in ex["metrics"])


def _cm(dets, gts, conf=0.25):
    cm = ConfusionMatrix(names=NAMES)
    cm.conf, cm.iou_thres = conf, 0.45
    for d, g in zip(dets, gts):
        cm.process_batch({"cls": torch.tensor([x[0] for x in d], dtype=torch.float32),
                          "conf": torch.tensor([x[1] for x in d], dtype=torch.float32),
                          "bboxes": torch.tensor([x[2] for x in d], dtype=torch.float32).reshape(-1, 4)},
                         {"cls": torch.tensor([x[0] for x in g], dtype=torch.float32),
                          "bboxes": torch.tensor([x[1] for x in g], dtype=torch.float32).reshape(-1, 4)}, conf=conf, iou_thres=0.45)
    return cm


def test_confusion_matrix_fire_smoke_breakdown():
    A, B, C = [0, 0, .2, .2], [.5, .5, .7, .7], [.8, .8, .95, .95]
    dets = [
        [(0, .9, A)],                  # fire correctly detected
        [(1, .9, A)],                  # GT is fire but predicted smoke -> confusion
        [],                            # GT smoke missed
        [(0, .9, C)],                  # background predicted as fire
        [(1, .1, B)],                  # below confidence threshold -> ignored, GT fire missed
    ]
    gts = [[(0, A)], [(0, A)], [(1, B)], [], [(0, B)]]
    cm = _cm(dets, gts)
    m = np.asarray(cm.matrix).T  # [true][pred]
    assert m[0, 0] == 1 and m[0, 1] == 1 and m[1, 2] == 1 and m[2, 0] == 1 and m[0, 2] == 1
    ms = M.confusion_metrics(m, 2, lambda c: NAMES[c], 0.25, 0.45)
    g = lambda k: by_key(ms, k, agg="sum")  # noqa: E731
    assert g("cm_true_positives") == 1
    assert g("cm_class_confusions") == 1
    assert g("cm_missed_objects") == 2
    assert g("cm_background_false_positives") == 1
    assert g("cm_false_negatives") == 3 and g("cm_false_positives") == 2
    assert by_key(ms, "cm_confused_as_other", cls=0, agg="class") == 1


def test_image_level_metrics():
    imgs = [{"gt": 2, "max_conf": 0.9}, {"gt": 1, "max_conf": 0.1}, {"gt": 0, "max_conf": 0.8}, {"gt": 0, "max_conf": 0.0},
            {"gt": 0, "max_conf": 0.25}]
    ms = M.image_level_metrics(imgs, 0.25)
    g = lambda k: by_key(ms, k, agg=None)  # noqa: E731
    assert (g("image_tp"), g("image_fn"), g("image_fp"), g("image_tn")) == (1, 1, 1, 2)  # conf == threshold is NOT above it
    assert g("image_accuracy") == pytest.approx(3 / 5)
    assert g("image_precision") == pytest.approx(1 / 2) and g("image_recall") == pytest.approx(0.5)
    assert g("image_false_positive_rate") == pytest.approx(1 / 3)


def test_image_level_all_negative_has_no_undefined_precision():
    ms = M.image_level_metrics([{"gt": 0, "max_conf": 0.0}] * 3, 0.25)
    keys = {m["metric_key"] for m in ms}
    assert "image_precision" not in keys and "image_recall" not in keys and by_key(ms, "image_accuracy") == 1.0


def test_f1_formula():
    assert M.f1_from(0.5, 0.5) == pytest.approx(0.5)
    assert M.f1_from(0.0, 0.0) == pytest.approx(0.0)
