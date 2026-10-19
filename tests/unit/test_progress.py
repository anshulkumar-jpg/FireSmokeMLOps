import os
from unittest import mock

from evaluator.adapters.ultralytics_yolo import Progress


def test_progress_update_never_raises_when_replace_is_denied(tmp_path):
    """Regression: on Windows os.replace raced with the worker's reader and failed a whole evaluation."""
    p = Progress(tmp_path / "progress.json", tmp_path / "cancel")
    with mock.patch("evaluator.adapters.ultralytics_yolo.os.replace", side_effect=PermissionError("denied")):
        p.update("running_inference", 1, 10)      # must not raise
    p.update("predicting", 2, 10)
    assert '"predicting"' in (tmp_path / "progress.json").read_text()


def test_progress_cancel_flag(tmp_path):
    import pytest
    from evaluator.adapters.ultralytics_yolo import Cancelled
    p = Progress(tmp_path / "progress.json", tmp_path / "cancel")
    p.check_cancel()
    (tmp_path / "cancel").write_text("1")
    with pytest.raises(Cancelled):
        p.check_cancel()
