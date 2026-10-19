"""Child-process entry point.  Usage: python -I run_job.py <spec.json>

Reads a job spec, evaluates, and always writes <out_dir>/result.json. The process has no database
credentials or storage access: it only sees the weights/dataset paths and output dir it was given.
"""
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "result.json"
    try:
        from evaluator.adapters.ultralytics_yolo import Cancelled, EvalError, evaluate
        try:
            res = evaluate(spec)
        except Cancelled:
            res = {"ok": False, "error_kind": "cancelled", "error": "cancelled by user", "retryable": False}
        except EvalError as e:
            res = {"ok": False, "error_kind": e.kind, "error": str(e), "retryable": e.retryable}
    except Exception as e:  # noqa: BLE001
        res = {"ok": False, "error_kind": "unexpected", "error": f"{type(e).__name__}: {e}"[:500],
               "trace": traceback.format_exc()[-2000:], "retryable": False}
    result_path.write_text(json.dumps(res))
    sys.exit(0 if res.get("ok") else 3)


if __name__ == "__main__":
    main()
