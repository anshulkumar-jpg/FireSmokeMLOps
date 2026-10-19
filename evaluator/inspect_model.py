"""Subprocess entry point: load a checkpoint and print JSON metadata (names, params, task).

Runs with a scrubbed environment (no DB credentials). Usage: python inspect_model.py <weights.pt>
"""
import json
import sys


def main():
    weights = sys.argv[1]
    out = {"ok": False}
    try:
        from ultralytics import YOLO
        m = YOLO(weights)
        names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
        nparams = sum(p.numel() for p in m.model.parameters()) if hasattr(m, "model") and hasattr(m.model, "parameters") else None
        args = getattr(m.model, "args", None) or {}
        out = {
            "ok": True, "names": {str(k): v for k, v in names.items()}, "num_params": nparams,
            "task": getattr(m, "task", None), "imgsz": args.get("imgsz") if isinstance(args, dict) else None,
        }
    except Exception as e:  # noqa: BLE001
        out = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
    sys.stdout.write("\n@@RESULT@@" + json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
