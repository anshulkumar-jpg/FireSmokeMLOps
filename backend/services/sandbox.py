"""Run untrusted-artifact code (model loading / evaluation) in a restricted child process.

The child gets a scrubbed environment: no AUTOMLOPS_* / Mongo / secret variables, a private temp dir, a hard
timeout and (when psutil is available) a killed process tree on timeout. This is process-level isolation; for
stronger guarantees (no network, read-only FS, cgroup limits) run the worker inside the provided Docker image.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ..config import REPO_ROOT

SAFE_ENV_KEYS = {"PATH", "SYSTEMROOT", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "HOME",
                 "USERPROFILE", "LOCALAPPDATA", "APPDATA", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "NVIDIA_VISIBLE_DEVICES",
                 "USERNAME", "USER", "LOGNAME", "COMPUTERNAME", "USERDOMAIN", "PROCESSOR_ARCHITECTURE",
                 "NUMBER_OF_PROCESSORS", "OS", "PROGRAMDATA", "PROGRAMFILES", "SYSTEMDRIVE", "LANG", "LC_ALL"}


def scrubbed_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k in SAFE_ENV_KEYS}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["YOLO_OFFLINE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["YOLO_AUTOINSTALL"] = "false"
    env["ULTRALYTICS_SETTINGS_SYNC"] = "false"
    if extra:
        env.update(extra)
    return env


def kill_tree(proc: subprocess.Popen):
    try:
        import psutil
        parent = psutil.Process(proc.pid)
        for c in parent.children(recursive=True):
            c.kill()
        parent.kill()
    except Exception:  # noqa: BLE001
        proc.kill()


def run_restricted(args: list[str], timeout: int, extra_env: dict | None = None, cwd: Path | None = None) -> tuple[int, str]:
    with tempfile.TemporaryDirectory(prefix="sbx_") as tmp:
        p = subprocess.Popen(
            [sys.executable, "-I", *args], cwd=str(cwd or tmp), env=scrubbed_env({"TEMP": tmp, "TMP": tmp, **(extra_env or {})}),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        )
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(p)
            out, _ = p.communicate()
            return -9, (out or "") + "\n[timeout]"
        return p.returncode, out or ""


def inspect_model(weights: Path, timeout: int = 180) -> dict:
    script = REPO_ROOT / "evaluator" / "inspect_model.py"
    code, out = run_restricted([str(script), str(weights)], timeout)
    marker = out.rfind("@@RESULT@@")
    if marker == -1:
        return {"ok": False, "error": f"inspector failed (exit {code}): {out[-300:]}"}
    return json.loads(out[marker + len("@@RESULT@@"):].strip().splitlines()[0])
