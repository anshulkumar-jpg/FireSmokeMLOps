"""Evaluation worker: claims jobs from the Mongo queue and runs each in an isolated child process.

    python -m worker.worker            # run until interrupted
    python -m worker.worker --once     # process queued jobs then exit (CI / tests)
"""
import argparse
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from pymongo import UpdateOne

from backend import storage
from backend.config import REPO_ROOT, get_settings
from backend.db import ensure_indexes, get_db, new_id, now
from backend.services import datasets as dsvc
from backend.services import jobqueue, runs
from backend.services.sandbox import kill_tree, scrubbed_env

log = logging.getLogger("worker")
NON_RETRYABLE = {"class_mismatch", "dataset_invalid", "model_load_failed", "checksum_mismatch", "timeout",
                 "device_unavailable", "unexpected", "inference_failed"}
PHASE_STATUS = {"validating": "validating", "running_inference": "running_inference", "predicting": "running_inference",
                "calculating_metrics": "calculating_metrics", "starting": "validating"}


class Worker:
    def __init__(self, worker_id: str | None = None, poll: float = 1.0):
        self.id = worker_id or f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
        self.poll = poll
        self.db = get_db()
        self.stop = threading.Event()

    # ---- main loop -----------------------------------------------------------------------------------------
    def run_forever(self, once: bool = False):
        ensure_indexes(self.db)
        log.info("worker %s started", self.id)
        last_sched = 0.0
        while not self.stop.is_set():
            self.recover_stale()
            if time.time() - last_sched > 15:
                last_sched = time.time()
                try:
                    from backend.services import automation
                    automation.tick(self.db)
                except ImportError:
                    pass
                except Exception:  # noqa: BLE001
                    log.exception("scheduler tick failed")
            job = jobqueue.claim(self.db, self.id)
            if job:
                try:
                    self.process(job)
                except Exception:  # noqa: BLE001
                    log.exception("job crashed")
                    self.fail_job(job, "unexpected", "worker crashed while processing job", retryable=True)
                continue
            if once and not self.db.jobs.find_one({"status": {"$in": ["queued", "running", "stale"]}}):
                return
            self.stop.wait(self.poll)

    def recover_stale(self):
        for job in jobqueue.requeue_stale(self.db, get_settings().stale_job_seconds):
            run = self.db.evaluation_runs.find_one({"_id": job["run_id"]})
            if not run or run["status"] in runs.TERMINAL:
                self.db.jobs.update_one({"_id": job["_id"]}, {"$set": {"status": "done"}})
                continue
            runs.event(self.db, run["_id"], "warning", "worker heartbeat lost; recovering job", {"worker": job.get("worker_id")}, run["project_id"])
            if job["attempts"] < job["max_attempts"]:
                self.db.jobs.update_one({"_id": job["_id"]}, {"$set": {"status": "queued", "available_at": now()}})
                self.db.evaluation_runs.update_one({"_id": run["_id"], "status": {"$nin": list(runs.TERMINAL)}},
                                                   {"$set": {"status": "queued", "progress": {"phase": "queued", "done": 0, "total": 0}}})
                runs.refresh_batch(self.db, run["batch_id"])
            else:
                self.db.jobs.update_one({"_id": job["_id"]}, {"$set": {"status": "failed"}})
                self.finalize_failed(run, "worker_lost", "worker stopped responding and retries are exhausted", job["attempts"])

    # ---- job processing --------------------------------------------------------------------------------------
    def process(self, job: dict):
        db = self.db
        run = db.evaluation_runs.find_one({"_id": job["run_id"]})
        if not run or run["status"] in runs.TERMINAL:
            jobqueue.finish(db, job["_id"], self.id)
            return
        attempt = job["attempts"]
        pid = run["project_id"]
        if run.get("cancel_requested"):
            self.finalize_cancelled(run, job)
            return
        db.evaluation_runs.update_one(
            {"_id": run["_id"]},
            {"$set": {"status": "validating", "current_attempt": attempt, "attempts": attempt,
                      "started_at": run.get("started_at") or now(), "progress": {"phase": "validating", "done": 0, "total": 0}}})
        db.run_attempts.update_one({"run_id": run["_id"], "attempt": attempt},
                                   {"$set": {"worker_id": self.id, "started_at": now(), "status": "running"},
                                    "$setOnInsert": {"_id": new_id()}}, upsert=True)
        runs.event(db, run["_id"], "info", f"attempt {attempt} started on {self.id}", {}, pid)
        runs.refresh_batch(db, run["batch_id"])

        mv = db.model_versions.find_one({"_id": run["model_version_id"]})
        dv = db.dataset_versions.find_one({"_id": run["dataset_version_id"]})
        try:
            if not mv or not dv:
                raise _Fail("dataset_invalid", "model or dataset version no longer exists")
            weights = storage.resolve_key(mv["storage_key"])
            if storage.sha256_file(weights) != mv["sha256"] or mv["sha256"] != run["model_sha256"]:
                raise _Fail("checksum_mismatch", "model checkpoint checksum does not match the registered version")
            if dv["sha256"] != run["dataset_sha256"]:
                raise _Fail("checksum_mismatch", "dataset checksum does not match the registered version")
            try:
                droot = dsvc.dataset_root(dv)
            except Exception as e:  # noqa: BLE001
                raise _Fail("dataset_invalid", f"dataset could not be prepared: {e}"[:300])
        except _Fail as f:
            self.fail_job(job, f.kind, str(f), retryable=False, run=run)
            return

        cfg = dict(run["config"])
        cfg.update(job.get("overrides") or {})
        work = get_settings().jobs_root / run["_id"] / f"attempt-{attempt}"
        out_dir = work / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        rep = dv["report"]
        spec = {"run_id": run["_id"], "weights": str(weights), "dataset_root": str(droot),
                "dataset": {"images_dir": rep["images_dir"], "labels_dir": rep["labels_dir"],
                            "classes": runs.effective_dataset_classes(dv), "split": rep.get("split")},
                "config": cfg, "out_dir": str(out_dir), "progress_file": str(work / "progress.json"),
                "cancel_file": str(work / "cancel")}
        spec_path = work / "spec.json"
        spec_path.write_text(json.dumps(spec))
        log_path = work / "job.log"
        outcome = self.execute(job, run, spec_path, log_path, work, cfg)
        self.finish_attempt(job, run, attempt, outcome, out_dir, log_path)

    def execute(self, job, run, spec_path: Path, log_path: Path, work: Path, cfg: dict) -> dict:
        """Run the evaluator child, supervising heartbeat, progress, cancellation and timeout."""
        db = self.db
        script = REPO_ROOT / "evaluator" / "run_job.py"
        with open(log_path, "wb") as logf:
            proc = subprocess.Popen([sys.executable, "-I", str(script), str(spec_path)], cwd=str(work),
                                    env=scrubbed_env({"TEMP": str(work), "TMP": str(work)}),
                                    stdout=logf, stderr=subprocess.STDOUT)
            start = time.time()
            cancel_sent_at = None
            last_phase = None
            while proc.poll() is None:
                time.sleep(0.5)
                if not jobqueue.heartbeat(db, job["_id"], self.id):
                    kill_tree(proc)  # we lost ownership of the job (recovered by someone else)
                    return {"lost": True}
                r = db.evaluation_runs.find_one({"_id": run["_id"]}, {"cancel_requested": 1})
                if r and r.get("cancel_requested") and cancel_sent_at is None:
                    (work / "cancel").write_text("1")  # cooperative
                    cancel_sent_at = time.time()
                if cancel_sent_at and time.time() - cancel_sent_at > 15:
                    kill_tree(proc)  # enforced
                    return {"cancelled": True}
                if time.time() - start > int(cfg.get("max_run_seconds", 3600)):
                    kill_tree(proc)
                    return {"timeout": True}
                try:
                    prog = json.loads((work / "progress.json").read_text())
                except (OSError, ValueError):
                    continue
                status = PHASE_STATUS.get(prog.get("phase"), "running_inference")
                db.evaluation_runs.update_one(
                    {"_id": run["_id"], "status": {"$nin": list(runs.TERMINAL)}},
                    {"$set": {"status": status, "progress": {"phase": prog.get("phase"), "done": prog.get("done", 0),
                                                              "total": prog.get("total", 0)}}})
                if prog.get("phase") != last_phase:
                    last_phase = prog.get("phase")
                    runs.event(db, run["_id"], "info", f"phase: {last_phase}", {}, run["project_id"])
                    runs.refresh_batch(db, run["batch_id"])
            code = proc.returncode
        return {"code": code}

    def finish_attempt(self, job, run, attempt, outcome, out_dir: Path, log_path: Path):
        db = self.db
        if outcome.get("lost"):
            return
        result = None
        rp = out_dir / "result.json"
        if rp.exists():
            try:
                result = json.loads(rp.read_text())
            except ValueError:
                result = None
        db.run_attempts.update_one({"run_id": run["_id"], "attempt": attempt},
                                   {"$set": {"finished_at": now(), "exit_code": outcome.get("code")}})
        if outcome.get("timeout"):
            self.fail_job(job, "timeout", "evaluation exceeded max_run_seconds", retryable=False, run=run, out_dir=out_dir, log_path=log_path)
        elif outcome.get("cancelled") or (result and result.get("error_kind") == "cancelled"):
            self.finalize_cancelled(run, job, out_dir, log_path)
        elif result and result.get("ok"):
            self.persist_success(job, run, attempt, result, out_dir, log_path)
        elif result:
            self.fail_job(job, result.get("error_kind", "unexpected"), result.get("error", "evaluation failed"),
                          retryable=bool(result.get("retryable")), run=run, out_dir=out_dir, log_path=log_path,
                          oom=result.get("error_kind") == "oom")
        else:  # child died without writing a result (OOM-killer, driver crash, ...): treat as transient
            tail = log_path.read_text(errors="replace")[-300:] if log_path.exists() else ""
            self.fail_job(job, "worker_crash", f"evaluator exited with code {outcome.get('code')}: {tail}", retryable=True,
                          run=run, out_dir=out_dir, log_path=log_path)

    # ---- outcomes ---------------------------------------------------------------------------------------------
    def upload_artifacts(self, run, out_dir: Path, log_path: Path, files: list[dict] | None):
        db = self.db
        pid, rid = run["project_id"], run["_id"]
        listing = list(files or [])
        if log_path.exists():
            storage.put_file(f"artifacts/{pid}/{rid}/job.log", log_path)
            listing.append({"kind": "log", "file": None, "content_type": "text/plain"})
        ops = []
        for f in listing:
            if f["kind"] == "log":
                key, path = f"artifacts/{pid}/{rid}/job.log", log_path
            else:
                path = out_dir / f["file"]
                if not path.exists():
                    continue
                key = f"artifacts/{pid}/{rid}/{f['file']}"
                storage.put_file(key, path)
            ops.append(UpdateOne({"run_id": rid, "kind": f["kind"]},
                                 {"$set": {"project_id": pid, "storage_key": key, "content_type": f["content_type"],
                                           "size_bytes": path.stat().st_size, "sha256": storage.sha256_file(path),
                                           "created_at": now()}, "$setOnInsert": {"_id": new_id()}}, upsert=True))
        if ops:
            db.run_artifacts.bulk_write(ops)

    def persist_success(self, job, run, attempt, result, out_dir, log_path):
        db = self.db
        rid, pid = run["_id"], run["project_id"]
        # Guard: only the current attempt on a non-terminal run may write final results.
        live = db.evaluation_runs.find_one({"_id": rid, "status": {"$nin": list(runs.TERMINAL)}, "current_attempt": attempt})
        if not live:
            jobqueue.finish(db, job["_id"], self.id)
            return
        self.upload_artifacts(run, out_dir, log_path, result.get("files"))
        ops, summary = [], {}
        for m in result["metrics"]:
            if m["value"] is None:
                continue  # unavailable metrics are never stored as zero
            ident = {"run_id": rid, "metric_key": m["metric_key"], "class_id": m["class_id"],
                     "iou_threshold": m["iou_threshold"], "confidence_threshold": m["confidence_threshold"],
                     "aggregation": m["aggregation"]}
            ops.append(UpdateOne(ident, {"$set": {**m, "project_id": pid, "experiment_id": run["experiment_id"],
                                                   "model_version_id": run["model_version_id"],
                                                   "dataset_version_id": run["dataset_version_id"],
                                                   "evaluator": result["provenance"]["evaluator"], "created_at": now()},
                                         "$setOnInsert": {"_id": new_id()}}, upsert=True))
            if m["metric_key"] in runs.SUMMARY_KEYS and m["aggregation"] != "class" and not (
                    m["aggregation"] == "micro" and m["metric_key"].endswith("_fixed")):
                summary[m["metric_key"]] = m["value"]
        if ops:
            db.run_metrics.bulk_write(ops, ordered=False)
        if result.get("confusion"):
            db.confusion_matrices.update_one({"run_id": rid}, {"$set": {**result["confusion"], "project_id": pid,
                                                                         "created_at": now()},
                                                               "$setOnInsert": {"_id": new_id()}}, upsert=True)
        res = db.evaluation_runs.update_one(
            {"_id": rid, "status": {"$nin": list(runs.TERMINAL)}, "current_attempt": attempt},
            {"$set": {"status": "completed", "finished_at": now(), "summary": summary, "provenance": result["provenance"],
                      "progress": {"phase": "completed", "done": result["n_images"], "total": result["n_images"]},
                      "terminal_reason": "completed", "error": None}})
        db.run_attempts.update_one({"run_id": rid, "attempt": attempt}, {"$set": {"status": "completed"}})
        jobqueue.finish(db, job["_id"], self.id)
        if res.modified_count:
            runs.event(db, rid, "info", "run completed", {"images": result["n_images"]}, pid)
            runs.refresh_batch(db, run["batch_id"])
            self.after_terminal(rid)

    def fail_job(self, job, kind, message, retryable, run=None, out_dir=None, log_path=None, oom=False):
        db = self.db
        run = run or db.evaluation_runs.find_one({"_id": job["run_id"]})
        if not run or run["status"] in runs.TERMINAL:
            jobqueue.finish(db, job["_id"], self.id)
            return
        attempts = job["attempts"]
        runs.event(db, run["_id"], "error", f"attempt {attempts} failed: [{kind}] {message}", {"kind": kind}, run["project_id"])
        db.run_attempts.update_one({"run_id": run["_id"], "attempt": attempts}, {"$set": {"status": "failed", "error": message[:500], "finished_at": now()}})
        if retryable and attempts < job["max_attempts"] and kind not in NON_RETRYABLE:
            overrides = dict(job.get("overrides") or {})
            if oom:
                overrides["batch_size"] = max(1, int(run["config"].get("batch_size", 16)) // (2 ** attempts))
            delay = jobqueue.retry_later(db, job["_id"], self.id, attempts, overrides)
            db.evaluation_runs.update_one({"_id": run["_id"]}, {"$set": {"status": "queued", "retry_count": attempts,
                                                                          "progress": {"phase": "queued", "done": 0, "total": 0}}})
            runs.event(db, run["_id"], "warning", f"transient failure; retrying in {delay}s", {"overrides": overrides}, run["project_id"])
            runs.refresh_batch(db, run["batch_id"])
            return
        if out_dir is not None or log_path is not None:
            try:  # preserve logs and partial artifacts of failed jobs
                self.upload_artifacts(run, out_dir or Path("."), log_path or Path("missing"), None)
            except Exception:  # noqa: BLE001
                log.exception("could not upload failure artifacts")
        jobqueue.finish(db, job["_id"], self.id, "failed")
        self.finalize_failed(run, kind, message, attempts)

    def finalize_failed(self, run, kind, message, attempts):
        db = self.db
        res = db.evaluation_runs.update_one(
            {"_id": run["_id"], "status": {"$nin": list(runs.TERMINAL)}},
            {"$set": {"status": "failed", "finished_at": now(), "terminal_reason": kind,
                      "error": {"kind": kind, "message": message[:800]}}})
        if res.modified_count:
            runs.event(db, run["_id"], "error", f"run failed: [{kind}] {message[:200]}", {}, run["project_id"])
            runs.refresh_batch(db, run["batch_id"])
            self.after_terminal(run["_id"])

    def finalize_cancelled(self, run, job, out_dir=None, log_path=None):
        db = self.db
        if log_path is not None and log_path.exists():
            try:
                self.upload_artifacts(run, out_dir, log_path, None)
            except Exception:  # noqa: BLE001
                pass
        res = db.evaluation_runs.update_one(
            {"_id": run["_id"], "status": {"$nin": list(runs.TERMINAL)}},
            {"$set": {"status": "cancelled", "finished_at": now(), "terminal_reason": run.get("cancel_reason") or "cancelled by user"}})
        jobqueue.finish(db, job["_id"], self.id, "cancelled")
        if res.modified_count:
            runs.event(db, run["_id"], "warning", "run cancelled", {}, run["project_id"])
            runs.refresh_batch(db, run["batch_id"])
            self.after_terminal(run["_id"])

    def after_terminal(self, run_id):
        try:
            from backend.services import automation
            automation.on_run_finished(self.db, run_id)
        except ImportError:
            pass
        except Exception:  # noqa: BLE001
            log.exception("post-run automation failed")


class _Fail(Exception):
    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind = kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--id")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    Worker(a.id).run_forever(once=a.once)


if __name__ == "__main__":
    main()
