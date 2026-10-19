"""Report generation from STORED results (never re-runs inference)."""
import csv
import io
import json
from datetime import timezone

from .. import storage
from ..db import now
from . import analytics

ISO = lambda d: d.astimezone(timezone.utc).isoformat() if d else None  # noqa: E731


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "isoformat"):
        return ISO(o)
    return o


def run_payload(db, run_id: str) -> dict:
    run = db.evaluation_runs.find_one({"_id": run_id})
    mv = db.model_versions.find_one({"_id": run["model_version_id"]}, {"storage_key": 0, "scan": 0}) or {}
    dv = db.dataset_versions.find_one({"_id": run["dataset_version_id"]}, {"zip_key": 0, "manifest_key": 0, "yaml_text": 0}) or {}
    metrics = list(db.run_metrics.find({"run_id": run_id}, {"_id": 0, "project_id": 0, "experiment_id": 0,
                                                              "model_version_id": 0, "dataset_version_id": 0, "run_id": 0}))
    cm = db.confusion_matrices.find_one({"run_id": run_id}, {"_id": 0, "project_id": 0, "run_id": 0})
    arts = list(db.run_artifacts.find({"run_id": run_id}, {"_id": 0, "project_id": 0, "run_id": 0}))
    return _jsonable({
        "run": {"id": run["_id"], "experiment_number": run.get("experiment_number"), "status": run["status"],
                "created_at": run["created_at"], "finished_at": run.get("finished_at"), "attempts": run.get("attempts"),
                "config": run["config"], "config_hash": run["config_hash"], "protocol_key": run["protocol_key"],
                "provenance": run.get("provenance"), "error": run.get("error"), "tags": run.get("tags", [])},
        "model": {"name": mv.get("name"), "version": mv.get("version"), "sha256": mv.get("sha256"), "architecture": mv.get("architecture"),
                  "classes": mv.get("classes"), "num_params": mv.get("num_params"), "status": mv.get("status")},
        "dataset": {"name": dv.get("name"), "version": dv.get("version"), "sha256": dv.get("sha256"), "images": dv.get("image_count"),
                    "instances": dv.get("annotation_count"), "classes": dv.get("class_overrides") or dv.get("classes"),
                    "quality": {k: (dv.get("report") or {}).get(k) for k in ("empty_label_images", "missing_label_files",
                                                                              "duplicate_images", "warnings")}},
        "summary": run.get("summary"), "metrics": metrics, "confusion_matrix": cm,
        "artifacts": [{"kind": a["kind"], "sha256": a["sha256"], "size_bytes": a["size_bytes"]} for a in arts],
    })


def build_payload(db, project: dict, kind: str, ids: list[str]) -> dict:
    meta = {"created_at": ISO(now()), "kind": kind, "project": project["name"], "source_ids": ids,
            "generator": "AutoMLOps report v1 (generated from stored results)"}
    if kind == "run":
        runs = [run_payload(db, i) for i in ids]
        meta["protocols"] = sorted({r["run"]["protocol_key"] for r in runs})
        return {"meta": meta, "runs": runs}
    if kind == "experiment":
        runs = []
        for e in ids:
            runs += [run_payload(db, r["_id"]) for r in db.evaluation_runs.find({"experiment_id": e, "status": "completed"}).sort("dataset_name", 1)]
        meta["protocols"] = sorted({r["run"]["protocol_key"] for r in runs})
        return {"meta": meta, "runs": runs}
    cmp_ = analytics.compare(db, project["_id"], ids, None, include_per_class=True)
    meta["protocols"] = sorted({e["protocol_key"] for e in cmp_["experiments"]})
    return {"meta": meta, "comparison": _jsonable(cmp_)}


def to_json(payload: dict) -> bytes:
    return json.dumps(payload, indent=2, default=str).encode()


def to_csv(payload: dict) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    if "runs" in payload:
        w.writerow(["run_id", "experiment", "model", "model_version", "dataset", "dataset_version", "metric_key", "class_id",
                    "class_name", "value", "iou_threshold", "confidence_threshold", "aggregation", "unit", "protocol_key"])
        for r in payload["runs"]:
            for m in r["metrics"]:
                w.writerow([r["run"]["id"], r["run"]["experiment_number"], r["model"]["name"], r["model"]["version"],
                            r["dataset"]["name"], r["dataset"]["version"], m["metric_key"], m.get("class_id"), m.get("class_name"),
                            m["value"], m.get("iou_threshold"), m.get("confidence_threshold"), m["aggregation"], m.get("unit"),
                            r["run"]["protocol_key"]])
    else:
        c = payload["comparison"]
        w.writerow(["experiment", "model", "model_version", "dataset", "dataset_version", "images", "instances", "metric_key", "value"])
        dsm = {d["id"]: d for d in c["datasets"]}
        for e in c["experiments"]:
            for did, cell in c["cells"][e["id"]].items():
                for k, v in cell["metrics"].items():
                    w.writerow([e["number"], e["model_name"], e["model_version"], dsm[did]["name"], dsm[did]["version"],
                                cell["images"], cell["instances"], k, v])
    return buf.getvalue().encode()


def _fmt(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def to_pdf(db, payload: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
                            title="AutoMLOps evaluation report")
    story = []
    meta = payload["meta"]

    def table(rows, widths=None, header=True):
        t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
        st = [("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
              ("VALIGN", (0, 0), (-1, -1), "TOP")]
        if header:
            st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eefc")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
        t.setStyle(TableStyle(st))
        return t

    story += [Paragraph("AutoMLOps evaluation report", ss["Title"]),
              Paragraph(f"Project: {meta['project']} &nbsp; Kind: {meta['kind']} &nbsp; Created: {meta['created_at']}", ss["Normal"]),
              Paragraph(f"Metric protocol(s): {', '.join(meta['protocols']) or 'n/a'}", ss["Normal"]), Spacer(1, 6)]
    if "runs" in payload:
        for r in payload["runs"]:
            run, mod, ds, s = r["run"], r["model"], r["dataset"], r["summary"] or {}
            story.append(Paragraph(f"Run {run['experiment_number']} — {mod['name']} {mod['version']} on {ds['name']} {ds['version']}", ss["Heading2"]))
            story.append(table([
                ["Run id", run["id"]], ["Status", run["status"]], ["Model sha256", mod["sha256"]], ["Dataset sha256", ds["sha256"]],
                ["Images / instances", f"{ds['images']} / {ds['instances']}"], ["Config hash", run["config_hash"]],
                ["Image size / operating conf", f"{run['config']['image_size']} / {run['config']['operating_confidence']}"],
                ["Evaluator", json.dumps((run.get("provenance") or {}).get("versions", {}))[:140]]], [45 * mm, 130 * mm], header=False))
            story.append(Spacer(1, 4))
            keys = [("mAP50", "map50"), ("mAP50-95", "map50_95"), ("Precision (best-F1)", "precision"), ("Recall (best-F1)", "recall"),
                    ("F1 (best-F1)", "f1"), ("Precision (fixed)", "precision_fixed"), ("Recall (fixed)", "recall_fixed"),
                    ("F1 (fixed)", "f1_fixed"), ("Latency ms", "latency_total_ms"), ("Throughput img/s", "throughput_ips"),
                    ("Peak GPU MB", "peak_gpu_mb"), ("Image accuracy", "image_accuracy")]
            story.append(table([["Metric", "Value"]] + [[a, _fmt(s.get(b))] for a, b in keys], [70 * mm, 40 * mm]))
            cls_rows = {}
            for m in r["metrics"]:
                if m["aggregation"] == "class" and m["metric_key"] in ("ap50", "ap50_95", "recall_fixed", "precision_fixed", "instances"):
                    cls_rows.setdefault(m["class_name"], {})[m["metric_key"]] = m["value"]
            if cls_rows:
                story += [Spacer(1, 4), table([["Class", "Instances", "AP50", "AP50-95", "P (fixed)", "R (fixed)"]] + [
                    [c, _fmt(v.get("instances"), 0), _fmt(v.get("ap50")), _fmt(v.get("ap50_95")), _fmt(v.get("precision_fixed")),
                     _fmt(v.get("recall_fixed"))] for c, v in list(cls_rows.items())[:25]])]
            for kind_ in ("pr_curve", "f1_curve", "confusion_matrix"):
                a = db.run_artifacts.find_one({"run_id": run["id"], "kind": kind_})
                if a:
                    story += [Spacer(1, 4), Image(io.BytesIO(storage.read_bytes(a["storage_key"])), width=85 * mm, height=60 * mm, kind="proportional")]
            q = ds["quality"]
            story.append(Paragraph(f"Dataset quality: empty-label images {q.get('empty_label_images')}, missing labels "
                                   f"{q.get('missing_label_files')}, duplicates {q.get('duplicate_images')}.", ss["Normal"]))
            story.append(PageBreak())
    else:
        c = payload["comparison"]
        for w in c["warnings"]:
            story.append(Paragraph(f"<b>{w['level'].upper()}</b>: {w['message']}", ss["Normal"]))
        dsm = {d["id"]: d for d in c["datasets"]}
        for k, name in (("map50_95", "mAP50-95"), ("map50", "mAP50"), ("recall", "Recall"), ("precision", "Precision")):
            rows = [["Dataset (images)"] + [e["label"] for e in c["experiments"]]]
            for d in c["datasets"]:
                rows.append([f"{d['name']} {d['version']} ({d['images']})"] +
                            [_fmt(c["cells"][e["id"]].get(d["id"], {}).get("metrics", {}).get(k)) for e in c["experiments"]])
            rows.append([f"Aggregate ({c['aggregate_note'][:40]})"] + [_fmt(c["aggregates"][e["id"]].get(k)) for e in c["experiments"]])
            story += [Paragraph(name, ss["Heading2"]), table(rows)]
    doc.build(story)
    return buf.getvalue()
