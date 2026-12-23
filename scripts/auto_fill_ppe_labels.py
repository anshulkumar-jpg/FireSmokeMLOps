"""Fill the classes a source dataset never labelled in the merged PPE dataset.

    py scripts/auto_fill_ppe_labels.py <merged folder> <output folder> <work folder>

Two teacher models are trained from the merged dataset (one on dataset3 images, one on
dataset1 images); a COCO model supplies Person for dataset1, where it is mostly unlabelled.
Only the train split is filled: val and test keep human labels only.
Add --smoke for a quick end-to-end check on a tiny fraction of the data.
"""
import argparse
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import yaml

# These are throwaway helper models: keep ultralytics from logging them to wandb / mlflow.
sys.modules["wandb"] = sys.modules["mlflow"] = None

from ultralytics import YOLO  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "weights" / "yolo26n.pt"
COCO = REPO / "yolo11s-seg.pt"  # only its Person boxes are used

# teacher -> (source prefix, epochs, classes it learns)
TEACHERS = {
    "from_dataset3": ("dataset3", 30, ["Person", "Boots", "NO-Boots", "Harness", "NO-Harness"]),
    "from_dataset1": ("dataset1", 10, ["Mask", "NO-Mask", "Safety Vest", "NO-Safety Vest",
                                       "Ladder", "Safety Cone", "Fall-Detected"]),
}
# target source -> {teacher: classes to add to its images}
FILL = {
    "dataset1": {"coco": ["Person"],
                 "from_dataset3": ["Boots", "NO-Boots", "Harness", "NO-Harness"]},
    "dataset3": {"from_dataset1": TEACHERS["from_dataset1"][2]},
    "dataset4": {"from_dataset3": ["Harness", "NO-Harness"],
                 "from_dataset1": ["Mask", "NO-Mask", "Ladder", "Safety Cone", "Fall-Detected"]},
}
CONF = 0.5


def link(src: Path, dst: Path):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_boxes(label: Path):
    return [(int(p[0]), [float(v) for v in p[1:]])
            for p in (l.split() for l in label.read_text().splitlines()) if p]


def iou(a, b):
    """IoU of two normalised xc, yc, w, h boxes."""
    w = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    h = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    inter = max(w, 0) * max(h, 0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def build_teacher_data(merged: Path, work: Path, name: str, names: list[str], smoke: bool):
    prefix, _, classes = TEACHERS[name]
    root = work / "data" / name
    if root.exists():
        shutil.rmtree(root)  # holds only links and filtered labels made by this function
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        images = sorted((merged / "images" / split).glob(f"{prefix}_*"))
        if smoke:
            images = random.Random(0).sample(images, 64)
        for image in images:
            link(image, root / "images" / split / image.name)
            boxes = read_boxes(merged / "labels" / split / f"{image.stem}.txt")
            (root / "labels" / split / f"{image.stem}.txt").write_text("".join(
                f"{classes.index(names[c])} {' '.join(map(str, xywh))}\n"
                for c, xywh in boxes if names[c] in classes))
    config = root / "data.yaml"
    config.write_text(yaml.safe_dump({"path": root.resolve().as_posix(), "train": "images/train",
                                      "val": "images/val", "names": dict(enumerate(classes))}))
    return config


def train_teacher(merged, work, name, names, smoke):
    best = work / "runs" / name / "weights" / "best.pt"
    done = work / "runs" / name / "done"
    if done.exists():
        return best
    config = build_teacher_data(merged, work, name, names, smoke)
    last = best.with_name("last.pt")
    if last.exists():
        YOLO(last).train(resume=True)
    else:
        YOLO(BASE).train(data=str(config), epochs=1 if smoke else TEACHERS[name][1], imgsz=640,
                         batch=16, workers=4, patience=8, project=str(work / "runs"), name=name,
                         exist_ok=True, plots=False)
    done.touch()
    return best


def predict(model, images, wanted):
    """Yield (image path, [(class name, xywhn), ...]) for the wanted classes."""
    ids = [i for i, n in model.names.items() if n.lower() in {w.lower() for w in wanted}]
    canon = {w.lower(): w for w in wanted}
    for start in range(0, len(images), 32):
        chunk = [str(p) for p in images[start:start + 32]]
        for path, result in zip(images[start:start + 32],
                                model.predict(chunk, conf=CONF, classes=ids, verbose=False, batch=32)):
            yield path, [(canon[model.names[int(c)].lower()], xywh)
                         for c, xywh in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist())]


def preview(out: Path, added: dict, names: list[str], work: Path):
    """Draw a few filled images: green = human label, red = auto-filled."""
    folder = work / "preview"
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    for prefix in FILL:
        pool = sorted(p for p, a in added.items() if a[1] and p.name.startswith(prefix))
        for image in rng.sample(pool, min(8, len(pool))):
            picture = cv2.imread(str(image))
            height, width = picture.shape[:2]
            old, new = added[image]
            for boxes, colour in ((old, (0, 200, 0)), (new, (0, 0, 255))):
                for c, (x, y, w, h) in boxes:
                    p1 = int((x - w / 2) * width), int((y - h / 2) * height)
                    p2 = int((x + w / 2) * width), int((y + h / 2) * height)
                    cv2.rectangle(picture, p1, p2, colour, 2)
                    cv2.putText(picture, names[c], (p1[0], max(p1[1] - 3, 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
            cv2.imwrite(str(folder / f"{image.stem}.jpg"), picture)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("merged", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    merged, out, work = args.merged.resolve(), args.out.resolve(), args.work.resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists; choose a new folder")
    config = yaml.safe_load((merged / "data.yaml").read_text(encoding="utf-8"))
    names = [config["names"][i] for i in sorted(config["names"])]

    weights = {name: train_teacher(merged, work, name, names, args.smoke) for name in TEACHERS}
    weights["coco"] = COCO

    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True)
        for image in (merged / "images" / split).iterdir():
            link(image, out / "images" / split / image.name)
            shutil.copyfile(merged / "labels" / split / f"{image.stem}.txt",
                            out / "labels" / split / f"{image.stem}.txt")

    added, counts = {}, Counter()
    for prefix, plan in FILL.items():
        images = sorted((out / "images" / "train").glob(f"{prefix}_*"))
        if args.smoke:
            images = random.Random(0).sample(images, 64)
        for image in images:
            added[image] = (read_boxes(out / "labels" / "train" / f"{image.stem}.txt"), [])
        for teacher, classes in plan.items():
            for image, found in predict(YOLO(weights[teacher]), images, classes):
                old, new = added[image]
                for cls, xywh in found:
                    c = names.index(cls)
                    # X and NO-X on the same spot contradict each other: the existing box wins
                    pair = {c, names.index(cls[3:]) if cls.startswith("NO-") else
                            names.index(f"NO-{cls}") if f"NO-{cls}" in names else c}
                    if not any(k in pair and iou(xywh, b) > 0.5 for k, b in old + new):
                        new.append((c, xywh))
                        counts[prefix, cls] += 1
    for image, (old, new) in added.items():
        if new:
            (out / "labels" / "train" / f"{image.stem}.txt").write_text(
                "".join(f"{c} {' '.join(f'{v:.6f}' for v in xywh)}\n" for c, xywh in old + new))

    config["path"] = out.as_posix()
    (out / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    preview(out, added, names, work)
    for (prefix, cls), n in sorted(counts.items()):
        print(f"{prefix} {cls}: +{n}")
    print(f"DONE: {out}")


if __name__ == "__main__":
    main()
