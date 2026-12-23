"""Merge several YOLO PPE datasets into one 18-class dataset.

    py scripts/merge_ppe_datasets.py <folder with dataset1..dataset4> <output folder> [dataset to skip ...]

Classes are matched by name per source. Unmapped classes are dropped, and an image
whose boxes were all dropped is skipped. Exact duplicate images are kept once
(test and valid win over train). Images are hard-linked, so originals are not copied.
"""
import hashlib
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

CLASSES = [
    "Person", "Hardhat", "NO-Hardhat", "Gloves", "NO-Gloves", "Goggles", "NO-Goggles",
    "Mask", "NO-Mask", "Safety Vest", "NO-Safety Vest", "Boots", "NO-Boots",
    "Harness", "NO-Harness", "Ladder", "Safety Cone", "Fall-Detected",
]

# source class name (lower case) -> target class. Names already equal to a target need no entry.
ALIASES = {
    "helmet": "Hardhat", "no_helmet": "NO-Hardhat",
    "glove": "Gloves", "no_glove": "NO-Gloves", "no_gloves": "NO-Gloves",
    "no_goggle": "NO-Goggles", "no_goggles": "NO-Goggles",
    "vest": "Safety Vest", "no_vest": "NO-Safety Vest",
    "no_boots": "NO-Boots", "no boots": "NO-Boots",
    "safety_harness": "Harness", "no_harness": "NO-Harness",
    # The hirotec BreathingApparatus classes are deliberately not mapped to Mask / NO-Mask:
    # its No_BreathingApparatus boxes include faces wearing ordinary masks.
}
TARGET = {name.lower(): i for i, name in enumerate(CLASSES)}
TARGET.update({src: TARGET[dst.lower()] for src, dst in ALIASES.items()})

SPLITS = ("test", "val", "train")  # order matters for de-duplication
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_dirs(root: Path, split: str):
    """Image and label folders for both common layouts."""
    name = "valid" if split == "val" and (root / "valid").is_dir() else split
    for images, labels in ((root / name / "images", root / name / "labels"),
                           (root / "images" / name, root / "labels" / name)):
        if images.is_dir():
            return images, labels
    return None


def convert(line: str, names: list[str]):
    """One label line -> (target id, 'xc yc w h'), or None when the class is dropped."""
    parts = line.split()
    target = TARGET.get(names[int(parts[0])].lower())
    if target is None:
        return None
    values = [float(v) for v in parts[1:]]
    if len(values) > 4:  # polygon -> bounding box
        xs, ys = values[0::2], values[1::2]
        values = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                  max(xs) - min(xs), max(ys) - min(ys)]
    return target, " ".join(f"{v:.6f}" for v in values)


def main(source: Path, out: Path, skip: set[str]):
    if out.exists():
        sys.exit(f"{out} already exists; choose a new folder")
    datasets = sorted(p.parent for p in source.glob("*/data.yaml")
                      if p.parent != out and p.parent.name not in skip)
    if not datasets:
        sys.exit(f"no */data.yaml under {source}")

    names_of = {}
    for ds in datasets:
        names = yaml.safe_load((ds / "data.yaml").read_text(encoding="utf-8"))["names"]
        names_of[ds] = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
        dropped = [n for n in names_of[ds] if n.lower() not in TARGET]
        print(f"{ds.name}: dropping {dropped or 'nothing'}")

    seen = set()
    boxes = {s: Counter() for s in SPLITS}
    stats = Counter()
    for split in SPLITS:
        out_images, out_labels = out / "images" / split, out / "labels" / split
        out_images.mkdir(parents=True)
        out_labels.mkdir(parents=True)
        for ds in datasets:
            dirs = split_dirs(ds, split)
            if not dirs:
                continue
            images, labels = dirs
            for image in sorted(images.iterdir()):
                if image.suffix.lower() not in IMAGE_EXT:
                    continue
                label = labels / f"{image.stem}.txt"
                lines = [l for l in label.read_text().splitlines() if l.strip()] if label.exists() else []
                kept = [c for c in (convert(l, names_of[ds]) for l in lines) if c]
                if lines and not kept:
                    stats[f"{ds.name}: skipped, no usable class"] += 1
                    continue
                digest = hashlib.md5(image.read_bytes()).hexdigest()
                if digest in seen:
                    stats[f"{ds.name}: skipped, duplicate"] += 1
                    continue
                seen.add(digest)
                stem = f"{ds.name}_{digest[:16]}"
                dest = out_images / f"{stem}{image.suffix.lower()}"
                try:
                    os.link(image, dest)
                except OSError:
                    shutil.copy2(image, dest)
                (out_labels / f"{stem}.txt").write_text("".join(f"{c} {xywh}\n" for c, xywh in kept))
                boxes[split].update(c for c, _ in kept)
                stats[f"{ds.name}: used"] += 1
                stats[f"images in {split}"] += 1

    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": out.resolve().as_posix(), "train": "images/train", "val": "images/val",
         "test": "images/test", "names": dict(enumerate(CLASSES))}, sort_keys=False), encoding="utf-8")

    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"\n{'id':>2} {'class':<16}{'train':>8}{'val':>8}{'test':>8}")
    for i, name in enumerate(CLASSES):
        print(f"{i:>2} {name:<16}{boxes['train'][i]:>8}{boxes['val'][i]:>8}{boxes['test'][i]:>8}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3:]))
