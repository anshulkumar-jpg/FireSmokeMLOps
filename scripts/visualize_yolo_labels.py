"""Draw YOLO labels on every image of a dataset.

    py scripts/visualize_yolo_labels.py <dataset folder with data.yaml> <output folder>
"""
import colorsys
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import yaml


def colour(i: int, total: int):
    r, g, b = colorsys.hsv_to_rgb(i / total, 0.9, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def draw(image: Path, label: Path, out: Path, names: dict):
    picture = cv2.imread(str(image))
    if picture is None:
        return False
    height, width = picture.shape[:2]
    scale = max(width, height) / 640
    thick, size = max(round(2 * scale), 1), 0.45 * scale
    for line in label.read_text().splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        c, x, y, w, h = int(c), float(x), float(y), float(w), float(h)
        left, top = int((x - w / 2) * width), int((y - h / 2) * height)
        right, bottom = int((x + w / 2) * width), int((y + h / 2) * height)
        col = colour(c, len(names))
        cv2.rectangle(picture, (left, top), (right, bottom), col, thick)
        (tw, th), _ = cv2.getTextSize(names[c], cv2.FONT_HERSHEY_SIMPLEX, size, 1)
        ty = max(top, th + 4)
        cv2.rectangle(picture, (left, ty - th - 4), (left + tw, ty), col, -1)
        cv2.putText(picture, names[c], (left, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, size,
                    (0, 0, 0), 1, cv2.LINE_AA)
    return cv2.imwrite(str(out / image.name), picture)


def main(root: Path, out: Path):
    if out.exists():
        sys.exit(f"{out} already exists; choose a new folder")
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    with ThreadPoolExecutor(8) as pool:
        for split in ("train", "val", "test"):
            (out / split).mkdir(parents=True)
            images = sorted((root / "images" / split).iterdir())
            done = sum(pool.map(lambda p: draw(p, root / "labels" / split / f"{p.stem}.txt",
                                               out / split, names), images))
            print(f"{split}: {done} of {len(images)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
