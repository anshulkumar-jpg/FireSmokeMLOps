"""Generate sample YOLO detection test datasets (ZIPs) from Ultralytics' bundled assets.

Ground truth is pseudo-labelled by yolov8n on the original assets, then images are transformed with
box-aware augmentations (flip, crop/zoom, brightness, fog, noise, grayscale, JPEG artifacts) to create
domain-shifted "independent" datasets. One dataset contains only negative (empty-label) images.
These are for exercising the platform with sample YOLO models, not for scientific claims.

Usage: python scripts/make_sample_datasets.py [--out data/sample_datasets] [--count 10] [--images 12]
"""
import argparse
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]


def base_images():
    import ultralytics
    assets = Path(ultralytics.__file__).parent / "assets"
    return [assets / "bus.jpg", assets / "zidane.jpg"]


def pseudo_label(model, path):
    r = model.predict(str(path), conf=0.5, verbose=False)[0]
    boxes = []
    for c, xywhn in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
        boxes.append((int(c), *xywhn))
    return boxes


def to_xyxy(b, w, h):
    c, x, y, bw, bh = b
    return c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h


def crop_zoom(img, boxes, rng):
    w, h = img.size
    s = rng.uniform(0.6, 0.95)
    cw, ch = int(w * s), int(h * s)
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    out = []
    for b in boxes:
        c, x1, y1, x2, y2 = to_xyxy(b, w, h)
        nx1, ny1, nx2, ny2 = max(x1, x0) - x0, max(y1, y0) - y0, min(x2, x0 + cw) - x0, min(y2, y0 + ch) - y0
        if nx2 - nx1 < 8 or ny2 - ny1 < 8 or (nx2 - nx1) * (ny2 - ny1) < 0.5 * (x2 - x1) * (y2 - y1):
            continue
        out.append((c, (nx1 + nx2) / 2 / cw, (ny1 + ny2) / 2 / ch, (nx2 - nx1) / cw, (ny2 - ny1) / ch))
    return img.crop((x0, y0, x0 + cw, y0 + ch)), out


def hflip(img, boxes):
    return img.transpose(Image.FLIP_LEFT_RIGHT), [(c, 1 - x, y, bw, bh) for c, x, y, bw, bh in boxes]


def domain_tf(domain, img, rng):
    if domain == "night":
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.25, 0.45))
    elif domain == "fog":
        fog = Image.new("RGB", img.size, (200, 200, 205))
        img = Image.blend(img, fog, rng.uniform(0.35, 0.6)).filter(ImageFilter.GaussianBlur(1.2))
    elif domain == "noise":
        a = np.asarray(img).astype(np.float32)
        a += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 18, a.shape)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    elif domain == "gray":
        img = img.convert("L").convert("RGB")
    elif domain == "lowres":
        w, h = img.size
        img = img.resize((w // 3, h // 3)).resize((w, h))
    elif domain == "bright":
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(1.4, 1.8))
    elif domain == "contrast":
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.4, 0.6))
    return img


DOMAINS = ["daylight", "night", "fog", "noise", "gray", "lowres", "bright", "contrast", "zoom", "negative-backgrounds"]


def make(out_dir: Path, count: int, n_images: int, seed: int):
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "models" / "yolov8n-sample" / "best.pt"))
    names = model.names
    bases = [(p, pseudo_label(model, p)) for p in base_images()]
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        domain = DOMAINS[i % len(DOMAINS)]
        rng = random.Random(seed + i)
        name = f"sample-{i + 1:02d}-{domain}"
        work = out_dir / f"_{name}"
        shutil.rmtree(work, ignore_errors=True)
        (work / "images" / "test").mkdir(parents=True)
        (work / "labels" / "test").mkdir(parents=True)
        for k in range(n_images):
            if domain == "negative-backgrounds":
                a = np.random.default_rng(seed + i * 1000 + k).integers(60, 200, (480, 640, 3), dtype=np.uint8)
                img, boxes = Image.fromarray(a).filter(ImageFilter.GaussianBlur(6)), []
            else:
                p, boxes = bases[k % len(bases)]
                img = Image.open(p).convert("RGB")
                if rng.random() < 0.5:
                    img, boxes = hflip(img, boxes)
                if domain == "zoom" or rng.random() < 0.4:
                    img, boxes = crop_zoom(img, boxes, rng)
                img = domain_tf(domain, img, rng)
            stem = f"{name}-{k:04d}"
            img.save(work / "images" / "test" / f"{stem}.jpg", quality=60 if domain == "lowres" else 92)
            (work / "labels" / "test" / f"{stem}.txt").write_text(
                "\n".join(f"{c} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}" for c, x, y, bw, bh in boxes) + ("\n" if boxes else ""))
        (work / "data.yaml").write_text(
            "path: .\ntest: images/test\nval: images/test\nnc: %d\nnames:\n%s" % (
                len(names), "".join(f"  {k}: {v}\n" for k, v in names.items())))
        zp = out_dir / f"{name}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(work.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(work).as_posix())
        shutil.rmtree(work)
        print("wrote", zp.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "sample_datasets"))
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--images", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    make(Path(a.out), a.count, a.images, a.seed)
