"""Safe ZIP handling and Ultralytics-YOLO detection dataset validation.

No dependency on the web app or on ultralytics: it is used by the API (upload validation) and by the
evaluator subprocess (pre-flight check). Never executes or unpickles anything; YAML is loaded with safe_load.
"""
from __future__ import annotations

import hashlib
import os
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image, UnidentifiedImageError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ARCHIVE_EXTS = {".zip", ".tar", ".gz", ".tgz", ".7z", ".rar", ".bz2", ".xz"}
MAX_REPORT_EXAMPLES = 20


class UnsafeArchive(ValueError):
    pass


@dataclass
class Limits:
    max_files: int = 200_000
    max_extracted_bytes: int = 16 * 1024**3
    max_ratio: float = 200.0
    max_depth: int = 12
    max_image_pixels: int = 100_000_000


def _check_member_name(name: str):
    if not name or "\x00" in name or "\\" in name:
        raise UnsafeArchive(f"unsafe member name: {name!r}")
    p = PurePosixPath(name)
    if p.is_absolute() or name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        raise UnsafeArchive(f"absolute path in archive: {name!r}")
    if ".." in p.parts:
        raise UnsafeArchive(f"path traversal in archive: {name!r}")


def inspect_zip(zip_path: Path, limits: Limits) -> list[zipfile.ZipInfo]:
    """Validate the archive directory without extracting. Raises UnsafeArchive."""
    if not zipfile.is_zipfile(zip_path):
        raise UnsafeArchive("file is not a valid ZIP archive")
    infos = []
    total = 0
    with zipfile.ZipFile(zip_path) as z:
        members = z.infolist()
        if len(members) > limits.max_files:
            raise UnsafeArchive(f"too many files in archive ({len(members)} > {limits.max_files})")
        for info in members:
            _check_member_name(info.filename)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise UnsafeArchive(f"symlink in archive: {info.filename!r}")
            if info.flag_bits & 0x1:
                raise UnsafeArchive("encrypted archives are not supported")
            if len(PurePosixPath(info.filename).parts) > limits.max_depth:
                raise UnsafeArchive(f"path nesting too deep: {info.filename!r}")
            if info.is_dir():
                continue
            ext = PurePosixPath(info.filename).suffix.lower()
            if ext in ARCHIVE_EXTS:
                raise UnsafeArchive(f"nested archive not allowed: {info.filename!r}")
            total += info.file_size
            if total > limits.max_extracted_bytes:
                raise UnsafeArchive("extracted size exceeds limit")
            if info.compress_size > 0 and info.file_size / info.compress_size > limits.max_ratio and info.file_size > 1_000_000:
                raise UnsafeArchive(f"suspicious compression ratio for {info.filename!r} (possible zip bomb)")
            infos.append(info)
    return infos


def safe_extract(zip_path: Path, dest: Path, limits: Limits) -> int:
    """Extract only after inspect_zip passes; enforces sizes on actual streamed bytes. Returns file count."""
    infos = inspect_zip(zip_path, limits)
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    written = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in infos:
            target = (root / info.filename).resolve()
            if root not in target.parents:
                raise UnsafeArchive(f"path traversal in archive: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                n = 0
                while chunk := src.read(1 << 20):
                    n += len(chunk)
                    written += len(chunk)
                    if n > info.file_size + 1024 or written > limits.max_extracted_bytes:
                        raise UnsafeArchive("archive entry exceeds its declared size (possible zip bomb)")
                    out.write(chunk)
    return len(infos)


def find_dataset_root(extracted: Path) -> Path | None:
    """Locate the directory holding data.yaml (root or a single wrapper folder)."""
    for cand in [extracted, *[d for d in sorted(extracted.iterdir()) if d.is_dir()][:3]]:
        for n in ("data.yaml", "data.yml"):
            if (cand / n).is_file():
                return cand
    return None


def _labels_dir_for(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return images_dir.parent / "labels" / images_dir.name


def _normalize_names(names) -> dict[int, str] | None:
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        try:
            return {int(k): str(v) for k, v in names.items()}
        except (TypeError, ValueError):
            return None
    return None


def resolve_split(root: Path, cfg: dict, split_hint: str | None = None) -> tuple[str, Path]:
    base = (root / str(cfg.get("path") or ".")).resolve()
    for key in ([split_hint] if split_hint else []) + ["test", "val"]:
        if key and cfg.get(key):
            rel = cfg[key]
            if isinstance(rel, list):
                rel = rel[0]
            return key, (base / str(rel)).resolve()
    return "test", (root / "images" / "test").resolve()


def validate_dataset(root: Path, limits: Limits | None = None, missing_labels: str = "error",
                     split_hint: str | None = None) -> dict:
    """Validate an extracted dataset. `missing_labels`: 'error' or 'negative' (treat as background)."""
    limits = limits or Limits()
    Image.MAX_IMAGE_PIXELS = limits.max_image_pixels
    errors: list[str] = []
    warnings: list[str] = []
    report: dict = {
        "status": "invalid", "errors": errors, "warnings": warnings, "image_count": 0, "annotation_count": 0,
        "empty_label_images": 0, "missing_label_files": 0, "unreadable_images": 0, "invalid_label_files": 0,
        "invalid_label_lines": 0, "orphan_label_files": 0, "unknown_class_ids": 0, "duplicate_images": 0,
        "class_counts": {}, "names": {}, "split": None, "examples": {}, "images_per_class": {},
    }
    ex = report["examples"]

    def note(kind, item):
        lst = ex.setdefault(kind, [])
        if len(lst) < MAX_REPORT_EXAMPLES:
            lst.append(item)

    root_dir = find_dataset_root(root)
    if root_dir is None:
        errors.append("data.yaml not found at archive root")
        return report
    yaml_path = next(p for p in (root_dir / "data.yaml", root_dir / "data.yml") if p.is_file())
    try:
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        errors.append(f"data.yaml is not valid YAML: {str(e)[:200]}")
        return report
    if not isinstance(cfg, dict):
        errors.append("data.yaml must be a mapping")
        return report
    report["yaml_text"] = yaml_path.read_text(encoding="utf-8")[:20000]
    report["dataset_root"] = str(root_dir.relative_to(root)) if root_dir != root else "."
    names = _normalize_names(cfg.get("names"))
    if not names:
        errors.append("data.yaml: required field 'names' is missing or malformed")
        return report
    if "nc" in cfg and int(cfg["nc"]) != len(names):
        errors.append(f"data.yaml: nc={cfg['nc']} does not match {len(names)} names")
    if sorted(names) != list(range(len(names))):
        errors.append("data.yaml: class ids must be contiguous starting at 0")
    report["names"] = {str(k): v for k, v in sorted(names.items())}

    split, images_dir = resolve_split(root_dir, cfg, split_hint)
    report["split"] = split
    root_resolved = root_dir.resolve()
    if root_resolved not in images_dir.parents and images_dir != root_resolved:
        errors.append("image directory resolves outside the dataset")
        return report
    if not images_dir.is_dir():
        errors.append(f"image directory not found for split '{split}': {images_dir.relative_to(root_resolved) if root_resolved in images_dir.parents else images_dir}")
        return report
    labels_dir = _labels_dir_for(images_dir)
    report["images_dir"] = str(images_dir.relative_to(root_resolved)).replace(os.sep, "/")
    report["labels_dir"] = str(labels_dir.relative_to(root_resolved)).replace(os.sep, "/") if root_resolved in labels_dir.parents else None
    if not labels_dir.is_dir():
        errors.append("labels directory not found (expected sibling of images/ named labels/)")
        return report

    images = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        errors.append("no images found in the test split")
        return report
    hashes: dict[str, list[str]] = {}
    image_hashes: dict[str, str] = {}
    class_ids = set(names)
    seen_label_files = set()
    img_per_class: dict[int, set] = {}
    for img in images:
        rel = img.relative_to(images_dir)
        rel_s = str(rel).replace(os.sep, "/")
        try:
            h = hashlib.sha256()
            with open(img, "rb") as f:
                while c := f.read(1 << 20):
                    h.update(c)
            with Image.open(img) as im:
                im.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError, SyntaxError) as e:
            report["unreadable_images"] += 1
            note("unreadable_images", f"{rel_s}: {type(e).__name__}")
            continue
        report["image_count"] += 1
        hd = h.hexdigest()
        hashes.setdefault(hd, []).append(rel_s)
        image_hashes[rel_s] = hd
        lab = (labels_dir / rel).with_suffix(".txt")
        seen_label_files.add(lab.resolve())
        if not lab.is_file():
            report["missing_label_files"] += 1
            note("missing_label_files", rel_s)
            continue
        try:
            text = lab.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            report["invalid_label_files"] += 1
            note("invalid_label_files", f"{rel_s}: unreadable")
            continue
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            report["empty_label_images"] += 1   # legitimate negative image
            continue
        bad = False
        for n, ln in enumerate(lines, 1):
            tok = ln.split()
            try:
                if len(tok) != 5:
                    raise ValueError(f"expected 5 columns, got {len(tok)}")
                cid = int(tok[0])
                x, y, w, h_ = (float(t) for t in tok[1:])
                if cid not in class_ids:
                    report["unknown_class_ids"] += 1
                    raise ValueError(f"unknown class id {cid}")
                if not all(0.0 <= v <= 1.0 for v in (x, y, w, h_)) or w <= 0 or h_ <= 0:
                    raise ValueError("coordinates must be normalized in [0,1] with positive size")
                report["annotation_count"] += 1
                report["class_counts"][str(cid)] = report["class_counts"].get(str(cid), 0) + 1
                img_per_class.setdefault(cid, set()).add(rel_s)
            except ValueError as e:
                bad = True
                report["invalid_label_lines"] += 1
                note("invalid_label_lines", f"{rel_s}:{n}: {e}")
        if bad:
            report["invalid_label_files"] += 1
    all_labels = {p.resolve() for p in labels_dir.rglob("*.txt")}
    orphans = all_labels - seen_label_files
    report["orphan_label_files"] = len(orphans)
    for o in list(orphans)[:MAX_REPORT_EXAMPLES]:
        note("orphan_label_files", o.name)
    dups = {h: files for h, files in hashes.items() if len(files) > 1}
    report["duplicate_images"] = sum(len(f) - 1 for f in dups.values())
    report["duplicate_groups"] = [files[:5] for files in list(dups.values())[:MAX_REPORT_EXAMPLES]]
    report["images_per_class"] = {str(k): len(v) for k, v in img_per_class.items()}
    report["image_hashes"] = image_hashes
    report["missing_labels_policy"] = missing_labels

    if report["unreadable_images"]:
        errors.append(f"{report['unreadable_images']} image(s) could not be decoded")
    if report["unknown_class_ids"]:
        errors.append(f"{report['unknown_class_ids']} annotation(s) use class ids not defined in data.yaml")
    other_bad = report["invalid_label_lines"] - report["unknown_class_ids"]
    if other_bad > 0:
        errors.append(f"{other_bad} malformed annotation line(s)")
    if report["missing_label_files"]:
        msg = f"{report['missing_label_files']} image(s) have no label file (distinct from empty-label negatives)"
        (errors if missing_labels == "error" else warnings).append(msg)
    if report["orphan_label_files"]:
        warnings.append(f"{report['orphan_label_files']} label file(s) have no matching image")
    if report["duplicate_images"]:
        warnings.append(f"{report['duplicate_images']} duplicate image(s) detected")
    if report["empty_label_images"]:
        warnings.append(f"{report['empty_label_images']} image(s) have empty labels (treated as negatives)")
    if report["annotation_count"] == 0 and not errors:
        warnings.append("dataset contains no annotated objects (negative-only dataset)")
    report["status"] = "invalid" if errors else "valid"
    return report


def materialize_missing_labels(root: Path, report: dict):
    """For the 'negative' policy: create explicit empty label files so evaluators see background images."""
    if not report.get("labels_dir") or not report.get("images_dir"):
        return
    images_dir = root / report["images_dir"]
    labels_dir = root / report["labels_dir"]
    for img in images_dir.rglob("*"):
        if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
            lab = (labels_dir / img.relative_to(images_dir)).with_suffix(".txt")
            if not lab.exists():
                lab.parent.mkdir(parents=True, exist_ok=True)
                lab.write_text("")
