import io
import zipfile

import numpy as np
from PIL import Image

NAMES = {i: f"c{i}" for i in range(80)}


def jpeg_bytes(seed=0, size=(64, 48)):
    a = np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG")
    return buf.getvalue()


def make_zip(files: dict[str, bytes | str], extra=None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
        for zi, data in (extra or []):
            z.writestr(zi, data)
    return buf.getvalue()


def yaml_text(names=None, nc=None, split="test"):
    names = names or {0: "fire", 1: "smoke"}
    s = f"path: .\n{split}: images/test\nnc: {nc if nc is not None else len(names)}\nnames:\n"
    return s + "".join(f"  {k}: {v}\n" for k, v in names.items())


def good_files(n=4, names=None, labels=None):
    f = {"data.yaml": yaml_text(names)}
    for i in range(n):
        f[f"images/test/{i:04d}.jpg"] = jpeg_bytes(i)
        f[f"labels/test/{i:04d}.txt"] = (labels or {}).get(i, "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
    return f
