"""Balance the train split of a YOLO dataset without copying or deleting files.

    py scripts/balance_train_list.py <dataset folder with data.yaml>

Writes train_balanced.txt (rare-class images listed several times, half of the
Hardhat-only images left out) and data_balanced.yaml. val and test are unchanged.
"""
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

TARGET = 10000  # classes with fewer train boxes than this are repeated
MAX_REPEAT = 4


def main(root: Path):
    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    names = config["names"]
    items = []
    for image in sorted((root / config["train"]).iterdir()):
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        items.append((image, Counter(int(l.split()[0]) for l in label.read_text().splitlines() if l.strip())))
    before = sum((c for _, c in items), Counter())

    factor = {i: min(MAX_REPEAT, max(1.0, (TARGET / before[i]) ** 0.5)) for i in before}
    only_hardhat = {i for i, n in names.items() if n == "Hardhat"}
    rng = random.Random(0)
    lines, after = [], Counter()
    for image, boxes in items:
        if set(boxes) <= only_hardhat:
            repeat = rng.random() < 0.5
        else:
            wanted = max(factor[c] for c in boxes)
            repeat = int(wanted) + (rng.random() < wanted % 1)
        lines += [image.resolve().as_posix()] * repeat
        for c, n in boxes.items():
            after[c] += n * repeat

    (root / "train_balanced.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config["train"] = "train_balanced.txt"
    (root / "data_balanced.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"images per epoch: {len(items)} -> {len(lines)}")
    for i, name in names.items():
        print(f"{name}|{before[i]}|{after[i]}")
    for label, c in (("before", before), ("after", after)):
        print(f"largest / smallest {label}: {max(c.values()) / min(c.values()):.1f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
