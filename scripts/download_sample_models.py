"""Download Ultralytics sample weights into models/<name>/best.pt with model.yaml files."""
import sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{}.pt"
SAMPLES = {"yolov8n-sample": "yolov8n", "yolo11n-sample": "yolo11n"}


def main():
    for folder, weights in SAMPLES.items():
        d = ROOT / "models" / folder
        d.mkdir(parents=True, exist_ok=True)
        dst = d / "best.pt"
        if not dst.exists():
            print("downloading", weights)
            urllib.request.urlretrieve(BASE.format(weights), dst)
        (d / "model.yaml").write_text(
            f"name: {weights}\nversion: sample\narchitecture: {weights}\nframework: ultralytics\nimgsz: 640\n"
        )
    print("done")


if __name__ == "__main__":
    sys.exit(main())
