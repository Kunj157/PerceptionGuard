"""YOLO inference with pinned, checksum-verified weights."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Any

from src.gate import file_sha256

log = logging.getLogger(__name__)

MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
MODEL_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
# Keep low-confidence boxes: AP integrates over the whole precision/recall curve.
CONF_THRESHOLD = 0.001
IMAGE_SIZE = 640


def ensure_weights(path: Path, url: str = MODEL_URL, sha256: str = MODEL_SHA256) -> Path:
    """Download the weights if absent and verify their SHA-256."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading model weights from %s", url)
        urllib.request.urlretrieve(url, path)  # noqa: S310 - fixed https URL
    actual = file_sha256(path)
    if actual != sha256:
        raise RuntimeError(
            f"Model weights {path} have SHA-256 {actual}, expected {sha256}. "
            "Delete the file to download it again."
        )
    return path


def load_model(weights: Path) -> Any:
    from ultralytics import YOLO

    return YOLO(str(ensure_weights(weights)))


def run_inference(
    model: Any,
    image_paths: list[str],
    conf: float = CONF_THRESHOLD,
    batch_size: int = 16,
) -> list[dict]:
    """Run the model on images and return detections per image."""
    preds = []
    for start in range(0, len(image_paths), batch_size):
        batch = image_paths[start : start + batch_size]
        results = model.predict(source=batch, imgsz=IMAGE_SIZE, conf=conf, verbose=False)
        for img_path, result in zip(batch, results, strict=True):
            detections = [
                {
                    "class_id": int(box.cls[0]),
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist(),
                }
                for box in result.boxes
            ]
            preds.append(
                {"name": Path(img_path).name, "image_path": img_path, "detections": detections}
            )
    return preds
