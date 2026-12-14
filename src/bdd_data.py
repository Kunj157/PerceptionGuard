"""Read BDD100K samples in the FiftyOne `samples.json` format.

This is the format of the public `dgural/bdd100k` mirror on Hugging Face.
Boxes are stored as normalized [x, y, w, h]; this module returns absolute
[x1, y1, x2, y2] pixel boxes.
"""

from __future__ import annotations

import json
from pathlib import Path

BDD_CLASS_MAP = {
    "bike": 0, "bus": 1, "car": 2, "motor": 3, "person": 4,
    "rider": 5, "traffic light": 6, "traffic sign": 7, "train": 8, "truck": 9,
}

_LABEL_RENAMES = {
    "weather": {"undefined": "unknown"},
    "scene": {"undefined": "unknown"},
    "time_of_day": {"daytime": "day", "undefined": "unknown"},
}


def load_samples(samples_json: Path) -> list[dict]:
    with open(samples_json) as f:
        return json.load(f)["samples"]


def sample_name(sample: dict) -> str:
    return Path(sample["filepath"]).name


def sample_attributes(sample: dict) -> dict[str, str]:
    """Return normalized weather, scene and time_of_day labels."""
    raw = {
        "weather": sample["weather"]["label"],
        "scene": sample["scene"]["label"],
        "time_of_day": sample["timeofday"]["label"],
    }
    return {key: _LABEL_RENAMES[key].get(value, value) for key, value in raw.items()}


def scenario_key(weather: str, scene: str, time_of_day: str) -> str:
    return f"{weather}/{scene}/{time_of_day}"


def sample_ground_truth(sample: dict) -> list[dict]:
    """Convert one sample's detections into absolute-pixel ground-truth boxes."""
    img_w = sample["metadata"]["width"]
    img_h = sample["metadata"]["height"]
    boxes = []
    for det in sample["detections"]["detections"]:
        label = det["label"]
        if label not in BDD_CLASS_MAP:
            continue
        x, y, w, h = det["bounding_box"]
        boxes.append(
            {
                "class_id": BDD_CLASS_MAP[label],
                "bbox": [x * img_w, y * img_h, (x + w) * img_w, (y + h) * img_h],
            }
        )
    return boxes


def ground_truth_map(samples: list[dict]) -> dict[str, list[dict]]:
    return {sample_name(s): sample_ground_truth(s) for s in samples}
