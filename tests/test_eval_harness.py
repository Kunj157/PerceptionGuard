import contextlib
import io
import math
import random

import numpy as np
import pytest

from src.eval_harness import (
    EVAL_CLASSES,
    average_precision,
    iou_matrix,
    match_detections,
    mean_average_precision,
    per_class_ap,
    score_scenarios,
)


def box(x1, y1, x2, y2):
    return [float(x1), float(y1), float(x2), float(y2)]


def test_iou_perfect_none_and_partial():
    a = np.array([box(0, 0, 10, 10)])
    assert iou_matrix(a, a)[0, 0] == 1.0
    assert iou_matrix(a, np.array([box(20, 20, 30, 30)]))[0, 0] == 0.0
    assert iou_matrix(a, np.array([box(5, 5, 15, 15)]))[0, 0] == pytest.approx(25 / 175)


def test_matching_each_ground_truth_box_only_once():
    gts = np.array([box(0, 0, 10, 10)])
    dets = np.array([box(0, 0, 10, 10), box(0, 0, 10, 10)])
    assert match_detections(dets, gts).tolist() == [True, False]


def test_matching_below_threshold_is_false_positive():
    gts = np.array([box(0, 0, 10, 10)])
    dets = np.array([box(5, 5, 15, 15)])  # IoU 1/7
    assert match_detections(dets, gts).tolist() == [False]


def test_ap_perfect_is_one_and_no_detections_is_zero():
    assert average_precision(np.array([0.9]), np.array([True]), 1) == pytest.approx(1.0)
    assert average_precision(np.array([]), np.array([], dtype=bool), 3) == 0.0
    assert math.isnan(average_precision(np.array([0.9]), np.array([False]), 0))


def test_ap_half_recall():
    # one of two objects found, no false positives: precision 1 up to recall 0.5
    ap = average_precision(np.array([0.9]), np.array([True]), 2)
    assert ap == pytest.approx(51 / 101)


def test_map_ignores_classes_without_ground_truth():
    gt = {"a.jpg": [{"class_id": 2, "bbox": box(0, 0, 10, 10)}]}
    preds = {
        "a.jpg": [
            {"class_id": 2, "confidence": 0.9, "bbox": box(0, 0, 10, 10)},
            {"class_id": 0, "confidence": 0.8, "bbox": box(50, 50, 60, 60)},
        ]
    }
    assert mean_average_precision(preds, gt, ["a.jpg"]) == pytest.approx(1.0)
    aps = per_class_ap(preds, gt, ["a.jpg"])
    assert math.isnan(aps[0]) and aps[2] == pytest.approx(1.0)


def test_score_scenarios_groups_images():
    gt = {
        "a.jpg": [{"class_id": 2, "bbox": box(0, 0, 10, 10)}],
        "b.jpg": [{"class_id": 2, "bbox": box(0, 0, 10, 10)}],
    }
    preds = [
        {
            "name": "a.jpg",
            "detections": [{"class_id": 2, "confidence": 0.9, "bbox": box(0, 0, 10, 10)}],
        },
        {"name": "b.jpg", "detections": []},
    ]
    scores, counts = score_scenarios(preds, gt, {"a.jpg": "s1", "b.jpg": "s2"})
    assert scores == {"s1": pytest.approx(1.0), "s2": 0.0}
    assert counts == {"s1": 1, "s2": 1}


def test_score_scenarios_without_ground_truth_raises():
    preds = [{"name": "a.jpg", "detections": []}]
    with pytest.raises(ValueError, match="no ground truth"):
        score_scenarios(preds, {"a.jpg": []}, {"a.jpg": "s1"})


# --- reference check against pycocotools -------------------------------------


def random_dataset(seed, n_images=40):
    """Random ground truth and noisy detections, including misses, duplicates, FPs."""
    rng = random.Random(seed)
    classes = list(EVAL_CLASSES)[:4]
    gt, preds = {}, {}
    for i in range(n_images):
        name = f"img{i:03d}.jpg"
        gt[name], preds[name] = [], []
        for _ in range(rng.randint(0, 8)):
            x, y = rng.uniform(0, 600), rng.uniform(0, 300)
            w, h = rng.uniform(5, 120), rng.uniform(5, 120)
            cls = rng.choice(classes)
            gt[name].append({"class_id": cls, "bbox": box(x, y, x + w, y + h)})
            for _ in range(rng.choice([0, 1, 1, 1, 2])):  # miss, hit, duplicate
                j = lambda s: rng.gauss(0, s * 0.15)  # noqa: E731
                preds[name].append(
                    {
                        "class_id": cls if rng.random() > 0.1 else rng.choice(classes),
                        "confidence": round(rng.random(), 4),
                        "bbox": box(x + j(w), y + j(h), x + w + j(w), y + h + j(h)),
                    }
                )
        for _ in range(rng.randint(0, 4)):  # pure false positives
            x, y = rng.uniform(0, 600), rng.uniform(0, 300)
            preds[name].append(
                {
                    "class_id": rng.choice(classes),
                    "confidence": round(rng.random(), 4),
                    "bbox": box(x, y, x + rng.uniform(5, 80), y + rng.uniform(5, 80)),
                }
            )
    return gt, preds


def pycocotools_map50(gt, preds):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    names = sorted(gt)
    images, annotations, results = [], [], []
    for img_id, name in enumerate(names, start=1):
        images.append({"id": img_id, "width": 1000, "height": 1000})
        for g in gt[name]:
            x1, y1, x2, y2 = g["bbox"]
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": img_id,
                    "category_id": g["class_id"],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                }
            )
        for p in preds[name]:
            x1, y1, x2, y2 = p["bbox"]
            results.append(
                {
                    "image_id": img_id,
                    "category_id": p["class_id"],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": p["confidence"],
                }
            )
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": c} for c in EVAL_CLASSES],
        }
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(results)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev.stats[0]


@pytest.mark.parametrize("seed", range(5))
def test_map_matches_pycocotools(seed):
    pytest.importorskip("pycocotools")
    gt, preds = random_dataset(seed)
    ours = mean_average_precision(preds, gt, list(gt))
    assert ours == pytest.approx(pycocotools_map50(gt, preds), abs=1e-9)
