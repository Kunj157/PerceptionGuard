"""Detection metrics: mean average precision at IoU 0.5 (mAP@0.5).

The computation follows the COCO evaluation protocol of pycocotools, for one
IoU threshold, area range "all" and 100 detections per image and class:

1. Per image and class, sort detections by confidence and keep the top 100.
2. Greedy matching: each detection takes the unmatched ground-truth box with
   the highest IoU, if that IoU is >= 0.5. Matched detections are TP, the
   others FP.
3. Pool all detections of the class over the images, sort by confidence and
   build the precision/recall curve.
4. Make precision monotonically decreasing and sample it at 101 recall points
   (0.00, 0.01, ..., 1.00). AP is the mean of the 101 samples.
5. mAP is the mean AP over the classes that have at least one ground-truth box.

tests/test_eval_harness.py checks this module against pycocotools.

Class ids are COCO ids, because the model is trained on COCO. Only the COCO
classes that also exist in BDD100K are evaluated (EVAL_CLASSES).
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

EVAL_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck",
    9: "traffic light",
}
IOU_THRESHOLD = 0.5
MAX_DETS = 100
RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)

METRIC_NAME = "mAP@0.5 (COCO 101-point), 8 COCO classes shared with BDD100K"


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N, 4) and every box in b (M, 4), xyxy format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def match_detections(
    det_boxes: np.ndarray, gt_boxes: np.ndarray, iou_threshold: float = IOU_THRESHOLD
) -> np.ndarray:
    """Greedy matching for one image and class. Detections must be sorted by score.

    Returns a boolean array: True where the detection is a true positive.
    """
    ious = iou_matrix(det_boxes, gt_boxes)
    gt_taken = np.zeros(len(gt_boxes), dtype=bool)
    is_tp = np.zeros(len(det_boxes), dtype=bool)
    for d in range(len(det_boxes)):
        best_iou, best_g = min(iou_threshold, 1 - 1e-10), -1
        for g in range(len(gt_boxes)):
            if gt_taken[g] or ious[d, g] < best_iou:
                continue
            best_iou, best_g = ious[d, g], g
        if best_g >= 0:
            gt_taken[best_g] = True
            is_tp[d] = True
    return is_tp


def average_precision(scores: np.ndarray, is_tp: np.ndarray, num_gt: int) -> float:
    """COCO 101-point interpolated AP from pooled detections of one class."""
    if num_gt == 0:
        return math.nan
    order = np.argsort(-scores, kind="mergesort")
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    recall = tp / num_gt
    precision = tp / (tp + fp + np.spacing(1))
    precision = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    idx = np.searchsorted(recall, RECALL_THRESHOLDS, side="left")
    sampled = np.array([precision[i] if i < len(precision) else 0.0 for i in idx])
    return float(sampled.mean())


def _class_arrays(dets: list[dict], class_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Boxes and scores of one class, sorted by score, top MAX_DETS."""
    own = [d for d in dets if d["class_id"] == class_id]
    own.sort(key=lambda d: -d["confidence"])
    own = own[:MAX_DETS]
    boxes = np.array([d["bbox"] for d in own], dtype=float).reshape(-1, 4)
    scores = np.array([d["confidence"] for d in own], dtype=float)
    return boxes, scores


def per_class_ap(
    predictions: dict[str, list[dict]],
    ground_truth: dict[str, list[dict]],
    names: list[str],
) -> dict[int, float]:
    """AP@0.5 of every evaluated class over the given images. NaN if no ground truth."""
    result = {}
    for class_id in EVAL_CLASSES:
        all_scores, all_tp, num_gt = [], [], 0
        for name in sorted(names):
            det_boxes, scores = _class_arrays(predictions.get(name, []), class_id)
            gt_boxes = np.array(
                [g["bbox"] for g in ground_truth.get(name, []) if g["class_id"] == class_id],
                dtype=float,
            ).reshape(-1, 4)
            num_gt += len(gt_boxes)
            all_scores.append(scores)
            all_tp.append(match_detections(det_boxes, gt_boxes))
        result[class_id] = average_precision(
            np.concatenate(all_scores), np.concatenate(all_tp), num_gt
        )
    return result


def mean_average_precision(
    predictions: dict[str, list[dict]],
    ground_truth: dict[str, list[dict]],
    names: list[str],
) -> float:
    """mAP@0.5 over the classes with ground truth in `names`. NaN if there is none."""
    aps = [ap for ap in per_class_ap(predictions, ground_truth, names).values()]
    valid = [ap for ap in aps if not math.isnan(ap)]
    return float(np.mean(valid)) if valid else math.nan


def score_scenarios(
    predictions: list[dict],
    ground_truth: dict[str, list[dict]],
    scenario_of: dict[str, str],
    skip_undefined: bool = False,
) -> tuple[dict[str, float], dict[str, int]]:
    """Return mAP@0.5 and the image count of every scenario.

    A scenario without any ground-truth box of an evaluated class has no defined
    score. It raises ValueError, or is left out when skip_undefined is True.
    """
    dets_by_name = {p["name"]: p["detections"] for p in predictions}
    names_by_scenario: dict[str, list[str]] = defaultdict(list)
    for name in dets_by_name:
        names_by_scenario[scenario_of[name]].append(name)

    scores, counts = {}, {}
    for scenario, names in sorted(names_by_scenario.items()):
        value = mean_average_precision(dets_by_name, ground_truth, names)
        if math.isnan(value):
            if skip_undefined:
                continue
            raise ValueError(f"Scenario {scenario!r} has no ground truth of evaluated classes")
        scores[scenario], counts[scenario] = value, len(names)
    return scores, counts
