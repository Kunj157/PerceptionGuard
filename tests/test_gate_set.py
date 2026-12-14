from src.bdd_data import sample_attributes, sample_ground_truth, scenario_key
from src.gate_set import build_gate_set, scenario_of


def make_sample(name, weather="clear", scene="highway", tod="daytime", dets=()):
    return {
        "filepath": f"data/{name}",
        "metadata": {"width": 1000, "height": 500},
        "weather": {"label": weather},
        "scene": {"label": scene},
        "timeofday": {"label": tod},
        "detections": {"detections": list(dets)},
    }


def test_attributes_are_normalized():
    attrs = sample_attributes(make_sample("a.jpg", weather="undefined", tod="daytime"))
    assert attrs == {"weather": "unknown", "scene": "highway", "time_of_day": "day"}
    assert scenario_key(**attrs) == "unknown/highway/day"


def test_ground_truth_boxes_are_absolute_xyxy():
    det = {"label": "car", "bounding_box": [0.1, 0.2, 0.3, 0.4]}
    boxes = sample_ground_truth(make_sample("a.jpg", dets=[det]))
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]["bbox"]
    assert (x1, y1) == (100.0, 100.0)
    assert abs(x2 - 400.0) < 1e-9 and abs(y2 - 300.0) < 1e-9


def test_gate_set_keeps_only_large_scenarios_and_is_deterministic():
    samples = [make_sample(f"big{i}.jpg") for i in range(30)]
    samples += [make_sample(f"small{i}.jpg", weather="rainy") for i in range(5)]
    first = build_gate_set(samples, min_pool=10, per_scenario=4, seed=1)
    second = build_gate_set(list(reversed(samples)), min_pool=10, per_scenario=4, seed=1)
    assert first == second
    assert len(first["images"]) == 4
    assert set(scenario_of(first).values()) == {"clear/highway/day"}


def test_labels_map_to_coco_ids_and_unknown_labels_are_dropped():
    dets = [
        {"label": label, "bounding_box": [0.1, 0.1, 0.1, 0.1]}
        for label in ("pedestrian", "rider", "bicycle", "motorcycle", "traffic sign", "trailer")
    ]
    ids = [b["class_id"] for b in sample_ground_truth(make_sample("a.jpg", dets=dets))]
    assert ids == [0, 0, 1, 3]
