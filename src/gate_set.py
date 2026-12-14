"""The fixed test set used by the CI gate.

Only a manifest is committed (ci/gate_set.json): image names, scenario labels
and a pinned revision of the public Hugging Face mirror. Images and labels are
downloaded at run time and are never committed.
"""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path

from src.bdd_data import (
    load_samples,
    sample_attributes,
    sample_ground_truth,
    sample_name,
    scenario_key,
)

log = logging.getLogger(__name__)

HF_REPO = "dgural/bdd100k"
HF_REVISION = "c2e7f266756bcd07b87f1a45a35937c8eac20241"
MIN_SCENARIO_POOL = 200
IMAGES_PER_SCENARIO = 25
SEED = 0
SAMPLES_SUBSET = "samples_subset.json"


def build_gate_set(
    samples: list[dict],
    min_pool: int = MIN_SCENARIO_POOL,
    per_scenario: int = IMAGES_PER_SCENARIO,
    seed: int = SEED,
) -> dict:
    """Pick `per_scenario` images from every scenario with at least `min_pool` images."""
    pools: dict[str, list[str]] = defaultdict(list)
    for sample in samples:
        attrs = sample_attributes(sample)
        pools[scenario_key(**attrs)].append(sample_name(sample))

    rng = random.Random(seed)
    images = []
    for scenario in sorted(pools):
        names = sorted(pools[scenario])
        if len(names) < min_pool:
            continue
        for name in sorted(rng.sample(names, per_scenario)):
            images.append({"name": name, "scenario": scenario})

    return {
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "selection": {"min_pool": min_pool, "per_scenario": per_scenario, "seed": seed},
        "images": images,
    }


def load_gate_set(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def scenario_of(gate_set: dict) -> dict[str, str]:
    return {img["name"]: img["scenario"] for img in gate_set["images"]}


def fetch_gate_data(gate_set: dict, cache_dir: Path) -> None:
    """Download the gate images and the raw labels of those images into cache_dir.

    Files already in cache_dir are not downloaded again.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()

    cache_dir.mkdir(parents=True, exist_ok=True)
    names = {img["name"] for img in gate_set["images"]}
    subset_path = cache_dir / SAMPLES_SUBSET
    wanted = [f"data/{n}" for n in sorted(names) if not (cache_dir / "data" / n).exists()]
    if not subset_path.exists():
        wanted.append("samples.json")
    log.info("Gate set: %d images, %d files to download", len(names), len(wanted))
    if wanted:
        snapshot_download(
            repo_id=gate_set["hf_repo"],
            repo_type="dataset",
            revision=gate_set["hf_revision"],
            allow_patterns=wanted,
            local_dir=cache_dir,
            max_workers=8,
        )
    if subset_path.exists():
        return
    full_path = cache_dir / "samples.json"
    subset = [s for s in load_samples(full_path) if sample_name(s) in names]
    if len(subset) != len(names):
        raise RuntimeError(f"samples.json has {len(subset)} of {len(names)} gate images")
    subset_path.write_text(json.dumps({"samples": subset}))
    full_path.unlink()


def load_gate_ground_truth(cache_dir: Path) -> dict[str, list[dict]]:
    """Ground truth for the gate images, computed from the cached raw samples."""
    subset_path = cache_dir / SAMPLES_SUBSET
    if not subset_path.exists():
        raise FileNotFoundError(
            f"{subset_path} not found. Run `python ci/run_gate.py --fetch-only` first."
        )
    return {sample_name(s): sample_ground_truth(s) for s in load_samples(subset_path)}
