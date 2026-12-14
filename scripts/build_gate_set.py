"""Build ci/gate_set.json, the fixed test set of the CI gate.

Run this only when the gate set must change. A new gate set needs a new
baseline (`python ci/run_gate.py --update-baseline`) in the same PR.

Usage:
    python scripts/build_gate_set.py [--samples path/to/samples.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bdd_data import load_samples  # noqa: E402
from src.gate_set import HF_REPO, HF_REVISION, build_gate_set  # noqa: E402

OUTPUT = Path(__file__).resolve().parent.parent / "ci" / "gate_set.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, help="Local samples.json of the HF mirror")
    args = parser.parse_args()

    samples_path = args.samples
    if samples_path is None:
        from huggingface_hub import hf_hub_download

        samples_path = Path(
            hf_hub_download(HF_REPO, "samples.json", repo_type="dataset", revision=HF_REVISION)
        )

    gate_set = build_gate_set(load_samples(samples_path))
    OUTPUT.write_text(json.dumps(gate_set, indent=1) + "\n")
    scenarios = {img["scenario"] for img in gate_set["images"]}
    print(f"Wrote {OUTPUT}: {len(gate_set['images'])} images, {len(scenarios)} scenarios")


if __name__ == "__main__":
    main()
