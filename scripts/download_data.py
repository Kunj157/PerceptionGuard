"""Download a BDD100K subset from the public Hugging Face mirror and write metadata.csv.

The ETH Zurich mirror (dl.cv.ethz.ch) is offline, so this script uses the
`dgural/bdd100k` mirror (10,000 images in FiftyOne format) at a pinned revision.
Images stay in data/ (gitignored). Do not commit them: the BDD100K dataset has its
own licence and the images may not be redistributed through this repository.

Usage:
    python scripts/download_data.py                  # first 1500 images (sorted by name)
    python scripts/download_data.py --max-images 0   # all 10,000 images
    python scripts/download_data.py --check          # report what is on disk
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bdd_data import load_samples, sample_name  # noqa: E402
from src.gate_set import HF_REPO, HF_REVISION  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "bdd100k_raw"
IMAGES_DIR = RAW_DIR / "data"
SAMPLES_JSON = RAW_DIR / "samples.json"
METADATA_CSV = PROJECT_ROOT / "data" / "metadata.csv"
MAX_IMAGES_DEFAULT = 1500

log = logging.getLogger("download_data")


def download(patterns: list[str]) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    snapshot_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        revision=HF_REVISION,
        allow_patterns=patterns,
        local_dir=RAW_DIR,
        max_workers=8,
    )


def write_metadata(samples: list[dict], output: Path) -> int:
    """Write metadata.csv for the samples whose image is on disk. Returns the row count."""
    rows = [
        {
            "filepath": str((IMAGES_DIR / sample_name(s)).relative_to(PROJECT_ROOT)),
            "filename": sample_name(s),
            "weather": s["weather"]["label"],
            "timeofday": s["timeofday"]["label"],
            "scene": s["scene"]["label"],
        }
        for s in samples
        if (IMAGES_DIR / sample_name(s)).exists()
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["filepath"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def check() -> bool:
    n_images = len(list(IMAGES_DIR.glob("*.jpg"))) if IMAGES_DIR.exists() else 0
    log.info("samples.json: %s", "present" if SAMPLES_JSON.exists() else "missing")
    log.info("images on disk: %d", n_images)
    log.info("metadata.csv: %s", "present" if METADATA_CSV.exists() else "missing")
    return SAMPLES_JSON.exists() and n_images > 0 and METADATA_CSV.exists()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a BDD100K subset from Hugging Face")
    parser.add_argument(
        "--max-images", type=int, default=MAX_IMAGES_DEFAULT, help="0 means all images"
    )
    parser.add_argument("--check", action="store_true", help="Only report what is on disk")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.check:
        return 0 if check() else 1

    if not SAMPLES_JSON.exists():
        log.info("Downloading samples.json (71 MB) from %s@%s", HF_REPO, HF_REVISION[:8])
        download(["samples.json"])
    samples = sorted(load_samples(SAMPLES_JSON), key=sample_name)
    if args.max_images > 0:
        samples = samples[: args.max_images]

    missing = [s for s in samples if not (IMAGES_DIR / sample_name(s)).exists()]
    log.info("%d images selected, %d to download", len(samples), len(missing))
    if missing:
        download([f"data/{sample_name(s)}" for s in missing])

    rows = write_metadata(samples, METADATA_CSV)
    log.info("Wrote %s with %d rows", METADATA_CSV, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
