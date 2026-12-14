# PerceptionGuard

Scenario-level regression gate for an object detection model. Every pull request into `dev`
runs YOLOv8n on a fixed BDD100K test set, computes mAP@0.5 per driving scenario
(weather / scene / time of day) and fails the build when any scenario drops 10% or more
below a committed baseline.

## What it does

| Part | File | What it does |
|---|---|---|
| Gate test set | `ci/gate_set.json` | 350 image names: 25 images for each of the 14 scenarios that have at least 200 images in the mirror. Pins a revision of the public `dgural/bdd100k` mirror on Hugging Face. |
| Baseline | `ci/baseline.json` | mAP@0.5 per scenario, plus the metric name, the gate set hash and the model hash. |
| Gate runner | `ci/run_gate.py` | Downloads the gate set, runs inference, scores each scenario, compares with the baseline. |
| Decision rule | `src/gate.py` | Relative drop per scenario, verdicts, exit codes. |
| Metric | `src/eval_harness.py` | COCO-style mAP@0.5, checked against pycocotools. |
| Inference | `src/inference.py` | YOLOv8n (PyTorch, CPU) through `ultralytics`. Weights from a fixed URL, SHA-256 checked. |
| Local pipeline | `scripts/run_pipeline.py` | Coverage table, test suite, inference and history in `data/metrics.db` on locally downloaded data. |
| Dashboard | `src/app.py` | Streamlit app that reads `data/metrics.db` and `data/coverage.csv`. |

## The gate rule

For every scenario in the baseline:

```
relative_drop = (baseline - current) / max(baseline, 0.05)
```

- `relative_drop >= 0.10`: **critical**. The job fails (exit code 1).
- `relative_drop >= 0.05`: warning. The job passes and the PR comment shows it.
- A scenario in the baseline but missing from the run, missing data, or a baseline made for another
  metric, gate set or model: error. The job fails (exit code 2).

The `0.05` floor keeps the ratio stable for scenarios with a score close to zero.

The baseline is a file in the repository. It changes only when someone runs
`python ci/run_gate.py --update-baseline` and commits the result in a reviewed PR.
A regressed run can not become the next baseline by itself.

The gate writes `overall=<pass|warning|critical|error>` to `$GITHUB_OUTPUT`, a table to the job
summary, one PR comment that it updates on each push, and a `gate-result` artifact.

Proof run on the mAP@0.5 baseline: a commit that halved the inference image size failed the gate
with drops of 32% to 68% in all 14 scenarios
([run](https://github.com/Kunj157/PerceptionGuard/actions/runs/49306177230)). The revert commit
after it is the next gate run on the same PR. On an unchanged model, CI reproduces the
committed baseline with 0.0% drift in every scenario.

## The metric

mAP@0.5 per scenario, the same protocol as pycocotools at one IoU threshold:

1. Per image and class: sort detections by confidence, keep the top 100.
2. Greedy matching: a detection is a true positive if its best unmatched ground-truth box has IoU >= 0.5.
3. Pool the detections of all images of the scenario and build the precision/recall curve.
4. Sample the interpolated precision at 101 recall points. AP is their mean.
5. mAP is the mean AP over the classes that have ground truth in the scenario.

Classes: the 8 COCO classes that also exist in BDD100K (person, bicycle, car, motorcycle, bus,
train, truck, traffic light). BDD `pedestrian` and `rider` both count as COCO `person`.
BDD `traffic sign` has no COCO class and is not evaluated. Inference keeps boxes down to
confidence 0.001.

`tests/test_eval_harness.py` compares the result with `pycocotools.COCOeval` on random data.
On the real gate set the two agree to 1e-16 for every scenario.

Current baseline: mAP@0.5 from 0.150 (clear / highway / night) to 0.426
(partly cloudy / city street / day). These are zero-shot numbers of a COCO model on BDD100K.

## Data and licence

BDD100K images and labels are not in this repository. CI and the scripts download them at run
time from the public Hugging Face mirror `dgural/bdd100k` at a pinned revision. The BDD100K
dataset has its own licence, separate from the BSD licence of its code; check it before any use
beyond research. Do not commit images or labels. Only image names and derived scores are
committed.

## Getting started

Python 3.11. Dependencies are locked with hashes in `requirements/` (see `requirements/README.md`).

```bash
git clone git@github.com:Kunj157/PerceptionGuard.git
cd PerceptionGuard
python -m venv .venv && source .venv/bin/activate

# tests, lint, type checks (no torch needed)
pip install --require-hashes -r requirements/dev.txt
pytest
ruff check . && ruff format --check . && mypy

# run the gate locally (CPU torch, about 3 minutes)
pip install --require-hashes -r requirements/gate.txt
python ci/run_gate.py

# local pipeline and dashboard
python scripts/download_data.py --max-images 1500
python scripts/run_pipeline.py
streamlit run src/app.py
```

### Docker (dashboard only)

```bash
docker build -t perceptionguard .
docker run -p 8501:8501 -v "$PWD/data:/app/data:ro" perceptionguard
```

The image contains the dashboard and its dependencies only. It runs as a non-root user and has a
healthcheck on `/_stcore/health`.

## CI

| Workflow | Job | Checks |
|---|---|---|
| `ci.yml` | lint | `ruff check` (incl. bugbear and bandit rules), `ruff format --check`, `mypy` |
| | test | `pytest` with coverage, fails under 80% |
| | security | gitleaks on the full git history, pip-audit on the three lock files |
| | docker | builds the image, checks the user is not root, waits for `healthy` |
| `ci-gate.yml` | eval-and-check | the scenario regression gate |

Dependabot proposes weekly updates for pip and GitHub Actions once `.github/dependabot.yml` is on
`main` (Dependabot reads its config from the default branch).

## Limits

- The gate uses 25 images per scenario. That is enough to catch large regressions, not small ones.
- Only 14 scenarios are gated. Rare scenarios (fog, tunnel, parking lot) have too few images in the
  mirror.
- The model is the stock COCO YOLOv8n. There is no training, ONNX export or OpenVINO in the code.
- pip-audit can not check the CPU builds of torch and torchvision (they are not on PyPI).

## Development workflow

See `AGENTS.md`. Open an issue, branch from `dev`, open a PR into `dev`. Merge only with green CI.
`main` is for releases.

## License

MIT License for the code. See [LICENSE](LICENSE). BDD100K has its own licence (see above).
