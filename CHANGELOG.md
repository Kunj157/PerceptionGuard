# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- CI gate can fail a build: exit codes, step output, no `continue-on-error`, committed baseline, downloadable test set (#29).
- The score is real mAP@0.5 (pycocotools protocol). It was per-image F1, and ground-truth class ids did not match the model (#32).
- Dashboard verdict, heatmap, image count and average used one row or all history instead of the latest run.
- Local regression history stored one timestamp per bucket, so the baseline had one bucket.
- Scenario tagger turned `snowy` and `daytime` into `unknown`.
- Data download used an offline mirror.

### Changed
- Regression rule: a scenario is critical at a 10% relative drop (was an absolute drop of 0.10 mAP).
- Dependencies split into locked `requirements/dashboard.txt`, `gate.txt` and `dev.txt`.
- Docker image: multi-stage, non-root, dashboard only, healthcheck.

### Added
- CI: ruff format check, mypy, coverage threshold, gitleaks, pip-audit, Docker build and health job, Dependabot.
- Streamlit AppTest smoke tests for the dashboard.

## [1.0.0] - 2026-07-25

### Added
- Scenario tagger for BDD100K attribute parsing (weather, scene, time-of-day).
- Coverage analyzer with per-bucket adequate/low/critical flagging.
- Frozen regression test suite with balanced sampling and JSON manifest.
- Eval harness with IoU, AP, and per-scenario mAP computation.
- Regression checker with SQLite metrics DB, baseline comparison, and verdicts.
- CI gate GitHub Actions workflow with PR comments and merge blocking.
- Streamlit dashboard for accuracy trends and coverage heatmap.
- Release workflow triggered on dev → main PR merge.
