# DICL PRW Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable official DICL training and PRW person-search evaluation in a dedicated Conda environment while preserving the existing OSL environment for later cross-environment experiments.

**Architecture:** Pin upstream DICL under ignored `external/`, install its legacy stack in a separate `dicl` environment, and keep local orchestration/configuration under `scripts/dicl/` and `configs/dicl/`. A small maintained patch will make upstream PRW evaluation accept the local dataset root; OSL remains independently runnable and will exchange files with DICL only in a later change.

**Tech Stack:** Conda, Python 3.7, PyTorch 1.10.1/CUDA 11.1-compatible runtime, MMCV 1.2.6 with compiled ops, MMDetection 2.4.0, existing PRW MAT annotations, Bash/Python.

**Spec:** `docs/superpowers/specs/2026-12-03-dicl-prw-baseline-design.md`

## Global Constraints

- Upstream revision: `6da6012ec0101ad02047ca7cba7b3eeb70d21d8c`.
- Do not change the OSL environment, `requirements.txt`, or existing `src/osl/` behavior.
- Preserve upstream DICL model, optimizer, clustering, schedule, and official PRW scoring logic.
- PRW root defaults to `/root/dataset/PersonSearch/PRW-v16.04.20`; accept an override.
- Put model checkpoints, logs, annotation cache, and result files in a unique ignored output directory.
- Do not stage or overwrite the pre-existing untracked CUCPS/trajectory files or plan.

## Review Focus

- **Paths with spaces or relative roots:** resolve to absolute paths once and pass them to MMDetection; test `PRW root` override and reject absent frames/metadata.
- **DICL annotation drift:** validate annotation image names and image files before training; test a missing image and empty annotation file.
- **Upstream evaluator protocol:** preserve official query/gallery construction, detector threshold, and mAP/Rank-1 computation; test local-root evaluation adapter on a small fixture.
- **Legacy environment operator mismatch:** verify compiled DeformRoIPool and other model ops, model build, and one PRW batch before allowing the full run.
- **OSL isolation:** assert DICL setup never modifies OSL requirements/configuration and leave OSL commands in its current environment.

---

### Task 1: DICL checkout and isolated environment

**Files:**
- Create: `scripts/dicl/setup.sh`
- Create: `environment-dicl.yml` (or a pinned installation specification under `scripts/dicl/`)
- Test: `tests/test_dicl_setup.py`

**Interfaces:**
- Setup consumes optional `DICL_ROOT` and `CONDA_ENV_NAME`; defaults are `<repo>/external/DICL` and `dicl`.
- Setup checks out exact upstream revision `6da6012ec0101ad02047ca7cba7b3eeb70d21d8c`, builds MMCV ops, and installs MMDetection and DICL without touching `flypose`.

- [ ] Step 1: Write tests for the pinned revision/default paths and fail-fast behavior when Conda or the upstream checkout is missing.
- [ ] Step 2: Run `python -m unittest discover -s tests -p test_dicl_setup.py`; expected: the new interface checks fail before implementation.
- [ ] Step 3: Add the idempotent setup script/environment specification and ignore only DICL checkout and DICL run outputs.
- [ ] Step 4: Run `python -m unittest discover -s tests -p test_dicl_setup.py` and `bash -n scripts/dicl/setup.sh`; expected: PASS.
- [ ] Step 5: Create the `dicl` environment and verify Python, PyTorch/CUDA, `mmcv`, `mmdet`, Faiss, and compiled DeformRoIPool imports. Record exact installed versions.

### Task 2: PRW validation and path configuration

**Files:**
- Create: `configs/dicl/prw.yaml`
- Create: `scripts/dicl/prepare_prw.py`
- Create: `scripts/dicl/config.py`
- Test: `tests/test_dicl_prw.py`

**Interfaces:**
- `validate_prw(root: Path, dicl_root: Path) -> dict[str, int]` checks `frames/`, `annotations/`, `frame_test.mat`, `query_info.txt`, upstream PRW JSON files, and that referenced frames exist.
- `build_cfg_overrides(root: Path, dicl_root: Path, output: Path) -> list[str]` returns MMDetection `--cfg-options` for train/train-cluster/test paths and `work_dir`.
- `prepare_prw.py --prw-root ... --dicl-root ...` prints JSON counts and exits nonzero on invalid input.

- [ ] Step 1: Add tests for valid root, missing metadata, empty JSON, missing referenced frames, and absolute path overrides.
- [ ] Step 2: Run `python -m unittest discover -s tests -p test_dicl_prw.py`; expected: the validation/config helper tests fail before implementation.
- [ ] Step 3: Implement the config loader and PRW validator using upstream `demo/anno/prw/{train,test}_pid.json` without copying files into the dataset.
- [ ] Step 4: Run `python -m unittest discover -s tests -p test_dicl_prw.py`; expected: PASS and valid local PRW reports counts.

### Task 3: Train, checkpoint, and official PRW evaluation

**Files:**
- Create: `scripts/dicl/run.py`
- Create: `scripts/dicl/patches/prw-root.patch`
- Create: `scripts/dicl/evaluate_prw.py`
- Test: `tests/test_dicl_evaluator.py`

**Interfaces:**
- `run.py train --config configs/dicl/prw.yaml [--epochs N] [--output-dir PATH]` validates data, records source/config/environment metadata, and invokes upstream `tools/train.py` in the `dicl` environment. Default is the upstream 26 epochs; `--epochs` is an explicit smoke-run override only.
- `run.py evaluate --checkpoint PATH [--prw-root PATH] [--output-dir PATH]` invokes upstream detection and the patched local-root search evaluator.
- Evaluation writes `metrics.json` with checkpoint, DICL revision, protocol, mAP, Rank-1, Rank-5, and Rank-10.

- [ ] Step 1: Add fixture-based evaluator tests for query parsing, same-image exclusion, camera setting, and metric output.
- [ ] Step 2: Run `python -m unittest discover -s tests -p test_dicl_evaluator.py`; expected: evaluator contract tests fail before implementation.
- [ ] Step 3: Implement argument-driven DICL train/evaluate wrappers and a minimal maintained patch that replaces the upstream hard-coded PRW root with a CLI argument, without changing scoring math.
- [ ] Step 4: Run `python -m unittest discover -s tests -p 'test_dicl_*.py'`; expected: PASS.
- [ ] Step 5: In the new environment, build model/load one PRW train batch and run a short epoch smoke checkpoint plus a small evaluation smoke; expected: checkpoint and machine-readable metrics exist.
- [ ] Step 6: Recheck GPU availability, then launch the configured full 26-epoch PRW run in a persistent tmux session, with command, GPU, log path, and output path recorded.
- [ ] Step 7: Evaluate the selected full-run checkpoint with full official PRW evaluation and record mAP/Rank-1/Rank-5/Rank-10.

### Task 4: User-facing workflow and OSL continuity

**Files:**
- Modify: `README.md`
- Create: `docs/experiments/dicl-prw-baseline.md`

**Interfaces:**
- Document setup, PRW validation, smoke run, full training, checkpoint evaluation, and running OSL under its existing FlyPose environment.
- Document that OSL/DICL fusion is future work and define a file-based boundary (serialized prior/artifact), without changing OSL code.

- [ ] Step 1: Add concrete commands and output expectations based on the implemented CLI.
- [ ] Step 2: Check README commands against `--help` output and existing OSL command paths; expected: all documented paths exist and both workflows select their own Conda environment.
- [ ] Step 3: Inspect final diff and verify existing untracked CUCPS/trajectory files remain untouched.
