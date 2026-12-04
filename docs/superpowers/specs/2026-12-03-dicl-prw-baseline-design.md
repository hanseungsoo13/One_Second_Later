# DICL PRW Baseline Design

## Intent

Add a reproducible way to train and evaluate the official DICL weakly supervised person-search implementation on this workspace's PRW dataset, alongside the existing CUCPS baseline. Keep the existing OSL source and its current environment usable, and leave a clean boundary for a later DICL+OSL experiment.

## Goals

- Use the upstream DICL implementation and its published PRW configuration as the baseline.
- Provide a dedicated Conda environment for DICL's legacy Python/PyTorch/MMCV/MMDetection stack; do not change the current OSL environment or requirements.
- Configure PRW data, annotation files, checkpoints, logs, and outputs through this repository's scripts/configuration rather than upstream absolute paths.
- Make training and official-protocol PRW evaluation repeatable, with the source revision and run settings recorded.
- Keep OSL runnable from its existing environment and available for a later cross-environment experiment.

## Non-goals

- Change CUCPS, OSL model behavior, or current OSL training/evaluation code.
- Mix DICL and OSL scores into this first baseline run.
- Claim the published DICL number has been reproduced until the configured run completes and its metrics are checked.

## Constraints and evidence

- The target repository is `One_Second_Later`; the branch `feature/dicl-prw-baseline` was created from `main`.
- PRW is available at `/root/dataset/PersonSearch/PRW-v16.04.20`.
- DICL's upstream README specifies Python 3.7, PyTorch 1.10.1, CUDA 11.3 (its install example uses cudatoolkit 11.1), MMCV 1.2.6, and MMDetection 2.4.0. The DICL config trains for 26 epochs. The upstream `main` revision selected for reproducibility is `6da6012ec0101ad02047ca7cba7b3eeb70d21d8c`.
- DICL provides PRW `train_pid.json` and `test_pid.json` in `demo/anno/prw`; the local config can point to these files and the existing `frames/` tree. Its evaluation script hard-codes another machine's PRW path, so the local entry point must make that path configurable while preserving the official scoring procedure. The `TestG50.mat` proposal path is present in the config but is not loaded by the upstream single-GPU detection/evaluation path used by `jobs/prw/test.sh`; probes and gallery ground truth for person-search scoring are read from `query_info.txt` and `frame_test.mat` by `test_results_prw.py`.
- The main OSL repository uses a modern PyTorch environment. DICL and OSL therefore must not import one another in-process; they share dataset/checkpoint paths and can exchange serialized artifacts in a later experiment.
- Preserve the existing untracked `configs/cucps_temporal_prw_e2b.yaml`, `configs/personpath22_trajectory_cumulative_e2b.yaml`, and `docs/superpowers/plans/2026-12-02-trajectory-variant-registry.md`.

## Approaches considered

1. **Pinned upstream DICL checkout plus a local adapter (selected).** Keep upstream code under ignored `external/`, install it into a new `dicl` Conda environment, and add repository-owned PRW preparation/train/evaluate entry points and documentation. This preserves the published implementation while making workspace paths configurable and leaves OSL independent.
2. **Port DICL into the OSL/FlyPose environment.** This would simplify one-command use but requires migrating DICL's legacy custom MMCV/MMDetection operations to the modern stack, increasing compatibility risk and changing the baseline implementation.
3. **Evaluate only the released PRW checkpoint.** This is faster, but it does not fulfill the request to run DICL training as a baseline and the checkpoint is distributed separately from the source.

## Design

- Add a dedicated DICL setup recipe and environment definition, pinned to `6da6012ec0101ad02047ca7cba7b3eeb70d21d8c`. Keep generated data, checkpoints, and run outputs outside tracked source files.
- Add a PRW preparation/validation command that checks the upstream COCO-style train/test annotation JSON, image coverage against the local `frames/` tree, and the `query_info.txt`/`frame_test.mat` evaluation files before training.
- Add a DICL config overlay/local config that retains upstream model, optimizer, clustering, schedule, and evaluation settings while substituting local PRW paths and an explicit output directory.
- Add train/evaluate commands with explicit config, checkpoint, and output paths. Evaluation will expose the PRW root rather than editing DICL's hard-coded path, and will report mAP/Rank-1 plus the DICL protocol and checkpoint.
- Keep integration under `experiments/dicl/` (or equivalent DICL-specific paths) without importing it from `src/osl/` or changing the OSL package dependencies. Later combination can run an OSL prediction/export command in the OSL environment and consume its saved prior from a separate DICL-side adapter.
- Document the two environment activation/run commands, expected upstream download/setup steps, data preparation, training, evaluation, and how to run OSL separately.

## Acceptance criteria

- A fresh DICL environment can import the pinned DICL/MMCV/MMDetection stack, build the DICL model (including its required compiled operators), and load a PRW batch without modifying the OSL environment.
- The PRW validation command rejects missing/inconsistent annotation and image inputs with a clear error.
- A short smoke run can build the DICL model, load PRW training data, and save a checkpoint; the full published 26-epoch run remains available as the default.
- Evaluation accepts a checkpoint and PRW root without changing upstream absolute paths, runs on a small validation slice as a smoke check, and writes machine-readable metrics and logs under a unique run directory. The full PRW test evaluation uses the same official query/gallery construction and scoring code.
- Existing OSL commands and requirements remain unchanged; OSL checkpoint paths remain usable from its current environment.

## Builder decisions

- I will use a pinned clone rather than a Git submodule to match this repository's existing external-code workflow.
- I will preserve upstream DICL training/model settings and limit local changes to path handling, input preparation, and run orchestration.
- A later DICL+OSL fusion design will be a separate change; this work will establish file-based interoperability without changing model behavior.
