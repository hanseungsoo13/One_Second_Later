# PersonPath22 Aerial Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a PersonPath22 aerial-view one-second-pair dataset compatible with the existing One_Second_Later loader.

**Architecture:** Review the 138 available videos not in the ground-view manifest using their existing preview frames. Store explicit verdicts and include only clearly aerial videos in a parallel dataset folder built with the ground-view annotation and split rules.

**Tech Stack:** Python, CSV/JSONL, OpenCV, existing PersonPath22 annotations and One_Second_Later YAML configs.

**Spec:** `docs/superpowers/specs/2026-12-09-personpath22-aerial-design.md`

## Global Constraints

- Review the sample frame for each of the 138 videos with available video outside the 68-video ground-view list.
- Include only clearly aerial-view videos; retain excluded and uncertain IDs in the screening manifest.
- Use amodal boxes and same-identity targets nearest one second later within 100 ms.
- Discard pairs crossing the chronological 80:20 split; extract only frames referenced by retained pairs.
- Do not run training.

## Review Focus

- Missing source videos or annotations: exclude and record the reason.
- Mixed/ambiguous viewpoints in a preview: mark uncertain and exclude from the dataset.
- Sparse annotation tracks or clips shorter than one second: allow zero-pair sequences to be excluded from training config and report them.
- Extracted frame decode or size mismatch: fail the build rather than emit broken paths.
- Absolute source paths: document that moving the dataset requires updating paths.

---

### Task 1: Screen remaining video previews

**Files:**
- Create: `PersonPath22_analysis/aerial_view_screening.csv`
- Read: `PersonPath22_analysis/video_annotation_manifest.csv`
- Read: `PersonPath22_analysis/ground_view_candidates.csv`
- Read: `PersonPath22_analysis/samples/*.jpg`

**Interfaces:**
- Produces one row for each valid non-ground video with `video_id`, source paths, `verdict` (`aerial`, `ground`, `uncertain`), and brief reason.

- [x] Review each remaining sample image; do not infer aerial status solely from absence in the ground-view list.
- [x] Verify the manifest contains 138 reviewed videos and only `aerial` rows are eligible for building.

### Task 2: Build the aerial pair dataset and configs

**Files:**
- Create: `PersonPath22_aerial_view/build_dataset.py`
- Create: `PersonPath22_aerial_view/README.md`
- Create: `PersonPath22_aerial_view/summary.json`
- Create: `PersonPath22_aerial_view/{e2a,e2b,e2c}_aerial_view.yaml`
- Create: `PersonPath22_aerial_view/<sequence>/{train,val}.jsonl`
- Create: `PersonPath22_aerial_view/<sequence>/images/*.jpg`

**Interfaces:**
- Builder reads `PersonPath22_analysis/aerial_view_screening.csv`, joins only `aerial` rows to the source video manifest, and emits ground-view-compatible JSONL records.
- YAML files use `PersonPath22_aerial_view` as data root and distinct `outputs/personpath22-aerial-view-<model>` destinations.

- [x] Build pairs with the exact rule and split boundary used by `PersonPath22_ground_view/build_dataset.py`.
- [x] Write summary totals for video verdicts, train/validation pairs, boundary exclusions and extracted images.
- [x] Document source paths, split leakage caveat, commands and that training was not run.

### Task 3: Check generated artifact integrity

**Files:**
- Read: all generated JSONL, JPEGs and `summary.json`

- [x] Confirm every JSONL image path exists, all pair time deltas are within 0.900–1.100 seconds, and no sequence uses an unreviewed/non-aerial ID.
- [x] Confirm summary totals match the generated JSONL and image files.
- [x] Report screened/included/excluded/uncertain video counts and training/validation/image totals; do not start training.
