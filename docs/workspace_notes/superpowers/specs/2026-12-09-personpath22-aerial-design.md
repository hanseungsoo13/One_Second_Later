# PersonPath22 aerial-view one-second pairs

## Intent

Create a PersonPath22 aerial-view training dataset parallel to `PersonPath22_ground_view`, for the existing One_Second_Later loaders and E2-A/B/C configurations.

## Scope and choices

- Review the existing sample frame for each of the 138 videos with an available video that is not in the 68-video ground-view list. Include only videos that are clearly aerial-view; record excluded and uncertain IDs in the screening manifest.
- For included videos, retain the ground-view builder's rules: amodal boxes; person identity continuity; nearest later annotation within 100 ms of one second; discard pairs crossing the chronological 80:20 split; extract only referenced frames.
- Write a self-contained `PersonPath22_aerial_view` directory with sequence JSONL files, images, a screening manifest, `summary.json`, README and E2-A/B/C configs pointing to separate aerial outputs.
- Do not run training.

## Alternatives considered

- Treat all 138 remaining videos as aerial: faster, but the remainder has not been verified and may contain ground or mixed views.
- Review one sample frame per remaining video and include only clear aerial views: chosen to limit viewpoint contamination while following the existing ground-view selection procedure.

## Acceptance

The final report will state the number of reviewed, included, excluded and uncertain videos, plus train/validation pairs and extracted images; check image references and pair timing; and report that training was not run.
