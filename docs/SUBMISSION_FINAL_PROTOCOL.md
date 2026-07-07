# Submission Final Protocol (Locked)

Use this exact protocol for final thesis submission and reproducibility.

## Dataset
- Root: `<DATASET_ROOT>`
- Subjects: all 42 videos

## rPPG Evaluation Settings
- `hr_min_bpm = 40.0`
- `hr_max_bpm = 180.0`
- `quality_threshold_db = -3.5`
- `min_patch_coverage = 0.5`
- `min_valid_rois = 1`
- `startup_discard_sec = 6.0`
- `pred_time_shift_sec = -1.1`
- `nearest_gt_max_gap_sec = 0.35`

## Run Command
From repository root:

```powershell
.\replay_eval\run_reproduce_and_verify.ps1 -PythonExe "python"
```

or explicitly:

```powershell
python replay_eval\eval_benchmark42_matched.py --dataset-root "<DATASET_ROOT>" --output-dir "outputs\eval_submission_40_180_yesterday_profile\no_gate" --config no_gate --quality-threshold-db -3.5 --min-patch-coverage 0.5 --min-valid-rois 1 --startup-discard-sec 6.0 --pred-time-shift-sec -1.1 --nearest-gt-max-gap-sec 0.35
python replay_eval\eval_benchmark42_matched.py --dataset-root "<DATASET_ROOT>" --output-dir "outputs\eval_submission_40_180_yesterday_profile\strict_gate" --config strict_gate --quality-threshold-db -3.5 --min-patch-coverage 0.5 --min-valid-rois 1 --startup-discard-sec 6.0 --pred-time-shift-sec -1.1 --nearest-gt-max-gap-sec 0.35
```

## Final Results (Generated 2026-03-29)
- no_gate:
  - mean_subject_mae_bpm: `3.12740420285161`
  - mean_subject_rmse_bpm: `4.019257892226089`
  - windows_with_estimate: `2304`
  - aligned_gt_pairs: `2304`
  - alignment_ratio: `1.0`
  - macro_mean_coverage: `1.0`
- strict_gate:
  - mean_subject_mae_bpm: `2.881239411439174`
  - mean_subject_rmse_bpm: `3.684505548232525`
  - windows_with_estimate: `1689`
  - aligned_gt_pairs: `1689`
  - alignment_ratio: `1.0`
  - macro_mean_coverage: `0.7322545713118014`

## Output Files
- `outputs\eval_submission_40_180_yesterday_profile\no_gate\rplay_pos_eval_summary.json`
- `outputs\eval_submission_40_180_yesterday_profile\strict_gate\rplay_pos_eval_summary.json`
