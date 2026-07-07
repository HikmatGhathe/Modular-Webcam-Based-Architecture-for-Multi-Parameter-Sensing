# Evaluation Run Report (2026-04-03)

Evaluation was executed in this folder:
- `C:\Users\hekma\Desktop\webcam_sensing_component_pack_20260325_121200`

Protocol used:
- `quality_threshold_db = -3.5`
- `min_patch_coverage = 0.5`
- `min_valid_rois = 1`
- `startup_discard_sec = 6.0`
- `pred_time_shift_sec = -1.1`
- `nearest_gt_max_gap_sec = 0.35`

Results on 42 videos (UBFC-rPPG Dataset 2):

## no_gate
- `mean_subject_mae_bpm = 3.1274`
- `mean_subject_rmse_bpm = 4.0193`
- `windows_with_estimate = 2304`
- `aligned_gt_pairs = 2304`
- `alignment_ratio = 1.0`
- `macro_mean_coverage = 1.0`

## strict_gate
- `mean_subject_mae_bpm = 2.8812`
- `mean_subject_rmse_bpm = 3.6845`
- `windows_with_estimate = 1689`
- `aligned_gt_pairs = 1689`
- `alignment_ratio = 1.0`
- `macro_mean_coverage = 0.7323`

Output files:
- `outputs\eval_protocol_same_submit_20260403\no_gate\rplay_pos_eval_summary.json`
- `outputs\eval_protocol_same_submit_20260403\strict_gate\rplay_pos_eval_summary.json`
