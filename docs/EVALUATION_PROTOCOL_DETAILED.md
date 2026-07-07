# Evaluation Protocol (Detailed)

## 1. Objective
This protocol evaluates the implemented webcam rPPG system on UBFC-rPPG Dataset 2 (42 videos) and reports accuracy, alignment, coverage, and runtime observability.

## 2. Data Source
- Dataset root: `<DATASET_ROOT>`
- Subject folders: `subject*`
- Required files per subject:
  - `vid.avi`
  - `ground_truth.txt`

## 3. rPPG Processing Configuration
- Window length: `6.0 s`
- Update step: `1.0 s`
- POS segment length: `1.6 s`
- Detrending: smoothness priors, `lambda = 100.0`
- Band-pass filter: `0.75 to 3.0 Hz`
- HR search range in benchmark: configured by evaluator (report value used per run)
- Quality threshold (strict mode): `-3.5 dB`
- Min patch coverage: `0.4`
- Min valid ROIs: `2`

## 4. Timestamp Alignment
For each predicted HR sample:
1. Use prediction timestamp at window end.
2. Apply shift: `pred_time_shift_sec = -1.1`.
3. Interpolate ground-truth HR at shifted timestamp.
4. Reject aligned pair if nearest GT sample gap is greater than `0.35 s`.
5. Keep GT only in `[40, 180] bpm`.

## 5. Modes
### no_gate
- Report all computationally valid windows.
- Do not reject based on SQI threshold.

### strict_gate
- Reject windows below SQI threshold.
- Enforce ROI validity constraints.

## 6. Metrics
Let `N` be number of aligned prediction-reference pairs.
- MAE:
  \[
  MAE = \frac{1}{N}\sum_{i=1}^{N} |\hat{y}_i - y_i|
  \]
- RMSE:
  \[
  RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i)^2}
  \]
- Windows: number of produced estimate windows.
- Aligned: number of windows with valid aligned GT.
- Alignment ratio: `aligned / windows`.
- Coverage (macro): mean per-subject usable estimate ratio.

## 7. Runtime Observability Metrics
When running full replay system (`c4`):
- subject_runs_total
- subject_runs_complete
- effective_fps_proxy_mean
- effective_fps_proxy_p95
- module_queue_backlog_mean
- module_queue_backlog_p95
- module_queue_backlog_max

## 8. Execution Commands
### no_gate
```powershell
python .\replay_eval\eval_benchmark42_matched.py --dataset-root "<DATASET_ROOT>" --output-dir ".\outputs\eval42_no_gate" --config no_gate --quality-threshold-db -3.5 --min-patch-coverage 0.4 --min-valid-rois 2 --startup-discard-sec 0.0 --pred-time-shift-sec -1.1 --nearest-gt-max-gap-sec 0.35
```

### strict_gate
```powershell
python .\replay_eval\eval_benchmark42_matched.py --dataset-root "<DATASET_ROOT>" --output-dir ".\outputs\eval42_strict_gate" --config strict_gate --quality-threshold-db -3.5 --min-patch-coverage 0.4 --min-valid-rois 2 --startup-discard-sec 0.0 --pred-time-shift-sec -1.1 --nearest-gt-max-gap-sec 0.35
```

### full reproducibility scripts
```powershell
powershell -ExecutionPolicy Bypass -File .\replay_eval\run_reproduce_and_verify.ps1
powershell -ExecutionPolicy Bypass -File .\replay_eval\run_system_replay_and_verify.ps1
```

## 9. Output Artifacts
- `outputs\eval42_no_gate\rplay_pos_eval_summary.json`
- `outputs\eval42_strict_gate\rplay_pos_eval_summary.json`
- runtime aggregate summary from system replay script

## 10. Reproducibility Notes
- Use fixed dependency versions from `requirements_exact.txt`.
- Replay runtime statistics can vary slightly with machine load.
- Accuracy metrics are deterministic for the same code, data, and parameters.
