# Manual Evaluation Guide

This guide describes how an independent examiner can reproduce the benchmark evaluation with the locked protocol.

## 1) Prerequisites
1. Python 3.11 (or compatible runtime used by the project).
2. Installed dependencies from `requirements_exact.txt`.
3. Local copy of the project pack.
4. Local copy of UBFC-rPPG Dataset 2 (42 subject folders).

## 2) Define Paths
Use the following placeholders in commands:

- `<REPO_ROOT>` = root directory of this component pack.
- `<DATASET_ROOT>` = directory that contains `subject1 ... subject49` folders used in the 42-video evaluation set.

Example format only:

- `<REPO_ROOT>`: `D:\path\to\webcam_sensing_component_pack_20260325_121200`
- `<DATASET_ROOT>`: `D:\path\to\dataset2111`

## 3) Open Terminal in Repository Root
In PowerShell:

```powershell
cd "<REPO_ROOT>"
```

## 4) Set Python Import Path
In PowerShell:

```powershell
$env:PYTHONPATH="project"
```

## 5) Run No-Gate Benchmark

```powershell
python replay_eval\eval_benchmark42_matched.py `
  --dataset-root "<DATASET_ROOT>" `
  --output-dir "outputs\eval_manual_40_180\no_gate" `
  --config no_gate `
  --quality-threshold-db -3.5 `
  --min-patch-coverage 0.5 `
  --min-valid-rois 1 `
  --startup-discard-sec 6.0 `
  --pred-time-shift-sec -1.1 `
  --nearest-gt-max-gap-sec 0.35
```

## 6) Run Strict-Gate Benchmark

```powershell
python replay_eval\eval_benchmark42_matched.py `
  --dataset-root "<DATASET_ROOT>" `
  --output-dir "outputs\eval_manual_40_180\strict_gate" `
  --config strict_gate `
  --quality-threshold-db -3.5 `
  --min-patch-coverage 0.5 `
  --min-valid-rois 1 `
  --startup-discard-sec 6.0 `
  --pred-time-shift-sec -1.1 `
  --nearest-gt-max-gap-sec 0.35
```

## 7) Verify Reproducibility Against Expected Snapshot

```powershell
python replay_eval\verify_repro_results.py `
  --actual-dir "outputs\eval_manual_40_180" `
  --expected-dir "expected_outputs"
```

Expected terminal output:

`REPRODUCIBILITY CHECK: PASSED`

## 8) Locate Result Files

- `outputs\eval_manual_40_180\no_gate\rplay_pos_eval_summary.json`
- `outputs\eval_manual_40_180\strict_gate\rplay_pos_eval_summary.json`

Primary reported fields:

- `mean_subject_mae_bpm`
- `mean_subject_rmse_bpm`
- `windows_with_estimate`
- `aligned_gt_pairs`
- `alignment_ratio`
- `macro_mean_coverage`

## 9) One-Command Reproduction Option

```powershell
.\replay_eval\run_reproduce_and_verify.ps1 -PythonExe "python" -DatasetRoot "<DATASET_ROOT>"
```

This command executes no-gate and strict-gate runs with the same locked protocol and then runs the verification step.
