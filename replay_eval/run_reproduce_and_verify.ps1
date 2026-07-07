param(
    [string]$PythonExe = "python",
    [string]$DatasetRoot = "<DATASET_ROOT>",
    [string]$OutDir = "outputs\eval_submission_40_180_yesterday_profile"
)

$ErrorActionPreference = "Stop"

if ($DatasetRoot -eq "<DATASET_ROOT>") {
    throw 'Please set -DatasetRoot to the UBFC-rPPG dataset root path.'
}

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$projectRoot = Join-Path $repoRoot "project"
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$projectRoot;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = "$projectRoot"
}

$noGateDir = Join-Path $OutDir "no_gate"
$strictDir = Join-Path $OutDir "strict_gate"

& $PythonExe "replay_eval\eval_benchmark42_matched.py" `
    --dataset-root $DatasetRoot `
    --output-dir $noGateDir `
    --config no_gate `
    --quality-threshold-db -3.5 `
    --min-patch-coverage 0.5 `
    --min-valid-rois 1 `
    --startup-discard-sec 6.0 `
    --pred-time-shift-sec -1.1 `
    --nearest-gt-max-gap-sec 0.35

& $PythonExe "replay_eval\eval_benchmark42_matched.py" `
    --dataset-root $DatasetRoot `
    --output-dir $strictDir `
    --config strict_gate `
    --quality-threshold-db -3.5 `
    --min-patch-coverage 0.5 `
    --min-valid-rois 1 `
    --startup-discard-sec 6.0 `
    --pred-time-shift-sec -1.1 `
    --nearest-gt-max-gap-sec 0.35

& $PythonExe "replay_eval\verify_repro_results.py" --actual-dir $OutDir
