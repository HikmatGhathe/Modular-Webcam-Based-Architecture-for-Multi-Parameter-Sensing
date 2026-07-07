$ErrorActionPreference = "Stop"

# Repo root is derived from this script's location so the script works from
# any checkout; override $py/$dataset via environment variables if needed.
$root = Split-Path -Parent $PSScriptRoot
$dataset = if ($env:UBFC_DATASET_ROOT) { $env:UBFC_DATASET_ROOT } else { "C:\Users\hekma\Desktop\dataset\dataset2111" }
$py = if ($env:WEBCAM_SENSING_PYTHON) { $env:WEBCAM_SENSING_PYTHON } elseif (Test-Path "$root\.venv\Scripts\python.exe") { "$root\.venv\Scripts\python.exe" } else { "python" }
$env:PYTHONPATH = "$root\project"
$out = "$root\outputs\runtime_eval42_submit_20260404"

if ($py -ne "python" -and !(Test-Path $py)) { throw "Python not found: $py" }
if (!(Test-Path $dataset)) { throw "Dataset folder not found: $dataset" }
if (!(Test-Path $out)) { New-Item -ItemType Directory -Path $out | Out-Null }

$subjects = Get-ChildItem $dataset -Directory |
  Where-Object { $_.Name -match '^subject\d+$' } |
  Sort-Object { [int]($_.Name -replace 'subject','') }

if ($subjects.Count -eq 0) { throw "No subject folders found under: $dataset" }

$idx = 0
foreach ($s in $subjects) {
  $idx++
  $src = Join-Path $s.FullName 'vid.avi'
  if (!(Test-Path $src)) {
    Write-Warning "[$idx/$($subjects.Count)] missing video: $src"
    continue
  }

  $subOut = Join-Path $out $s.Name
  if (!(Test-Path $subOut)) { New-Item -ItemType Directory -Path $subOut | Out-Null }

  Write-Host "[$idx/$($subjects.Count)] $($s.Name)"
  & $py -m webcam_sensing.app `
    --workload-config c4 `
    --no-ui `
    --source $src `
    --max-runtime-sec 75 `
    --min-quality-db -3.5 `
    --metrics-output-dir $subOut
}

Write-Host "Done. Outputs in: $out"
