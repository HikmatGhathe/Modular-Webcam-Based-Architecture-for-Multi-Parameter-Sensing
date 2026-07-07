# Runtime Test Report (2026-04-04)

Folder tested:
- `C:\Users\hekma\Desktop\webcam_sensing_component_pack_20260325_121200`

Command executed:
- `.venv\Scripts\python.exe -m webcam_sensing.app --workload-config c4 --no-ui --source C:\Users\hekma\Desktop\dataset\dataset2111\subject1\vid.avi --max-runtime-sec 70 --min-quality-db -3.5 --metrics-output-dir .\outputs\runtime_test_submit_20260404\subject1`

Result:
- Runtime started and stopped cleanly (`Exit code 0`).

Key runtime metrics (`module_metrics.csv`):
- `capture_service`: processed `1541`, skipped `2924`, avg_latency_ms `1.2017`
- `feature_extractor`: processed `13`, avg_latency_ms `146.7787`
- `rppg_pos_module`: processed `1753`, skipped `13`, avg_latency_ms `38.7995`
- `policy_controller`: processed `3001`, avg_latency_ms `0.0423`
- `runtime_monitor`: processed `34`
- all reported queue backlogs are `0.0`

Key bus metrics (`bus_metrics.csv`):
- `frames`: published `1541`, dropped `4264`
- `landmarks`: published `13`, dropped `0`
- `rppg_estimates`: published `2`, dropped `0`
- `behavior_estimates`: published `2`, dropped `0`
- `monitor`: published `34`, dropped `0`

Generated files:
- `outputs\runtime_test_submit_20260404\subject1\module_metrics.csv`
- `outputs\runtime_test_submit_20260404\subject1\bus_metrics.csv`
- `outputs\runtime_test_submit_20260404\subject1\monitor_snapshots.jsonl`
