# Modular Webcam-Based Architecture for Multi-Parameter Sensing

A single-camera workstation sensing system that estimates **heart rate** (remote
photoplethysmography, POS), **posture**, **gaze / on-screen attention**,
**blink rate**, and **viewing distance** from an ordinary webcam — wrapped in a
modular, observable runtime with a live dashboard.

The project pairs published algorithm families (POS rPPG, EAR blink logic,
classical + iris gaze) with a custom concurrent runtime (worker pipeline,
in-process pub/sub bus, policy controller, lifecycle manager, adaptation engine,
metrics export, Tkinter UI). See [`CODE_SOURCE_PROVENANCE.md`](CODE_SOURCE_PROVENANCE.md)
for the full component → source → status mapping.

## Research context

Developed as a thesis project in the **Information Systems and AI in Marketing**
research group (Prof. Dr. Mario Nadj), Faculty of Computer Science,
**University of Duisburg-Essen**. It is featured as a research project on the
group's *AI in Human Physiology* page:

**https://ai.ris.uni-due.de/research/ai-in-human-physiology/**

> Modular Webcam-Based Architecture for Multi-Parameter Sensing — a
> webcam-based sensing system able to support the well-being of desk workers.
> The system simultaneously measures posture, gaze, and blink rate, alongside
> heart rate via remote photoplethysmography (rPPG). Prolonged desk work and
> visual strain contribute to musculoskeletal complaints and reduced
> well-being; the findings demonstrate the potential of webcam-based
> workstation sensing and serve as a blueprint for future work.

## Architecture

```
capture ──frames──▶ feature_extractor ──landmarks──▶ ┌── rppg_pos_module ──▶ rppg_estimates ─┐
   (webcam)          (MediaPipe FaceMesh,             │                                        │
                      head pose, ROIs, gaze)          └── behavior_module ──▶ behavior_estimates ─┤
                                                                                                 ▼
   policy_controller / lifecycle_manager  ◀── capture_quality / worker_health        adaptation_engine
             (gating, degraded modes)                                                (prompts, feedback) ──▶ UI
```

Every module runs on its own worker thread and communicates only through a
bounded, drop-oldest pub/sub bus (`webcam_sensing/transport/`). A runtime monitor
samples per-module latency, queue backlog, and bus drop counts and exports them
to CSV/JSONL for observability.

## Requirements

- **Python 3.11**
- Exact pinned dependencies in [`requirements_exact.txt`](requirements_exact.txt)
  (numpy 2.1.3, scipy 1.16.2, opencv-python 4.12.0.88, mediapipe 0.10.14,
  pillow 12.2.0) — these versions are load-bearing for reproducibility.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate     Linux/Mac:  source .venv/bin/activate
pip install -r requirements_exact.txt
```

## Running

From the `project/` directory:

```bash
# Live dashboard on the default webcam
python -m webcam_sensing.app --workload-config c4

# Headless run against a video file (deterministic replay), export metrics
python -m webcam_sensing.app --workload-config c4 --no-ui \
    --source path/to/video.avi --metrics-output-dir outputs/metrics
```

Useful flags: `--frame-width/--frame-height` (capture resolution, default
1280×720), `--min-quality-db` (rPPG quality gate), `--gaze-method`
(`ince_kim_2011` | `mediapipe_iris`), `--verbose-stream-logs`.
Run `python -m webcam_sensing.app --help` for the full list.

> **Note on live heart rate:** rPPG needs even, frontal lighting. In dim light
> the pulse signal is weak and the quality gate may suppress the reading —
> face a window or lamp and hold still for ~15 s for a stable estimate.

## Evaluation & reproducibility

The rPPG accuracy is benchmarked on the **UBFC-rPPG (Dataset 2, 42 videos)**.
The evaluation harness and locked expected outputs live in
[`replay_eval/`](replay_eval/) and [`expected_outputs/`](expected_outputs/):

```bash
# Requires the UBFC-rPPG dataset locally
powershell -File replay_eval/run_reproduce_and_verify.ps1 -DatasetRoot <UBFC_ROOT>
```

`replay_eval/verify_repro_results.py` compares a fresh run against
`expected_outputs/*.json` (integers exact, floats to 1e-9) and prints
`REPRODUCIBILITY CHECK: PASSED`. Headline accuracy: **mean subject MAE ≈ 3.13
bpm** (no-gate) / **2.88 bpm** (strict gate).

Recorded runtime and gate-sweep reports are under `outputs/` (dated folders).
Live per-run metrics are written to `outputs/metrics/` (git-ignored).

## Repository layout

```
project/webcam_sensing/   # the runtime package (capture, features, rppg, behavior,
                          #   transport, policy, lifecycle, adaptation, system, ui)
project/main.py           # thin entry point
docs/                     # evaluation protocol + manual evaluation guides
replay_eval/              # benchmark + reproducibility scripts
expected_outputs/         # locked evaluation summaries (1e-9 tolerance)
requirements_exact.txt    # pinned dependency versions
CODE_SOURCE_PROVENANCE.md # source/attribution of each component
```
