# Code Source Provenance

## Purpose
This document explains the source of the code in this project. It distinguishes between:
- exact use of external libraries or methods,
- adapted implementations based on published methods,
- custom project-specific engineering code.

## Summary
The project is not copied from one single repository. It is a custom integration project that combines:
- published algorithm families (rPPG POS, EAR blink logic, classical gaze ideas),
- standard libraries (MediaPipe, OpenCV, SciPy, NumPy),
- custom runtime architecture (worker pipeline, pub/sub bus, policy, lifecycle, adaptation, UI, observability).

## Source Mapping (Component -> Source -> Status)
| Component | Main Source | Status | Code Files |
|---|---|---|---|
| Face landmarks and iris landmarks | MediaPipe Face Mesh docs: https://github.com/google/mediapipe/wiki/MediaPipe-Face-Mesh | Exact library use | `webcam_sensing/features/service.py` |
| Head pose (yaw, pitch, roll) | OpenCV `solvePnP`: https://docs.opencv.org/3.4/d5/d1f/calib3d_solvePnP.html | Exact library method | `webcam_sensing/features/service.py` |
| Classical gaze tracker path | Ince and Kim (2011), DOI: https://doi.org/10.1186/1687-6180-2011-40 | Adapted | `webcam_sensing/features/service.py` |
| rPPG POS projection pipeline | Wang et al. (2017), DOI: https://doi.org/10.1109/TBME.2016.2609282 | Adapted implementation of POS family | `webcam_sensing/rppg/modules.py` |
| rPPG detrending | Tarvainen et al. (2002), DOI: https://doi.org/10.1109/10.979357 | Adapted method family | `webcam_sensing/rppg/modules.py` |
| rPPG filtering and spectral estimation | SciPy signal APIs (`butter`, `filtfilt`, `periodogram`) | Exact library use | `webcam_sensing/rppg/modules.py` |
| Facial skin ROI design (forehead + cheeks) | Landmark-guided ROI concept in recent rPPG literature (example: https://doi.org/10.3390/bioengineering10020243) | Adapted | `webcam_sensing/features/service.py`, `webcam_sensing/rppg/modules.py` |
| Blink detection (EAR family) | Soukupova and Cech (2016): https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-TR-2016-05.pdf | Adapted with project-specific personalization/hysteresis | `webcam_sensing/behavior/modules.py` |
| Posture decision rules (baseline + persistence) | Lee et al. (2024), DOI: https://doi.org/10.3390/app14199075 | Exact rule structure, adapted signal variable | `webcam_sensing/behavior/modules.py`, `webcam_sensing/config.py` |

## What Is Custom In This Project
The following are custom project code (not direct paper/library implementations):
- worker-thread runtime and stop-control model,
- in-process pub/sub bus and queue policy layer,
- policy controller and lifecycle manager,
- adaptation engine and prompt scheduler,
- monitoring and metrics export,
- diagnostics policy manager and recorder wiring,
- Tkinter GUI bridge and dashboard integration.

Main custom modules:
- `webcam_sensing/transport/*`
- `webcam_sensing/runtime/*`
- `webcam_sensing/policy/*`
- `webcam_sensing/lifecycle/*`
- `webcam_sensing/adaptation/*`
- `webcam_sensing/system/*`
- `webcam_sensing/runtime_entry.py`

.


