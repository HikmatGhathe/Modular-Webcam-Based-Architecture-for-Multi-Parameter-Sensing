from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _cmp_float(name: str, expected: float, actual: float, tol: float = 1e-9) -> list[str]:
    if not math.isfinite(expected) or not math.isfinite(actual):
        if expected != actual:
            return [f"{name}: expected={expected} actual={actual}"]
        return []
    if abs(expected - actual) > tol:
        return [f"{name}: expected={expected} actual={actual}"]
    return []


def _check_block(tag: str, expected: dict, actual: dict) -> list[str]:
    errs: list[str] = []
    int_keys = ["subject_count", "windows_with_estimate", "aligned_gt_pairs", "total_windows"]
    float_keys = [
        "mean_subject_mae_bpm",
        "mean_subject_rmse_bpm",
        "alignment_ratio",
        "macro_mean_coverage",
    ]
    for k in int_keys:
        if int(expected[k]) != int(actual[k]):
            errs.append(f"{tag}.{k}: expected={expected[k]} actual={actual[k]}")
    for k in float_keys:
        errs.extend(_cmp_float(f"{tag}.{k}", float(expected[k]), float(actual[k]), tol=1e-9))
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify benchmark outputs against expected snapshot")
    parser.add_argument("--actual-dir", type=Path, required=True)
    parser.add_argument("--expected-dir", type=Path, default=Path("expected_outputs"))
    args = parser.parse_args()

    exp_no = _load(args.expected_dir / "no_gate_rplay_pos_eval_summary.json")
    exp_st = _load(args.expected_dir / "strict_gate_rplay_pos_eval_summary.json")

    act_no = _load(args.actual_dir / "no_gate" / "rplay_pos_eval_summary.json")
    act_st = _load(args.actual_dir / "strict_gate" / "rplay_pos_eval_summary.json")

    errors: list[str] = []
    errors.extend(_check_block("no_gate", exp_no, act_no))
    errors.extend(_check_block("strict_gate", exp_st, act_st))

    if errors:
        print("REPRODUCIBILITY CHECK: FAILED")
        for err in errors:
            print(f"- {err}")
        return 1

    print("REPRODUCIBILITY CHECK: PASSED")
    print("Matched key metrics for no_gate and strict_gate outputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
