from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, *args],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )


class CLISmokeTests(unittest.TestCase):
    def test_app_help(self) -> None:
        proc = _run(["-m", "webcam_sensing.app", "--help"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("--min-quality-db", proc.stdout)
        self.assertIn("--verbose-stream-logs", proc.stdout)

    def test_main_help(self) -> None:
        proc = _run(["main.py", "--help"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("--min-quality-db", proc.stdout)
        self.assertIn("--verbose-stream-logs", proc.stdout)

    def test_default_threshold_is_submission_value(self) -> None:
        proc = _run(
            [
                "-c",
                (
                    "from webcam_sensing.runtime_entry import build_arg_parser; "
                    "ns=build_arg_parser().parse_args([]); "
                    "print(ns.min_quality_db)"
                ),
            ]
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertEqual(proc.stdout.strip(), "-3.5")

    def test_main_wrapper_uses_runtime_entry(self) -> None:
        proc = _run(
            [
                "-c",
                (
                    "import main; "
                    "from webcam_sensing.runtime_entry import main as runtime_main; "
                    "print(main.main is runtime_main)"
                ),
            ]
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertEqual(proc.stdout.strip(), "True")


if __name__ == "__main__":
    unittest.main()
