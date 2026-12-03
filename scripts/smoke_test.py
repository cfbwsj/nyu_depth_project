#!/usr/bin/env python3
"""Offline lifecycle test using tiny random Transformers fixtures, not benchmark data."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(root / "tests/test_engine.py")],
        cwd=root,
        check=True,
    )
    print(
        "SMOKE TEST PASSED: offline train/resume/evaluate/predict. Fixtures are NOT NYU performance results."
    )
