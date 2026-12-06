from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Alias for run_model_suite.py. Trains/evaluates selected models and exports metrics/artifacts."
        )
    )
    _parsed, passthrough = parser.parse_known_args()
    suite_script = Path(__file__).resolve().with_name("run_model_suite.py")
    cmd = [sys.executable, str(suite_script), *passthrough]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
