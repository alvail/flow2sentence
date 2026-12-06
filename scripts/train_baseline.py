from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Tabular-baseline entrypoint. Delegates to run_model_suite.py with --models baseline "
            "(alias for logreg,lightgbm) and preserves all other arguments."
        )
    )
    _parsed, passthrough = parser.parse_known_args()

    if any(arg.startswith("--models") for arg in passthrough):
        raise SystemExit("Do not pass --models to train_baseline.py; it is fixed to baseline.")

    suite_script = Path(__file__).resolve().with_name("run_model_suite.py")
    cmd = [sys.executable, str(suite_script), "--models", "baseline", *passthrough]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
