from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "LSTM-only entrypoint. Delegates to run_model_suite.py with --models lstm "
            "and preserves all other arguments."
        )
    )
    _parsed, passthrough = parser.parse_known_args()

    if any(arg.startswith("--models") for arg in passthrough):
        raise SystemExit("Do not pass --models to train_lstm.py; it is fixed to lstm.")

    suite_script = Path(__file__).resolve().with_name("run_model_suite.py")
    cmd = [sys.executable, str(suite_script), "--models", "lstm", *passthrough]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
