from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Transformer-only entrypoint. Delegates to run_model_suite.py with --models transformer "
            "and preserves all other arguments."
        )
    )
    _parsed, passthrough = parser.parse_known_args()

    if any(arg.startswith("--models") for arg in passthrough):
        raise SystemExit("Do not pass --models to train_transformer.py; it is fixed to transformer.")

    suite_script = Path(__file__).resolve().with_name("run_model_suite.py")
    cmd = [sys.executable, str(suite_script), "--models", "transformer", *passthrough]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
