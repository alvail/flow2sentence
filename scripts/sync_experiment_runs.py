from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _is_copyable_run(run_dir: Path) -> bool:
    status_path = run_dir / "run_status.json"
    metrics_path = run_dir / "metrics.json"
    if not status_path.exists() or not metrics_path.exists():
        return False
    payload = _load_json(status_path)
    if not payload:
        return False
    status = str(payload.get("status", "")).lower()
    if status == "skipped":
        return True
    if status != "completed":
        return False
    if not (run_dir / "predictions.csv").exists():
        return False
    if not (run_dir / "score_metrics.json").exists():
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy completed experiment run dirs from source root to destination root.")
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--dest-root", required=True)
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    dest_root = Path(args.dest_root).resolve()
    if not source_root.exists():
        print(f"[SYNC] Source root does not exist, nothing to copy: {source_root}")
        return
    dest_root.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped_existing = 0
    skipped_incomplete = 0

    for status_file in source_root.rglob("run_status.json"):
        run_dir = status_file.parent
        if not _is_copyable_run(run_dir):
            skipped_incomplete += 1
            continue
        rel = run_dir.relative_to(source_root)
        dst_run = dest_root / rel
        if dst_run.exists():
            skipped_existing += 1
            continue
        dst_run.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(run_dir, dst_run)
        copied += 1

    print(
        f"[SYNC] source={source_root} dest={dest_root} copied={copied} "
        f"skipped_existing={skipped_existing} skipped_incomplete={skipped_incomplete}"
    )
    # Archive indexes (e.g. replicate tables) are plain files next to archived run dirs.
    archive_src = source_root / "_archive"
    if archive_src.exists():
        for csv_path in archive_src.rglob("*.csv"):
            if (csv_path.parent / "run_status.json").exists():
                continue
            dst = dest_root / csv_path.relative_to(source_root)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(csv_path, dst)


if __name__ == "__main__":
    main()
