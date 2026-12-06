"""One-off, idempotent migration of experiment run directories to the current layout/protocol.

1. Deep runs that used structured tokens were stored under ``<model>/sentence/<scope>/<day>/<variant>/se-struct/...``.
   Structured tokens are built from raw packet triplets and ignore the transcription variant, so those runs are
   replicates of one configuration. One replicate (lexicographically first variant, i.e. not cherry-picked) becomes
   the canonical ``<model>/structured/<scope>/<day>/structured-tokens/...`` run; the others are archived and listed in
   ``_archive/structured_replicates/replicates.csv`` as a run-to-run variance estimate.
2. Deep byte-token runs (``se-byte``) drop the obsolete encoding segment.
3. Completed runs recorded with an older protocol (no shared validation split / training cap, vocabulary fitted on
   all rows, sampler+loss default, ...) are moved to ``_archive/protocol_v<k>/`` and retrained by the pipeline.
   Runs of the former single global time cut (``sp-t``) are moved to ``_archive/time_global_cut/``; the time split is
   now chronological within each (day, class) group (``sp-tc``).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

DEEP_MODELS = {"lstm", "transformer"}
TABULAR_MODELS = {"logreg", "lightgbm"}
CURRENT_PROTOCOL = 4  # keep in sync with run_model_suite.PROTOCOL_VERSION
STRUCTURED_VARIANT = "structured-tokens"
TRUNC_SLUGS = {"tail": "tail", "head": "head", "mid": "middle", "randwin": "random_window"}


def _load_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _metrics(run_dir: Path) -> tuple[float, float]:
    report = _load_json(run_dir / "metrics.json").get("report", {})
    try:
        return float(report["macro avg"]["f1-score"]), float(report["accuracy"])
    except Exception:
        return float("nan"), float("nan")


def _move(src: Path, dst: Path, dry_run: bool) -> None:
    print(f"[MOVE] {src} -> {dst}")
    if dry_run:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(src), str(dst))


def _contains_run(path: Path) -> bool:
    return any(path.rglob("run_status.json"))


def _move_run(src: Path, dst: Path, dry_run: bool) -> None:
    """Move one run directory without touching runs nested inside it (seed and open-set runs live in subdirectories of
    their reference run). Items are merged into an existing destination; only same-named items are replaced."""
    print(f"[MOVE] {src} -> {dst}")
    if dry_run:
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in list(src.iterdir()):
        if item.is_dir() and _contains_run(item):
            continue  # a nested run; archived (or kept) on its own
        target = dst / item.name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        shutil.move(str(item), str(target))


def _prune_empty_dirs(root: Path, dry_run: bool) -> None:
    if dry_run:
        return
    for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        try:
            next(d.iterdir())
        except StopIteration:
            d.rmdir()


def _tail_meta(tail: list[str]) -> dict:
    meta: dict = {"structured_token_scheme": "", "truncation_strategy": "", "split_method": "random", "train_fraction": 1.0}
    for seg in tail:
        if seg.startswith("sch-"):
            meta["structured_token_scheme"] = seg[len("sch-") :]
        elif seg.startswith("trunc-"):
            body = seg[len("trunc-") :]
            meta["truncation_strategy"] = TRUNC_SLUGS.get(body, body)
        elif seg in {"sp-r", "sp-t", "sp-tc"}:
            meta["split_method"] = "random" if seg == "sp-r" else "time"
        elif seg.startswith("tf-"):
            try:
                meta["train_fraction"] = float(seg[len("tf-") :].split("-")[0])
            except ValueError:
                pass
    return meta


def migrate_deep(root: Path, dry_run: bool) -> None:
    groups: dict[tuple, list[tuple[str, Path, list[str]]]] = {}
    byte_moves: list[tuple[Path, Path]] = []
    for model in DEEP_MODELS:
        base = root / model / "sentence"
        if not base.exists():
            continue
        for status_path in base.rglob("run_status.json"):
            run_dir = status_path.parent
            parts = list(run_dir.relative_to(root).parts)
            if len(parts) < 6 or parts[5] not in {"se-struct", "se-byte"}:
                continue
            _, _, scope, day, variant_slug, enc = parts[:6]
            tail = [seg for seg in parts[6:] if seg != "default"]
            if enc == "se-byte":
                byte_moves.append((run_dir, root.joinpath(model, "sentence", scope, day, variant_slug, *tail)))
                continue
            key = (model, scope, day, tuple(tail))
            groups.setdefault(key, []).append((variant_slug, run_dir, tail))

    replicate_rows: list[dict] = []
    archive_root = root / "_archive" / "structured_replicates"
    for (model, scope, day, tail_t), members in sorted(groups.items()):
        members.sort(key=lambda m: m[0])
        complete = [m for m in members if str(_load_json(m[1] / "run_status.json").get("status", "")).lower() == "completed"]
        canonical = complete[0] if complete else None
        dest = root.joinpath(model, "structured", scope, day, STRUCTURED_VARIANT, *tail_t)
        for variant_slug, run_dir, tail in members:
            status = _load_json(run_dir / "run_status.json")
            f1, acc = _metrics(run_dir)
            is_canonical = canonical is not None and run_dir == canonical[1] and not dest.exists()
            replicate_rows.append(
                {
                    "model": model,
                    "data_scope": scope,
                    "data_day": day,
                    "config": "/".join(tail_t),
                    "source_variant_dir": variant_slug,
                    "source_variant": status.get("variant", variant_slug),
                    "status": status.get("status", ""),
                    "canonical": is_canonical,
                    "macro_f1": f1,
                    "accuracy": acc,
                    "best_epoch": status.get("best_epoch"),
                    "runtime_seconds": status.get("runtime_seconds"),
                }
            )
            if is_canonical:
                _move(run_dir, dest, dry_run)
                if not dry_run:
                    meta = _tail_meta(list(tail_t))
                    status.update(
                        {
                            "input_type": "structured",
                            "variant": STRUCTURED_VARIANT,
                            "data_scope": scope,
                            "data_day": day,
                            "imbalance_config": "default",
                            "weighted_sampler": True,
                            "class_weighted_loss": True,
                            "train_sample_mode": "random",
                            "sentence_seq_encoding": "structured",
                            "open_set_holdout_label": "",
                            "migrated_from": str(run_dir.relative_to(root)),
                            **meta,
                        }
                    )
                    _write_json(dest / "run_status.json", status)
            else:
                _move(run_dir, archive_root.joinpath(model, scope, day, variant_slug, *tail_t), dry_run)

    for src, dst in byte_moves:
        if dst.exists():
            print(f"[SKIP] byte run destination already exists: {dst}")
            continue
        _move(src, dst, dry_run)

    if replicate_rows and not dry_run:
        archive_root.mkdir(parents=True, exist_ok=True)
        out = archive_root / "replicates.csv"
        new_df = pd.DataFrame(replicate_rows)
        if out.exists():
            old_df = pd.read_csv(out)
            new_df = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(
                subset=["model", "data_scope", "data_day", "config", "source_variant_dir"], keep="last"
            )
        new_df.to_csv(out, index=False)
        print(f"[REPLICATES] wrote {out} rows={len(new_df)}")


def archive_outdated_protocol(root: Path, dry_run: bool) -> None:
    """Move completed runs recorded with an older protocol out of the active tree (kept for reference)."""
    for status_path in list(root.rglob("run_status.json")):
        run_dir = status_path.parent
        rel = run_dir.relative_to(root)
        if any(part.startswith("_") for part in rel.parts) or not status_path.exists():
            continue
        status = _load_json(status_path)
        try:
            version = int(status.get("protocol_version", 1) or 1)
        except (TypeError, ValueError):
            version = 1
        if "sp-t" in rel.parts:
            # Former global time cut: PortScan only in validation/test, validation without the trained classes.
            _move_run(run_dir, root / "_archive" / "time_global_cut" / rel, dry_run)
            continue
        if version >= CURRENT_PROTOCOL:
            continue
        _move_run(run_dir, root / "_archive" / f"protocol_v{version}" / rel, dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments-root", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(args.experiments_root).resolve()
    if not root.exists():
        print(f"[MIGRATE] experiments root not found, nothing to do: {root}")
        return
    migrate_deep(root, args.dry_run)
    archive_outdated_protocol(root, args.dry_run)
    _prune_empty_dirs(root, args.dry_run)
    print(f"[MIGRATE] done root={root} dry_run={args.dry_run}")


if __name__ == "__main__":
    main()
