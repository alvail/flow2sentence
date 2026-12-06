from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TABULAR_MODELS = {"logreg", "lightgbm"}
CURRENT_PROTOCOL = 4  # keep in sync with run_model_suite.PROTOCOL_VERSION
DEFAULT_SEED = 9
DEEP_MODELS = {"lstm", "transformer"}
SUMMARY_COLUMNS = [
    "model",
    "input_type",
    "variant",
    "data_scope",
    "data_day",
    "imbalance_config",
    "weighted_sampler",
    "class_weighted_loss",
    "split_method",
    "train_fraction",
    "train_sample_mode",
    "sentence_seq_encoding",
    "truncation_strategy",
    "structured_token_scheme",
    "open_set_holdout_label",
    "training_objective",
    "macro_f1",
    "accuracy",
    "output_dir",
    "shap_status",
    "explainability_status",
    "val_macro_f1",
    "seed",
    "train_cap_per_class",
]
IMBALANCE_DIRS = {
    "imbal-none": ("imbal_none", False, False),
    "imbal_none": ("imbal_none", False, False),
    "imbal-sampler-only": ("imbal_sampler_only", True, False),
    "imbal_sampler_only": ("imbal_sampler_only", True, False),
    "imbal-loss-only": ("imbal_loss_only", False, True),
    "imbal_loss_only": ("imbal_loss_only", False, True),
    "imbal-both": ("imbal_both", True, True),
    "imbal_both": ("imbal_both", True, True),
}
TRUNC_SLUGS = {"tail": "tail", "head": "head", "mid": "middle", "randwin": "random_window"}


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _parse_run_path(root: Path, run_dir: Path) -> dict[str, object] | None:
    """Fallback parser for run directories whose run_status.json lacks configuration metadata."""
    parts = list(run_dir.relative_to(root).parts)
    if len(parts) < 7:
        return None
    model, input_type, data_scope, data_day, variant = parts[:5]
    row: dict[str, object] = {
        "model": model,
        "input_type": input_type,
        "variant": variant,
        "data_scope": data_scope,
        "data_day": data_day,
        "imbalance_config": "default",
        "split_method": "random",
        "train_fraction": 1.0,
        "train_sample_mode": "random",
        "sentence_seq_encoding": {"sentence": "byte", "structured": "structured"}.get(input_type, "") if model in DEEP_MODELS else "",
        "truncation_strategy": "",
        "structured_token_scheme": "",
        "open_set_holdout_label": "",
        "training_objective": "flat",
        "seed": DEFAULT_SEED,
        "train_cap_per_class": 0,
    }
    for seg in parts[5:]:
        if seg.startswith("sch-"):
            row["structured_token_scheme"] = seg[len("sch-") :]
        elif seg.startswith("trunc-"):
            body = seg[len("trunc-") :]
            row["truncation_strategy"] = TRUNC_SLUGS.get(body, body)
        elif seg in IMBALANCE_DIRS:
            row["imbalance_config"] = IMBALANCE_DIRS[seg][0]
        elif seg.startswith("obj-"):
            row["training_objective"] = seg[len("obj-") :]
        elif seg in {"sp-r", "sp-tc"}:
            row["split_method"] = "random" if seg == "sp-r" else "time"
        elif seg.startswith("tf-"):
            bits = seg[len("tf-") :].split("-")
            try:
                row["train_fraction"] = float(bits[0])
            except (ValueError, IndexError):
                pass
            if len(bits) >= 2:
                row["train_sample_mode"] = {"r": "random", "h": "temporal_head", "s": "temporal_strided"}.get(bits[1], bits[1])
            if len(bits) >= 3 and bits[2].startswith("cap"):
                try:
                    row["train_cap_per_class"] = int(bits[2][3:])
                except ValueError:
                    pass
        elif seg.startswith("seed-"):
            try:
                row["seed"] = int(seg[len("seed-") :])
            except ValueError:
                pass
        elif seg.startswith("os-"):
            row["open_set_holdout_label"] = seg[len("os-") :]
    return row


def _imbalance_flags(model: str, imbalance_config: str) -> tuple[bool, bool]:
    if model in TABULAR_MODELS:
        return False, True  # class_weight="balanced", no sampler
    for name, ws, cwl in IMBALANCE_DIRS.values():
        if name == imbalance_config:
            return ws, cwl
    return False, True  # "default": class-weighted loss only (protocol >= 3)


def build_summary(root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for status_path in root.rglob("run_status.json"):
        run_dir = status_path.parent
        rel_parts = run_dir.relative_to(root).parts
        if any(part.startswith("_") for part in rel_parts):
            continue  # archived / auxiliary directories
        status = _load_json(status_path) or {}
        if str(status.get("status", "")).lower() != "completed":
            continue
        if int(status.get("protocol_version", 1) or 1) < CURRENT_PROTOCOL:
            continue  # outdated protocol; the migration script archives these runs
        metrics = _load_json(run_dir / "metrics.json") or {}
        report = metrics.get("report", {}) if isinstance(metrics, dict) else {}
        if not isinstance(report, dict) or "macro avg" not in report:
            continue
        row = _parse_run_path(root, run_dir)
        if row is None:
            continue
        # Prefer configuration recorded at run time over path parsing.
        for key in list(row.keys()) + ["weighted_sampler", "class_weighted_loss"]:
            if key in status and status[key] is not None:
                row[key] = status[key]
        if "training_objective" in status:
            row["training_objective"] = status["training_objective"]
        if "weighted_sampler" not in status or row["model"] in TABULAR_MODELS:
            ws, cwl = _imbalance_flags(str(row["model"]), str(row["imbalance_config"]))
            row["weighted_sampler"], row["class_weighted_loss"] = ws, cwl
        if row["model"] in TABULAR_MODELS:
            row["sentence_seq_encoding"] = ""
            row["truncation_strategy"] = ""
            row["structured_token_scheme"] = ""
        row.update(
            {
                "macro_f1": float(report.get("macro avg", {}).get("f1-score", float("nan"))),
                "accuracy": float(report.get("accuracy", float("nan"))),
                "output_dir": str(run_dir),
                "shap_status": str(status.get("shap_status", "not_run")),
                "explainability_status": str(status.get("explainability_status", "not_run")),
                "val_macro_f1": status.get("val_macro_f1", status.get("best_val_macro_f1")),
            }
        )
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    df = pd.DataFrame(rows).reindex(columns=SUMMARY_COLUMNS)
    return df.sort_values(
        ["model", "input_type", "data_scope", "data_day", "imbalance_config", "split_method", "train_fraction", "structured_token_scheme", "training_objective", "truncation_strategy", "macro_f1"],
        ascending=[True, True, True, True, True, True, True, True, True, True, False],
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize summary.csv from completed run artifacts only (no training).")
    parser.add_argument("--experiments-root", required=True)
    args = parser.parse_args()

    root = Path(args.experiments_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Experiments root not found: {root}")
    df = build_summary(root)
    if df.empty:
        print(f"[SUMMARY] No completed run artifacts found under {root}")
        return
    out_path = root / "summary.csv"
    df.to_csv(out_path, index=False)
    counts = df.groupby(["model", "input_type"]).size().to_dict()
    print(f"[SUMMARY] wrote {out_path} rows={len(df)} by model/input={counts}")


if __name__ == "__main__":
    main()
