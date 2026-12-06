from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def backfill_run(run_dir: Path) -> bool:
    pred_path = run_dir / "predictions.csv"
    if not pred_path.exists():
        return False
    try:
        pred = pd.read_csv(pred_path)
    except Exception:
        return False
    req = {"truth_sublabel", "truth_label", "pred_label", "confidence"}
    if not req.issubset(set(pred.columns)):
        return False
    sub = pred.dropna(subset=["truth_sublabel", "truth_label", "pred_label"]).copy()
    if sub.empty:
        return False
    sub["truth_sublabel"] = sub["truth_sublabel"].astype(str)
    sub["truth_label"] = sub["truth_label"].astype(str)
    sub["pred_label"] = sub["pred_label"].astype(str)
    sub["is_correct_label"] = (sub["truth_label"] == sub["pred_label"]).astype(int)
    by_sub = (
        sub.groupby(["truth_label", "truth_sublabel"], as_index=False)
        .agg(
            support=("is_correct_label", "size"),
            correct=("is_correct_label", "sum"),
            coarse_label_accuracy=("is_correct_label", "mean"),
            mean_confidence=("confidence", "mean"),
        )
        .sort_values(["truth_label", "support"], ascending=[True, False])
    )
    by_sub["incorrect"] = by_sub["support"] - by_sub["correct"]
    by_sub.to_csv(run_dir / "subclass_metrics.csv", index=False)
    report_rows = by_sub.rename(
        columns={
            "truth_sublabel": "label",
            "truth_label": "parent_label",
            "coarse_label_accuracy": "accuracy",
        }
    )[
        [
            "label",
            "parent_label",
            "support",
            "correct",
            "incorrect",
            "accuracy",
            "mean_confidence",
        ]
    ].copy()
    report_rows["metric_type"] = "per_sublabel"
    total_support = int(report_rows["support"].sum()) if len(report_rows) else 0
    macro_acc = float(report_rows["accuracy"].mean()) if len(report_rows) else None
    weighted_acc = (
        float((report_rows["accuracy"] * report_rows["support"]).sum() / max(1, report_rows["support"].sum()))
        if len(report_rows)
        else None
    )
    summary_rows = pd.DataFrame(
        [
            {
                "label": "macro avg",
                "parent_label": "ALL",
                "support": total_support,
                "correct": None,
                "incorrect": None,
                "accuracy": macro_acc,
                "mean_confidence": None,
                "metric_type": "summary",
            },
            {
                "label": "weighted avg",
                "parent_label": "ALL",
                "support": total_support,
                "correct": None,
                "incorrect": None,
                "accuracy": weighted_acc,
                "mean_confidence": None,
                "metric_type": "summary",
            },
            {
                "label": "accuracy",
                "parent_label": "ALL",
                "support": total_support,
                "correct": None,
                "incorrect": None,
                "accuracy": weighted_acc,
                "mean_confidence": None,
                "metric_type": "summary",
            },
        ]
    )
    pd.concat([report_rows, summary_rows], ignore_index=True).to_csv(
        run_dir / "subclass_metrics_report.csv",
        index=False,
    )
    report: dict[str, object] = {}
    for row in by_sub.itertuples(index=False):
        report[str(row.truth_sublabel)] = {
            "parent_label": str(row.truth_label),
            "support": int(row.support),
            "correct": int(row.correct),
            "incorrect": int(row.incorrect),
            "coarse_label_accuracy": float(row.coarse_label_accuracy),
            "mean_confidence": float(row.mean_confidence),
        }
    report["accuracy"] = weighted_acc
    report["macro avg"] = {"coarse_label_accuracy": macro_acc, "support": int(by_sub["support"].sum()) if len(by_sub) else 0}
    report["weighted avg"] = {"coarse_label_accuracy": weighted_acc, "support": int(by_sub["support"].sum()) if len(by_sub) else 0}
    payload = {
        "rows": int(len(sub)),
        "n_truth_sublabels": int(by_sub["truth_sublabel"].nunique()) if len(by_sub) else 0,
        "macro_subclass_accuracy": macro_acc,
        "weighted_subclass_accuracy": weighted_acc,
        "report": report,
        "note": "Subclass metrics evaluate coarse-label correctness conditioned on each true sublabel. True subclass precision/recall/F1 are undefined unless the model predicts sublabels directly.",
    }
    with (run_dir / "subclass_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill per-run subclass metrics from predictions.csv.")
    parser.add_argument("--experiments-root", required=True)
    args = parser.parse_args()

    root = Path(args.experiments_root).resolve()
    if not root.exists():
        print(f"[BACKFILL] experiments root not found: {root}")
        return

    updated = 0
    scanned = 0
    for pred_path in root.rglob("predictions.csv"):
        scanned += 1
        if backfill_run(pred_path.parent):
            updated += 1
    print(f"[BACKFILL] scanned={scanned} updated={updated} root={root}")


if __name__ == "__main__":
    main()
