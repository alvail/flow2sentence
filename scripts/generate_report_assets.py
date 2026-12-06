from __future__ import annotations

import argparse
import json
import re
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from common import CIC_DAYS, LABEL_MAPS, PREPROCESSED_DIR, with_portable_output_dir
import report_analysis as ra


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")


def _remove_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


def _to_latex_table(df: pd.DataFrame, out_path: Path, caption: str, label: str, columns: list[str] | None = None) -> None:
    table_df = df.copy()
    if columns is not None:
        table_df = table_df[columns]
    latex = table_df.to_latex(index=False, escape=True, caption=caption, label=label, float_format="%.4f")
    latex = re.sub(r"(\\caption\{[^}]*\})", r"\1\n\\vspace{0.35em}", latex, count=1)
    if "\\centering" in latex:
        latex = latex.replace("\\centering", "\\centering\n\\small", 1)
    if "\\begin{tabular}" in latex and "\\end{tabular}" in latex:
        latex = latex.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}", 1)
        latex = latex.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)
    out_path.write_text(latex, encoding="utf-8")


def _ensure_summary_columns(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy()
    defaults: dict[str, object] = {
        "data_scope": "union",
        "data_day": "all_weekdays",
        "imbalance_config": "default",
        "weighted_sampler": False,
        "class_weighted_loss": False,
        "split_method": "random",
        "train_fraction": 1.0,
        "train_sample_mode": "random",
        "sentence_seq_encoding": "",
        "truncation_strategy": "",
        "structured_token_scheme": "",
        "open_set_holdout_label": "",
        "training_objective": "flat",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default
    return out


def _collect_open_set_and_pairwise_assets(summary: pd.DataFrame, tables_dir: Path, figs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    open_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    for _, r in summary.iterrows():
        run_dir = Path(r["output_dir"])
        os_path = run_dir / "open_set_metrics.json"
        if os_path.exists():
            with os_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            for row in payload.get("rows", []):
                open_rows.append(
                    {
                        "model": r["model"],
                        "input_type": r["input_type"],
                        "sentence_seq_encoding": r.get("sentence_seq_encoding", ""),
                        "variant": r["variant"],
                        "data_scope": r.get("data_scope", "union"),
                        "data_day": r.get("data_day", "all_weekdays"),
                        "holdout_label": payload.get("holdout_label"),
                        "output_dir": str(run_dir),
                        "unknown_vs_known_auroc": payload.get("unknown_vs_known_auroc"),
                        "unknown_rate_test": payload.get("unknown_rate_test"),
                        "coverage_target": row.get("coverage_target"),
                        "coverage_actual": row.get("coverage_actual"),
                        "known_accuracy": row.get("known_accuracy"),
                        "unknown_fraction_kept": row.get("unknown_fraction_kept"),
                    }
                )
        pair_path = run_dir / "cross_day_pairwise.csv"
        if pair_path.exists():
            pair_df = pd.read_csv(pair_path)
            for _, rr in pair_df.iterrows():
                pair_rows.append(
                    {
                        "model": rr.get("model", r["model"]),
                        "input_type": rr.get("input_type", r["input_type"]),
                        "variant": rr.get("variant", r["variant"]),
                        "train_day": rr.get("train_day"),
                        "test_day": rr.get("test_day"),
                        "accuracy": rr.get("accuracy"),
                        "macro_f1": rr.get("macro_f1"),
                        "n_samples": rr.get("n_samples"),
                    }
                )
    open_df = pd.DataFrame(open_rows)
    if not open_df.empty:
        with_portable_output_dir(open_df).to_csv(tables_dir / "open_set_summary.csv", index=False)
        compact = []
        for (model, inp, out_dir), g in open_df.assign(out_dir=open_df["output_dir"]).groupby(["model", "input_type", "out_dir"], sort=False):
            rate = float(g["unknown_rate_test"].iloc[0])
            row = {"Run": f"{ra.MODEL_LABELS.get(model, model)} / {ra.INPUT_LABELS.get(inp, inp)}", "Held out": g["holdout_label"].iloc[0],
                   "AUROC": float(g["unknown_vs_known_auroc"].iloc[0])}
            pred_path = Path(out_dir) / "predictions.csv"
            if pred_path.exists():
                pred = pd.read_csv(pred_path, usecols=["truth_label", "pred_label"])
                u = pred[pred["truth_label"].astype(str) == str(g["holdout_label"].iloc[0])]
                if len(u):
                    row["Flagged"] = float((u["pred_label"].astype(str) != ra.BENIGN_LABEL).mean())
                    row["Top prediction"] = str(u["pred_label"].value_counts().index[0])
            r80 = g[g["coverage_target"].round(2) == 0.8]
            if len(r80) and rate > 0:
                row["Rejected@80%"] = 1.0 - float(r80["unknown_fraction_kept"].iloc[0]) * float(r80["coverage_actual"].iloc[0]) / rate
                row["Known acc.@80%"] = float(r80["known_accuracy"].iloc[0])
            compact.append(row)
        _to_latex_table(
            pd.DataFrame(compact),
            tables_dir / "open_set_summary.tex",
            caption=(
                "Open-set check: Web Attack is removed from training and validation and appears only in the test set. AUROC: how well "
                "a low maximum class probability separates the unseen flows from known ones. Flagged: share of unseen flows assigned to "
                "any attack class; Top prediction: their most frequent predicted class. Rejected@80\\%: share of unseen flows among the "
                "20\\% least confident predictions that would be deferred to an analyst; Known acc.@80\\%: accuracy on the known classes "
                "among the retained 80\\%."
            ),
            label="tab:open-set-summary",
        )
    pair_df = pd.DataFrame(pair_rows)
    if not pair_df.empty:
        pair_df.to_csv(tables_dir / "cross_day_pairwise_transfer.csv", index=False)
        _to_latex_table(
            pair_df.head(160),
            tables_dir / "cross_day_pairwise_transfer_top160.tex",
            caption="Pairwise train-day to test-day transfer matrix.",
            label="tab:cross-day-pairwise-transfer",
            columns=["model", "input_type", "train_day", "test_day", "macro_f1", "accuracy", "n_samples"],
        )
        heat = (
            pair_df.groupby(["train_day", "test_day"], as_index=False)["macro_f1"]
            .mean()
            .pivot(index="train_day", columns="test_day", values="macro_f1")
        )
        if not heat.empty:
            plt.figure(figsize=(8, 6))
            sns.heatmap(heat, annot=True, fmt=".3f", cmap="YlOrRd", vmin=0.0, vmax=1.0)
            plt.title("Pairwise day-transfer matrix (macro-F1)")
            plt.tight_layout()
            plt.savefig(figs_dir / "cross_day_pairwise_transfer_heatmap.png", dpi=200)
            plt.close()
    return open_df, pair_df


def _collect_hierarchical_ablation_assets(summary: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    df = summary[summary["model"].isin(["logreg", "lightgbm"])].copy()
    if df.empty or "training_objective" not in df.columns:
        return pd.DataFrame()
    subset = df[
        (df["data_scope"] == "union")
        & (df["data_day"] == "all_weekdays")
        & (df["imbalance_config"] == "default")
        & (df["split_method"] == "random")
        & (df["train_fraction"] >= 0.999)
        & (pd.to_numeric(df.get("seed", 9), errors="coerce").fillna(9) == 9)
        & (df.get("open_set_holdout_label", "").fillna("") == "")
    ].copy()
    if "train_cap_per_class" in subset.columns and not subset.empty:
        subset = subset[subset["train_cap_per_class"] == subset["train_cap_per_class"].mode().iloc[0]]
    if subset.empty:
        return pd.DataFrame()
    best = (
        subset.sort_values("macro_f1", ascending=False)
        .groupby(["model", "input_type", "training_objective"], as_index=False)
        .first()
        .sort_values(["model", "input_type", "training_objective"])
    )
    both = best.groupby(["model", "input_type"])["training_objective"].transform("nunique") > 1
    best = best[both]
    if best.empty:
        return best
    rows = []
    for _, r in best.iterrows():
        run_dir = Path(r["output_dir"])
        rep = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")).get("report", {}) if (run_dir / "metrics.json").exists() else {}
        row = {"model": r["model"], "input_type": r["input_type"], "training_objective": r["training_objective"], "macro_f1": float(r["macro_f1"])}
        pred_path = run_dir / "predictions.csv"
        if pred_path.exists():
            pred = pd.read_csv(pred_path, usecols=["truth_label", "pred_label"])
            normal = pred["truth_label"].astype(str) == ra.BENIGN_LABEL
            alarm = pred["pred_label"].astype(str) != ra.BENIGN_LABEL
            row["far"] = float(alarm[normal].mean())
            row["dr"] = float(alarm[~normal].mean())
        for cls in ["Infiltration", "Botnet"]:
            if isinstance(rep.get(cls), dict):
                row[f"precision_{cls}"] = float(rep[cls]["precision"])
                row[f"recall_{cls}"] = float(rep[cls]["recall"])
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(tables_dir / "hierarchical_objective_ablation.csv", index=False)
    show = pd.DataFrame(
        {
            "Run": [f"{ra.MODEL_LABELS.get(m, m)} / {ra.INPUT_LABELS.get(i, i)}" for m, i in zip(out["model"], out["input_type"])],
            "Objective": out["training_objective"],
            "Macro-F1": out["macro_f1"].map(lambda v: f"{v:.4f}"),
            "FAR": out.get("far", pd.Series(dtype=float)).map(lambda v: f"{100 * v:.2f}%"),
            "DR": out.get("dr", pd.Series(dtype=float)).map(lambda v: f"{100 * v:.2f}%"),
            "Infiltration P / R": [f"{a:.3f} / {b:.3f}" for a, b in zip(out.get("precision_Infiltration", []), out.get("recall_Infiltration", []))],
            "Botnet P / R": [f"{a:.3f} / {b:.3f}" for a, b in zip(out.get("precision_Botnet", []), out.get("recall_Botnet", []))],
        }
    )
    _to_latex_table(
        show,
        tables_dir / "hierarchical_objective_ablation.tex",
        caption=(
            "Flat versus hierarchical training objective for LightGBM (reference protocol, seed 9). Flat: one seven-class model with "
            "balanced class weights. Hierarchical: a binary attack-versus-Normal model followed by an attack-type model trained on attack "
            "flows only, both with balanced class weights. FAR/DR: false-alarm and detection rate; P / R: precision and recall."
        ),
        label="tab:hierarchical-objective-ablation",
    )
    return out


def _collect_counterfactual_assets(summary: pd.DataFrame, tables_dir: Path, figs_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, r in summary.iterrows():
        run_dir = Path(r["output_dir"])
        cf_path = run_dir / "explainability" / "counterfactual_summary.json"
        if not cf_path.exists():
            continue
        with cf_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        rows.append(
            {
                "model": r["model"],
                "input_type": r["input_type"],
                "sentence_seq_encoding": r.get("sentence_seq_encoding", ""),
                "variant": r["variant"],
                "data_scope": r.get("data_scope", "union"),
                "data_day": r.get("data_day", "all_weekdays"),
                "flip_rate": payload.get("flip_rate"),
                "median_min_tokens_edited": payload.get("median_min_tokens_edited"),
                "samples_evaluated": payload.get("samples_evaluated"),
            }
        )
    cf_df = pd.DataFrame(rows)
    if cf_df.empty:
        return cf_df
    cf_df.to_csv(tables_dir / "counterfactual_summary.csv", index=False)
    cf_df["Run"] = [ra.run_label(r) for _, r in cf_df.iterrows()]
    _to_latex_table(
        cf_df.rename(columns={"flip_rate": "Flip rate", "median_min_tokens_edited": "Median masked tokens", "samples_evaluated": "Samples"}),
        tables_dir / "counterfactual_summary.tex",
        caption=(
            "Counterfactual token edits for the primary token models: share of explained flows whose prediction changes when "
            "at most 8 consecutive tokens are masked, and the median size of the smallest such edit."
        ),
        label="tab:counterfactual",
        columns=["Run", "Flip rate", "Median masked tokens", "Samples"],
    )
    return cf_df


def _collect_cv_assets(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, r in summary.iterrows():
        run_dir = Path(r["output_dir"])
        cv_path = run_dir / "cv_summary.json"
        if not cv_path.exists():
            continue
        with cv_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        best = payload.get("best_params", {}) if isinstance(payload, dict) else {}
        rows.append(
            {
                "model": r["model"],
                "input_type": r["input_type"],
                "variant": r["variant"],
                "data_scope": r.get("data_scope", "union"),
                "data_day": r.get("data_day", "all_weekdays"),
                "imbalance_config": r.get("imbalance_config", "default"),
                "search_model": payload.get("model"),
                "cv_folds": payload.get("cv_folds"),
                "random_search_trials": payload.get("random_search_trials"),
                "best_mean_macro_f1_cv": payload.get("best_mean_macro_f1"),
                "best_params_json": json.dumps(best, sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def _dataset_assets(preprocessed_root: Path, tables_dir: Path, figs_dir: Path, input_len: int = 128) -> None:
    """Flow-level dataset overview (flows are the unit of classification) and raw-value distributions by class."""
    day_rows: list[dict[str, object]] = []
    frames: list[pd.DataFrame] = []
    samples: list[pd.DataFrame] = []
    rng = np.random.default_rng(9)
    for day in CIC_DAYS:
        path = preprocessed_root / "timeseries" / Path(day).with_suffix(".parquet")
        if not path.exists():
            continue
        cols = ["Label", "Sublabel", "seq_len", "ts_gap_ms", "ts_size"]
        ts = pd.read_parquet(path, columns=cols).dropna(subset=["Label"])
        ts["Label"] = ts["Label"].astype(str)
        ts["Sublabel"] = ts["Sublabel"].fillna(ts["Label"]).astype(str)
        attack = ts["Label"] != "Normal"
        day_rows.append(
            {
                "Day": day.replace("-WorkingHours", ""),
                "Flows": int(len(ts)),
                "Packets": int(ts["seq_len"].sum()),
                "Attack flows": int(attack.sum()),
                "Attack share": float(attack.mean()),
                "Attack classes": ", ".join(sorted(ts.loc[attack, "Label"].unique())) or "--",
            }
        )
        frames.append(ts[["Label", "Sublabel", "seq_len"]].assign(Day=day.replace("-WorkingHours", "")))
        for label, g in ts.groupby("Label"):
            take = g.iloc[rng.choice(len(g), size=min(len(g), 1500), replace=False)]
            samples.append(take[["Label", "ts_gap_ms", "ts_size"]])
    if not day_rows:
        return
    overview = pd.DataFrame(day_rows)
    total = {
        "Day": "Total",
        "Flows": int(overview["Flows"].sum()),
        "Packets": int(overview["Packets"].sum()),
        "Attack flows": int(overview["Attack flows"].sum()),
        "Attack share": float(overview["Attack flows"].sum() / max(1, overview["Flows"].sum())),
        "Attack classes": "",
    }
    overview = pd.concat([overview, pd.DataFrame([total])], ignore_index=True)
    overview.to_csv(tables_dir / "data_overview.csv", index=False)
    _to_latex_table(
        overview,
        tables_dir / "data_overview.tex",
        caption="CIC-IDS2017 after preprocessing: flows (bidirectional connections split at 3\\,s idle time) and packets per capture day.",
        label="tab:data-overview",
    )

    flows = pd.concat(frames, ignore_index=True)
    rows = []
    for label, g in flows.groupby("Label"):
        subs = g["Sublabel"].value_counts()
        sub_text = ", ".join(f"{k} ({v})" for k, v in subs.items()) if not (len(subs) == 1 and subs.index[0] == label) else "--"
        rows.append(
            {
                "Class": label,
                "Flows": int(len(g)),
                "Share": float(len(g) / len(flows)),
                "Days": ", ".join(sorted(g["Day"].unique())),
                "Median pkts/flow": float(g["seq_len"].median()),
                f"> {input_len} pkts": float((g["seq_len"] > input_len).mean()),
                "Sub-labels (flows)": sub_text,
            }
        )
    cls = pd.DataFrame(rows).sort_values("Flows", ascending=False)
    cls.to_csv(tables_dir / "class_distribution.csv", index=False)
    _to_latex_table(
        cls,
        tables_dir / "class_distribution.tex",
        caption=(
            f"Flow-level class distribution with sub-labels. '> {input_len} pkts' is the share of flows longer than the "
            "sequence length used by the deep models (tail truncation keeps the last packets)."
        ),
        label="tab:class-distribution",
    )

    smp = pd.concat(samples, ignore_index=True)
    order = cls["Class"].tolist()
    # The first gap of a flow is the idle time since the previous flow of the connection (>= the 3 s timeout);
    # only gaps between packets of the same flow are shown.
    gaps = smp[["Label", "ts_gap_ms"]].assign(ts_gap_ms=smp["ts_gap_ms"].map(lambda x: list(x)[1:])).explode("ts_gap_ms").dropna()
    gaps["log10_gap"] = np.log10(gaps["ts_gap_ms"].astype(float).clip(lower=0) + 1e-3)
    sizes = smp[["Label", "ts_size"]].explode("ts_size").dropna()
    sizes["size"] = sizes["ts_size"].astype(float)
    flows["log10_len"] = np.log10(flows["seq_len"].clip(lower=1))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.boxplot(data=flows.sample(n=min(len(flows), 300000), random_state=9), x="log10_len", y="Label", order=order, ax=axes[0], showfliers=False)
    axes[0].axvline(np.log10(input_len), ls="--", c="k", lw=1)
    axes[0].set(xlabel="log10(packets per flow)", ylabel="", title=f"(a) Flow length (dashed: deep input length {input_len})")
    sns.boxplot(data=gaps, x="log10_gap", y="Label", order=order, ax=axes[1], showfliers=False)
    axes[1].set(xlabel="log10(inter-arrival gap in ms)", ylabel="", title="(b) Inter-arrival gaps within flows")
    sns.boxplot(data=sizes, x="size", y="Label", order=order, ax=axes[2], showfliers=False)
    axes[2].set(xlabel="TCP payload size (bytes)", ylabel="", title="(c) Payload sizes")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(figs_dir / "data_distributions.png", dpi=180)
    plt.close(fig)


def _build_labeling_reference_assets(tables_dir: Path) -> None:
    label_offset_hours = 3
    protocol_df = pd.DataFrame(
        [
        {
            "field": "timezone_offset_hours",
            "value": str(label_offset_hours),
            "note": "Applied to every attack-window timestamp before label transfer (CIC_LABEL_TIME_OFFSET_HOURS default).",
        },
        {
            "field": "time_match_rule",
            "value": "flow_start <= window_end and flow_end >= window_start",
            "note": "Flow-window overlap rule; not first-packet-only matching.",
        },
        {
            "field": "time_interval_boundaries",
            "value": "inclusive",
            "note": "Both window boundaries are inclusive through <= and >=.",
        },
        {
            "field": "endpoint_match_rule",
            "value": "bidirectional attacker-victim or attacker-only",
            "note": "Rules with victim=None match either endpoint equal to attacker.",
        },
        {
            "field": "label_order_priority",
            "value": "first-to-last LABEL_MAPS order",
            "note": "Later rules can overwrite earlier labels if conditions overlap.",
        },
        ]
    )
    protocol_df.to_csv(tables_dir / "labeling_protocol_reference.csv", index=False)
    _to_latex_table(
        protocol_df,
        tables_dir / "labeling_protocol_reference.tex",
        caption="Label-transfer protocol details used during preprocessing.",
        label="tab:labeling-protocol-reference",
        columns=["field", "value", "note"],
    )

    rows: list[dict[str, object]] = []
    for idx, rule in enumerate(LABEL_MAPS, start=1):
        base_start = pd.Timestamp(rule["start_time"])
        base_end = pd.Timestamp(rule["end_time"])
        shifted_start = base_start + timedelta(hours=label_offset_hours)
        shifted_end = base_end + timedelta(hours=label_offset_hours)
        endpoint_mode = "attacker_only" if rule.get("victim") is None else "attacker_victim_pair"
        rows.append(
        {
            "rule_id": idx,
            "label": str(rule["label"]),
            "sublabel": str(rule["sublabel"]),
            "attacker": str(rule["attacker"]),
            "victim": str(rule["victim"]) if rule.get("victim") is not None else "*",
            "endpoint_mode": endpoint_mode,
            "window_start_base": base_start.strftime("%Y-%m-%d %H:%M:%S"),
            "window_end_base": base_end.strftime("%Y-%m-%d %H:%M:%S"),
            "window_start_shifted": shifted_start.strftime("%Y-%m-%d %H:%M:%S"),
            "window_end_shifted": shifted_end.strftime("%Y-%m-%d %H:%M:%S"),
        }
        )

    schedule_df = pd.DataFrame(rows)
    schedule_df.to_csv(tables_dir / "labeling_schedule_reference.csv", index=False)
    _to_latex_table(
        schedule_df,
        tables_dir / "labeling_schedule_reference.tex",
        caption="Attack-window label map used for transfer to flows (base and +3h shifted windows).",
        label="tab:labeling-schedule-reference",
        columns=[
        "rule_id",
        "label",
        "sublabel",
        "attacker",
        "victim",
        "endpoint_mode",
        "window_start_base",
        "window_end_base",
        "window_start_shifted",
        "window_end_shifted",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate report tables/figures from experiment outputs.")
    parser.add_argument("--experiments-root", default=str(Path(__file__).resolve().parents[1] / "data" / "models" / "experiments" / "fast"))
    parser.add_argument("--report-dir", default=str(Path(__file__).resolve().parents[1] / "docs" / "report"))
    parser.add_argument("--preprocessed-root", default=str(PREPROCESSED_DIR))
    args = parser.parse_args()

    exp_root = Path(args.experiments_root)
    report_dir = Path(args.report_dir)
    preprocessed_root = Path(args.preprocessed_root)
    figs_dir = report_dir / "figures"
    tables_dir = report_dir / "tables"
    figs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = exp_root / "summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(
            f"Missing summary file: {summary_csv}. Run scripts/materialize_summary_from_artifacts.py --experiments-root {exp_root}"
        )

    # Every asset is regenerated; removing old ones prevents the report from silently showing stale results.
    for old in list(figs_dir.glob("*.png")) + list(tables_dir.glob("*.tex")) + list(tables_dir.glob("*.csv")):
        old.unlink()

    summary = ra.normalize_summary(_ensure_summary_columns(pd.read_csv(summary_csv)))
    summary = summary.sort_values(
        ["model", "input_type", "data_scope", "data_day", "imbalance_config", "split_method", "train_fraction", "structured_token_scheme", "training_objective", "truncation_strategy", "macro_f1"],
        ascending=[True, True, True, True, True, True, True, True, True, True, False],
    )
    with_portable_output_dir(summary).to_csv(tables_dir / "summary_for_report.csv", index=False)
    (tables_dir / "experiments_root.tex").write_text(
        f"\\newcommand{{\\ExperimentProfile}}{{{ra.tex_escape(exp_root.name)}}}\n\\newcommand{{\\CompletedRuns}}{{{len(summary)}}}\n",
        encoding="utf-8",
    )

    primary = ra.run_all(summary, exp_root, tables_dir, figs_dir)
    _collect_open_set_and_pairwise_assets(summary, tables_dir, figs_dir)
    _collect_hierarchical_ablation_assets(summary, tables_dir)
    _collect_counterfactual_assets(primary, tables_dir, figs_dir)
    cv_df = _collect_cv_assets(summary)
    if not cv_df.empty:
        cv_df = cv_df.sort_values(["model", "input_type", "best_mean_macro_f1_cv"], ascending=[True, True, False])
        cv_df.to_csv(tables_dir / "cv_model_selection_summary.csv", index=False)
        _to_latex_table(
            cv_df.head(20),
            tables_dir / "cv_model_selection_summary.tex",
            caption="Optional CV/random-search model-selection summary (available runs).",
            label="tab:cv-model-selection-summary",
            columns=["model", "input_type", "variant", "search_model", "cv_folds", "random_search_trials", "best_mean_macro_f1_cv", "best_params_json"],
        )
    _dataset_assets(preprocessed_root=preprocessed_root, tables_dir=tables_dir, figs_dir=figs_dir)
    # Data-driven observations for every result (findings_<key>.tex), written after all CSV assets exist.
    from report_findings import write_findings

    write_findings(tables_dir, primary)
    _build_labeling_reference_assets(tables_dir=tables_dir)

    print(f"Primary runs: {len(primary)}; completed runs in summary: {len(summary)}")
    print(f"Wrote tables to: {tables_dir}")
    print(f"Wrote figures to: {figs_dir}")


if __name__ == "__main__":
    main()
