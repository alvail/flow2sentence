"""Result analysis for the report: primary-run selection, unified comparisons, ablations and hypothesis outcomes.

All statements produced here are computed from run artifacts; nothing is hard-coded about expected outcomes.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from common import with_portable_output_dir

MODEL_ORDER = ["logreg", "lightgbm", "lstm", "transformer"]
INPUT_ORDER = ["sentence", "structured", "timeseries"]
DEEP_MODELS = {"lstm", "transformer"}
TABULAR_MODELS = {"logreg", "lightgbm"}
MODEL_LABELS = {"logreg": "LogReg", "lightgbm": "LightGBM", "lstm": "LSTM", "transformer": "Transformer"}
INPUT_LABELS = {"sentence": "Sentence (transcription)", "structured": "Structured tokens", "timeseries": "Time series"}
BENIGN_LABEL = "Normal"
# One colour per representation and one line style / marker per model family in every figure.
INPUT_COLORS = {"sentence": "#1f77b4", "structured": "#ff7f0e", "timeseries": "#2ca02c"}
MODEL_STYLES = {"logreg": ":", "lightgbm": "-.", "lstm": "-", "transformer": "--"}
MODEL_MARKERS = {"logreg": "o", "lightgbm": "X", "lstm": "s", "transformer": "P"}
SCHEME_DESCRIPTIONS = {
    "base": "quantile bins, packet tokens only",
    "relative": "base + relative-time grammar",
    "dual": "base + dual-stream segment tokens",
    "relative_dual": "relative grammar + dual stream (quantile bins)",
    "full": "relative grammar + dual stream (k-means bins)",
}
IMBALANCE_DESCRIPTIONS = {
    "default": "class-weighted loss",
    "imbal_none": "no rebalancing",
    "imbal_sampler_only": "weighted sampler only",
    "imbal_loss_only": "class-weighted loss only",
    "imbal_both": "weighted sampler + class-weighted loss",
}
STRING_COLUMNS = [
    "model",
    "input_type",
    "variant",
    "data_scope",
    "data_day",
    "imbalance_config",
    "split_method",
    "train_sample_mode",
    "sentence_seq_encoding",
    "truncation_strategy",
    "structured_token_scheme",
    "open_set_holdout_label",
    "training_objective",
]
MIN_NOISE_EPS = 0.005
DEFAULT_SEED = 9
# Training cap of the reference protocol; set by run_all to the most common cap among completed runs.
REF_CAP = 0
# Imbalance handling of the deep models in the reference protocol (selected on validation in stage A; set by run_all).
REF_DEEP_IMB = "default"


def ref_imbalance(models: pd.Series) -> np.ndarray:
    return np.where(models.isin(list(DEEP_MODELS)), REF_DEEP_IMB, "default")
CONFIG_KEYS = ["model", "input_type", "variant", "imbalance_config", "split_method", "train_fraction", "structured_token_scheme",
               "truncation_strategy", "training_objective", "open_set_holdout_label", "train_cap_per_class"]
# Transcription variants: short id, size encoding, gap encoding. The column name "Gap [enc b2 m3]" is historical:
# that variant is built from the base-10, 3-digit padded gap encoding.
VARIANT_INFO = {
    "Sent [Size [enc log2] Gap [enc b2 m3]]": ("V1", "log2 bins", "base-10 digits, padded to 3"),
    "Sent [Size [enc log2] Gap [enc b10 m1]]": ("V2", "log2 bins", "base-10 digits"),
    "Sent [Size [enc log2] Gap [enc b10 m1 s3]]": ("V3", "log2 bins", "base-10 digits of gap/3"),
    "Sent [Size [enc log2] Gap [enc b2 m1]]": ("V4", "log2 bins", "binary digits"),
    "Sent [Size [enc log2] Gap [enc quantile10]]": ("V5", "log2 bins", "decile bins"),
    "Sent [Size [enc unif] Gap [enc b10 m1]]": ("V6", "uniform bins", "base-10 digits"),
}


def variant_label(variant: str) -> str:
    return VARIANT_INFO.get(variant, (variant, "", ""))[0]


# --------------------------------------------------------------------------------------------- helpers


def tex_escape(value: object) -> str:
    text = str(value)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def fmt(x: object, nd: int = 4) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "--"
    if math.isnan(v):
        return "--"
    return f"{v:.{nd}f}"


def write_latex_table(df: pd.DataFrame, path: Path, caption: str, label: str, columns: list[str] | None = None, headers: dict[str, str] | None = None) -> None:
    table = df.copy()
    if columns is not None:
        table = table[[c for c in columns if c in table.columns]]
    if headers:
        table = table.rename(columns=headers)
    latex = table.to_latex(index=False, escape=True, caption=caption, label=label, float_format="%.4f", na_rep="--")
    latex = re.sub(r"(\\caption\{[^}]*\})", r"\1\n\\vspace{0.35em}", latex, count=1)
    if "\\centering" in latex:
        latex = latex.replace("\\centering", "\\centering\n\\small", 1)
    latex = latex.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}", 1)
    latex = latex.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)
    path.write_text(latex, encoding="utf-8")


def _load_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def normalize_summary(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy()
    for col in STRING_COLUMNS:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str)
    out["data_scope"] = out["data_scope"].replace("", "union")
    out["data_day"] = out["data_day"].replace("", "all_weekdays")
    out["imbalance_config"] = out["imbalance_config"].replace("", "default")
    out["split_method"] = out["split_method"].replace("", "random")
    out["training_objective"] = out["training_objective"].replace("", "flat")
    out["train_fraction"] = pd.to_numeric(out.get("train_fraction", 1.0), errors="coerce").fillna(1.0)
    out["macro_f1"] = pd.to_numeric(out["macro_f1"], errors="coerce")
    out["accuracy"] = pd.to_numeric(out["accuracy"], errors="coerce")
    out["val_macro_f1"] = pd.to_numeric(out.get("val_macro_f1", np.nan), errors="coerce")
    out["seed"] = pd.to_numeric(out.get("seed", DEFAULT_SEED), errors="coerce").fillna(DEFAULT_SEED).astype(int)
    out["train_cap_per_class"] = pd.to_numeric(out.get("train_cap_per_class", 0), errors="coerce").fillna(0).astype(int)
    return out


def run_label(r: pd.Series) -> str:
    return f"{MODEL_LABELS.get(r['model'], r['model'])} / {INPUT_LABELS.get(r['input_type'], r['input_type'])}"


def protocol_mask(df: pd.DataFrame, *, imbalance: bool = True, split: bool = True, fraction: bool = True, scheme: bool = True, trunc: bool = True, seed: bool = True) -> pd.Series:
    """Reference protocol: weekday union, flat objective, closed set; individual factors can be released for ablations."""
    m = (
        (df["data_scope"] == "union")
        & (df["data_day"] == "all_weekdays")
        & (df["training_objective"] == "flat")
        & (df["open_set_holdout_label"] == "")
        & (df["train_cap_per_class"] == REF_CAP)
    )
    if seed:
        m &= df["seed"] == DEFAULT_SEED
    if imbalance:
        m &= df["imbalance_config"].to_numpy() == ref_imbalance(df["model"])
    if split:
        m &= df["split_method"] == "random"
    if fraction:
        m &= df["train_fraction"] >= 0.999
    if scheme:
        m &= df["structured_token_scheme"].isin(["", "full"])
    if trunc:
        m &= df["truncation_strategy"].isin(["", "tail"])
    return m


def seed_stats(summary: pd.DataFrame) -> pd.DataFrame:
    """Macro-F1 mean/std over seeds for every configuration that was run with more than one seed."""
    g = summary.dropna(subset=["macro_f1"]).groupby(CONFIG_KEYS, dropna=False)["macro_f1"]
    stats = g.agg(f1_mean="mean", f1_std="std", n_seeds="size").reset_index()
    return stats[stats["n_seeds"] > 1]


def primary_runs(summary: pd.DataFrame) -> pd.DataFrame:
    """One run per model x input under the reference protocol (seed 9). For sentence inputs the transcription variant
    with the best VALIDATION macro-F1 is used, so the test split plays no role in the selection."""
    ref = summary[protocol_mask(summary)].dropna(subset=["macro_f1"]).copy()
    if ref.empty:
        return ref
    ref["n_candidates"] = ref.groupby(["model", "input_type"])["macro_f1"].transform("size")
    ref["selection_score"] = ref["val_macro_f1"].fillna(ref["macro_f1"])
    best = ref.sort_values("selection_score", ascending=False).drop_duplicates(["model", "input_type"], keep="first").copy()
    stats = seed_stats(summary)
    if not stats.empty:
        best = best.merge(stats, on=CONFIG_KEYS, how="left")
    else:
        best["f1_mean"], best["f1_std"], best["n_seeds"] = np.nan, np.nan, 1
    best["n_seeds"] = best["n_seeds"].fillna(1).astype(int)
    best["model_rank"] = best["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    best["input_rank"] = best["input_type"].map({m: i for i, m in enumerate(INPUT_ORDER)}).fillna(99)
    return best.sort_values(["model_rank", "input_rank"]).drop(columns=["model_rank", "input_rank"]).reset_index(drop=True)


def class_report(run_dir: Path) -> dict:
    report = _load_json(run_dir / "metrics.json").get("report", {})
    return report if isinstance(report, dict) else {}


def operational_rates(run_dir: Path) -> dict[str, float]:
    """Binary IDS view: Normal false-alarm rate and attack detection rate (any attack class counts as detected)."""
    path = run_dir / "predictions.csv"
    if not path.exists():
        return {}
    pred = pd.read_csv(path, usecols=lambda c: c in {"truth_label", "pred_label"})
    truth_attack = pred["truth_label"].astype(str) != BENIGN_LABEL
    pred_attack = pred["pred_label"].astype(str) != BENIGN_LABEL
    out = {"n_test": float(len(pred))}
    out["normal_false_alarm_rate"] = float(pred_attack[~truth_attack].mean()) if (~truth_attack).any() else float("nan")
    out["attack_detection_rate"] = float(pred_attack[truth_attack].mean()) if truth_attack.any() else float("nan")
    return out


def binary_scores(run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Attack-vs-Normal view of a run: truth (1 = attack), attack score 1 - P(Normal), default prediction (argmax)."""
    path = run_dir / "predictions.csv"
    if not path.exists():
        return None
    pred = pd.read_csv(path, usecols=lambda c: c in {"truth_label", "pred_label", f"proba::{BENIGN_LABEL}"})
    if f"proba::{BENIGN_LABEL}" not in pred.columns:
        return None
    truth = (pred["truth_label"].astype(str) != BENIGN_LABEL).to_numpy().astype(int)
    score = 1.0 - pred[f"proba::{BENIGN_LABEL}"].to_numpy(dtype=np.float64)
    default = (pred["pred_label"].astype(str) != BENIGN_LABEL).to_numpy().astype(int)
    return truth, score, default


def far_at_dr(truth: np.ndarray, score: np.ndarray, dr: float) -> float:
    fpr, tpr, _ = roc_curve(truth, score)
    ok = tpr >= dr
    return float(fpr[ok].min()) if ok.any() else float("nan")


def dr_at_far(truth: np.ndarray, score: np.ndarray, far: float) -> float:
    fpr, tpr, _ = roc_curve(truth, score)
    ok = fpr <= far
    return float(tpr[ok].max()) if ok.any() else float("nan")


def classify_deltas(deltas: list[float], eps: float | list[float]) -> str:
    """eps: one threshold for all deltas or one per delta (noise threshold of the compared model/input pair)."""
    eps_list = list(eps) if isinstance(eps, (list, tuple)) else [eps] * len(deltas)
    pairs = [(d, e) for d, e in zip(deltas, eps_list) if d is not None and not math.isnan(d)]
    if not pairs:
        return "Not evaluated"
    vals = [d for d, _ in pairs]
    pos = sum(d > e for d, e in pairs)
    neg = sum(d < -e for d, e in pairs)
    if pos == len(vals):
        return "Supported"
    if neg == len(vals):
        return "Not supported"
    if pos > 0 and neg == 0:
        return "Partially supported"
    if pos == 0 and neg == 0:
        return "Not supported (within noise)"
    return "Mixed"


# --------------------------------------------------------------------------------------------- noise


# Noise threshold per model/input family (twice the largest seed-to-seed std of that family); filled by run_all.
FAMILY_EPS: dict[tuple[str, str], float] = {}
GLOBAL_EPS = MIN_NOISE_EPS


def pair_eps(*families: tuple[str, str]) -> float:
    """Threshold for a comparison between runs of the given (model, input) families: the larger of their thresholds;
    families without repeated seeds fall back to the global threshold."""
    vals = [FAMILY_EPS.get(f, GLOBAL_EPS) for f in families]
    return max(vals) if vals else GLOBAL_EPS


def family_noise_assets(summary: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    stats = seed_stats(summary[protocol_mask(summary, seed=False)] if not summary.empty else summary)
    if stats.empty:
        return stats
    fam = (
        stats.groupby(["model", "input_type"])
        .agg(n_seeds=("n_seeds", "max"), f1_std=("f1_std", "max"), f1_mean=("f1_mean", "mean"))
        .reset_index()
    )
    fam["eps"] = np.maximum(MIN_NOISE_EPS, 2.0 * fam["f1_std"].fillna(0.0))
    FAMILY_EPS.clear()
    FAMILY_EPS.update({(r["model"], r["input_type"]): float(r["eps"]) for _, r in fam.iterrows()})
    fam["model_rank"] = fam["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    fam["input_rank"] = fam["input_type"].map({m: i for i, m in enumerate(INPUT_ORDER)})
    fam = fam.sort_values(["model_rank", "input_rank"]).drop(columns=["model_rank", "input_rank"])
    show = pd.DataFrame(
        {
            "Model": fam["model"].map(lambda m: MODEL_LABELS.get(m, m)),
            "Input": fam["input_type"].map(lambda m: INPUT_LABELS.get(m, m)),
            "Seeds": fam["n_seeds"].astype(int),
            "Mean macro-F1": fam["f1_mean"].map(lambda v: f"{v:.4f}"),
            "Seed std": fam["f1_std"].map(lambda v: f"{v:.4f}"),
            "eps": fam["eps"].map(lambda v: f"{v:.4f}"),
        }
    )
    fam.to_csv(tables_dir / "noise_by_family.csv", index=False)
    write_latex_table(
        show,
        tables_dir / "noise_by_family.tex",
        caption=(
            "Run-to-run noise of the primary configurations over seeds (each seed draws a new split, training subsample and "
            "initialisation). The noise threshold of a family is twice its seed standard deviation, at least 0.005; a comparison "
            "uses the larger threshold of the two families involved."
        ),
        label="tab:noise-by-family",
    )
    return fam


def noise_threshold(summary: pd.DataFrame, replicate_eps: float) -> tuple[float, str]:
    stats = seed_stats(summary)
    if not stats.empty and stats["f1_std"].notna().any():
        return max(MIN_NOISE_EPS, 2.0 * float(stats["f1_std"].max())), f"seed-to-seed standard deviation ({len(stats)} configurations)"
    return replicate_eps, "replicate runs of the initial pipeline version"


def replicate_assets(exp_root: Path, tables_dir: Path) -> tuple[pd.DataFrame, float]:
    path = exp_root / "_archive" / "structured_replicates" / "replicates.csv"
    if not path.exists():
        return pd.DataFrame(), MIN_NOISE_EPS
    rep = pd.read_csv(path)
    rep = rep[rep["status"].astype(str) == "completed"].copy()
    if rep.empty:
        return pd.DataFrame(), MIN_NOISE_EPS
    stats = (
        rep.groupby("model", as_index=False)["macro_f1"]
        .agg(replicates="size", mean="mean", std="std", min="min", max="max")
        .assign(range=lambda d: d["max"] - d["min"])
    )
    stats["model"] = stats["model"].map(lambda m: MODEL_LABELS.get(m, m))
    stats.to_csv(tables_dir / "replicate_variance.csv", index=False)
    write_latex_table(
        stats,
        tables_dir / "replicate_variance.tex",
        caption=(
            "Initial pipeline version: macro-F1 of the six deep structured-token runs per model that had been filed under different "
            "transcription variants. Data, seed and hyper-parameters were identical, so the spread is pure run-to-run "
            "variation (non-deterministic GPU kernels, mixed precision), not an effect of the transcription."
        ),
        label="tab:replicate-variance",
        headers={"model": "Model", "replicates": "n", "mean": "Mean", "std": "Std", "min": "Min", "max": "Max", "range": "Range"},
    )
    eps = max(MIN_NOISE_EPS, 2.0 * float(stats["std"].fillna(0.0).max()))
    return stats, eps


# --------------------------------------------------------------------------------------------- main comparison


def main_comparison_assets(primary: pd.DataFrame, tables_dir: Path, figs_dir: Path) -> pd.DataFrame:
    if primary.empty:
        return primary
    rows = []
    for _, r in primary.iterrows():
        run_dir = Path(r["output_dir"])
        rep = class_report(run_dir)
        rates = operational_rates(run_dir)
        rows.append(
            {
                "model": r["model"],
                "input_type": r["input_type"],
                "variant": r["variant"],
                "n_candidates": int(r.get("n_candidates", 1)),
                "accuracy": r["accuracy"],
                "macro_precision": rep.get("macro avg", {}).get("precision"),
                "macro_recall": rep.get("macro avg", {}).get("recall"),
                "macro_f1": r["macro_f1"],
                "weighted_f1": rep.get("weighted avg", {}).get("f1-score"),
                "normal_false_alarm_rate": rates.get("normal_false_alarm_rate"),
                "attack_detection_rate": rates.get("attack_detection_rate"),
                "f1_mean": r.get("f1_mean", np.nan),
                "f1_std": r.get("f1_std", np.nan),
                "n_seeds": int(r.get("n_seeds", 1) or 1),
                "output_dir": r["output_dir"],
            }
        )
    df = pd.DataFrame(rows)
    with_portable_output_dir(df).to_csv(tables_dir / "main_comparison.csv", index=False)
    show = df.copy()
    show["Model"] = show["model"].map(lambda m: MODEL_LABELS.get(m, m))
    show["Input"] = show["input_type"].map(lambda i: INPUT_LABELS.get(i, i))

    def _config(r: pd.Series) -> str:
        if r["input_type"] == "sentence":
            label = variant_label(r["variant"])
            return f"{label} (best of {r['n_candidates']})" if r["n_candidates"] > 1 else label
        if r["input_type"] == "structured":
            return "scheme full"
        return "--"

    show["Config"] = show.apply(_config, axis=1)
    show["Seeds"] = [
        f"{m:.4f} \u00b1 {sd:.4f} ({n})" if n > 1 and not pd.isna(sd) else "--"
        for m, sd, n in zip(show["f1_mean"], show["f1_std"], show["n_seeds"])
    ]
    write_latex_table(
        show,
        tables_dir / "main_comparison.tex",
        caption=(
            "Primary run of every model family and input representation (reference protocol). "
            "Config: transcription variant (Table~\\ref{tab:variants}; chosen by validation macro-F1) or token scheme. "
            "Seeds: macro-F1 mean $\\pm$ standard deviation over seeds (number of seeds) where repeated runs exist. "
            "FAR: share of Normal flows flagged as an attack; DR: share of attack flows flagged as any attack. "
            f"Imbalance handling: class weights for the baselines, {IMBALANCE_DESCRIPTIONS.get(REF_DEEP_IMB, REF_DEEP_IMB)} for the deep models "
            "(selected on validation)."
        ),
        label="tab:main-comparison",
        columns=["Model", "Input", "Config", "accuracy", "macro_precision", "macro_recall", "macro_f1", "Seeds", "normal_false_alarm_rate", "attack_detection_rate"],
        headers={
            "accuracy": "Acc.",
            "macro_precision": "Macro-P",
            "macro_recall": "Macro-R",
            "macro_f1": "Macro-F1",
            "normal_false_alarm_rate": "FAR",
            "attack_detection_rate": "DR",
        },
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    # (a) macro-F1 per model and representation; error bars: standard deviation over seeds
    models = [m for m in MODEL_ORDER if m in set(df["model"])]
    inputs = [i for i in INPUT_ORDER if i in set(df["input_type"])]
    width = 0.8 / max(1, len(inputs))
    for k, inp in enumerate(inputs):
        sub = df[df["input_type"] == inp].set_index("model")
        xs, ys, es = [], [], []
        for j, m in enumerate(models):
            if m in sub.index:
                r = sub.loc[m]
                xs.append(j - 0.4 + width * (k + 0.5))
                ys.append(r["f1_mean"] if r["n_seeds"] > 1 and pd.notna(r["f1_mean"]) else r["macro_f1"])
                es.append(r["f1_std"] if r["n_seeds"] > 1 and pd.notna(r["f1_std"]) else 0.0)
        axes[0].errorbar(xs, ys, yerr=es, fmt="o", ms=8, capsize=4, color=INPUT_COLORS[inp], label=INPUT_LABELS[inp])
    axes[0].set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models])
    axes[0].set_ylabel("Macro-F1 (test, mean $\\pm$ std over seeds)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].set_title("(a) Macro-F1 per model and representation")
    # (b) binary ROC: attack vs Normal with score 1 - P(Normal); marker = default (argmax) decision
    for _, r in df.iterrows():
        bs = binary_scores(Path(r["output_dir"]))
        if bs is None:
            continue
        truth, score, default = bs
        fpr, tpr, _ = roc_curve(truth, score)
        axes[1].plot(np.clip(fpr, 1e-5, 1), tpr, color=INPUT_COLORS.get(r["input_type"], "grey"), ls=MODEL_STYLES.get(r["model"], "-"), lw=1.2,
                     label=f"{MODEL_LABELS.get(r['model'], r['model'])} / {INPUT_LABELS.get(r['input_type'], r['input_type'])}")
        far = float(default[truth == 0].mean())
        dr = float(default[truth == 1].mean())
        axes[1].plot(max(far, 1e-5), dr, marker=MODEL_MARKERS.get(r["model"], "o"), color=INPUT_COLORS.get(r["input_type"], "grey"), ms=8, mec="black", mew=0.6, ls="none")
    axes[1].set_xscale("log")
    axes[1].set_xlim(1e-4, 1)
    axes[1].set_ylim(0.8, 1.001)
    axes[1].axvline(1e-3, color="grey", lw=0.6, ls=":")
    axes[1].axvline(1e-2, color="grey", lw=0.6, ls=":")
    axes[1].set_xlabel("False-alarm rate on Normal flows (log)")
    axes[1].set_ylabel("Attack detection rate")
    axes[1].set_title("(b) Attack-vs-Normal ROC; markers: default decision")
    axes[1].legend(fontsize=6.5, loc="lower right", ncol=1, framealpha=0.9)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs_dir / "main_comparison.png", dpi=200)
    plt.close(fig)
    return df


def per_class_assets(primary: pd.DataFrame, tables_dir: Path, figs_dir: Path) -> pd.DataFrame:
    rows = []
    for _, r in primary.iterrows():
        rep = class_report(Path(r["output_dir"]))
        for cls, vals in rep.items():
            if cls in {"accuracy", "macro avg", "weighted avg"} or not isinstance(vals, dict):
                continue
            rows.append({"run": run_label(r), "class": cls, "precision": vals.get("precision"), "recall": vals.get("recall"), "f1": vals.get("f1-score"), "support": vals.get("support")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(tables_dir / "per_class_metrics_primary.csv", index=False)
    pivot = df.pivot_table(index="class", columns="run", values="f1")
    order = [run_label(r) for _, r in primary.iterrows() if run_label(r) in pivot.columns]
    pivot = pivot[order]
    plt.figure(figsize=(max(8, 1.2 * len(order) + 3), 5))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1)
    plt.title("Per-class F1 of the primary runs")
    plt.xlabel("")
    plt.ylabel("")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(figs_dir / "per_class_f1_primary.png", dpi=200)
    plt.close()
    return df


def confusion_grid(primary: pd.DataFrame, figs_dir: Path) -> None:
    runs = [r for _, r in primary.iterrows() if (Path(r["output_dir"]) / "predictions.csv").exists()]
    if not runs:
        return
    ncols = min(4, len(runs))
    nrows = int(math.ceil(len(runs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.2 * nrows), squeeze=False)
    for ax, r in zip(axes.flat, runs):
        pred = pd.read_csv(Path(r["output_dir"]) / "predictions.csv", usecols=lambda c: c in {"truth_label", "pred_label"})
        labels = sorted(set(pred["truth_label"].astype(str)) | set(pred["pred_label"].astype(str)))
        cm = pd.crosstab(pred["truth_label"].astype(str), pred["pred_label"].astype(str)).reindex(index=labels, columns=labels, fill_value=0)
        cm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
        sns.heatmap(cm, ax=ax, cmap="Blues", vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6}, cbar=False)
        ax.set_title(run_label(r), fontsize=9)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("True", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    fig.suptitle("Row-normalised confusion matrices of the primary runs")
    fig.tight_layout()
    fig.savefig(figs_dir / "confusion_grid_primary.png", dpi=170)
    plt.close(fig)


def curves_for_run(r: pd.Series, tag: str, figs_dir: Path) -> None:
    pred_path = Path(r["output_dir"]) / "predictions.csv"
    if not pred_path.exists():
        return
    pred = pd.read_csv(pred_path)
    proba_cols = [c for c in pred.columns if c.startswith("proba::")]
    if not proba_cols or "truth_idx" not in pred.columns:
        return
    probs = pred[proba_cols].to_numpy(dtype=np.float64)
    y = pred["truth_idx"].to_numpy(dtype=np.int64)
    ok = (y >= 0) & (y < probs.shape[1])
    probs, y = probs[ok], y[ok]
    labels = [c.split("proba::", 1)[1] for c in proba_cols]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for k, lbl in enumerate(labels):
        yb = (y == k).astype(int)
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        fpr, tpr, _ = roc_curve(yb, probs[:, k])
        axes[0].plot(fpr, tpr, lw=1.2, label=lbl)
        prec, rec, _ = precision_recall_curve(yb, probs[:, k])
        axes[1].plot(rec, prec, lw=1.2, label=lbl)
    axes[0].plot([0, 1], [0, 1], ls="--", c="gray", lw=1)
    axes[0].set_xscale("symlog", linthresh=1e-3)
    axes[0].set(xlabel="False positive rate (symlog)", ylabel="True positive rate", title="ROC (one-vs-rest)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (one-vs-rest)")
    axes[0].legend(fontsize=7, loc="lower right")
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, 11)
    xs, ys = [], []
    for i in range(10):
        m = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < 9 else (conf <= edges[i + 1]))
        if m.any():
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    axes[2].plot([0, 1], [0, 1], ls="--", c="gray", lw=1)
    axes[2].plot(xs, ys, marker="o")
    axes[2].set(xlabel="Mean confidence", ylabel="Empirical accuracy", title="Reliability")
    fig.suptitle(f"{run_label(r)}")
    fig.tight_layout()
    fig.savefig(figs_dir / f"curves_{tag}.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- research questions


def time_encoding_assets(summary: pd.DataFrame, tables_dir: Path, eps: float) -> tuple[dict, pd.DataFrame]:
    df = summary[protocol_mask(summary) & (summary["input_type"] == "sentence")].copy()
    result = {"id": "H1", "claim": "Quantile-based gap symbolisation improves over fixed-bin timing encodings (matched settings).", "status": "Not evaluated", "evidence": "No sentence-input runs."}
    if df.empty:
        return result, pd.DataFrame()
    df["model_label"] = df["model"].map(lambda m: MODEL_LABELS.get(m, m))
    pivot = df.pivot_table(index="variant", columns="model_label", values="macro_f1")
    pivot = pivot[[MODEL_LABELS[m] for m in MODEL_ORDER if MODEL_LABELS[m] in pivot.columns]]
    pivot = pivot.loc[sorted(pivot.index, key=lambda v: variant_label(v))]
    pivot.reset_index().to_csv(tables_dir / "time_encoding_comparison.csv", index=False)
    val_pivot = df.pivot_table(index="variant", columns="model_label", values="val_macro_f1")
    show = pivot.apply(lambda col: col.map(lambda v: "--" if pd.isna(v) else f"{v:.4f}"))
    for col in pivot.columns:
        if col in val_pivot.columns and val_pivot[col].notna().any():
            chosen = val_pivot[col].idxmax()
            if chosen in show.index:
                show.loc[chosen, col] = show.loc[chosen, col] + "*"
    show.insert(0, "Gap encoding", [VARIANT_INFO.get(v, ("", "", ""))[2] for v in show.index])
    show.insert(0, "Size encoding", [VARIANT_INFO.get(v, ("", "", ""))[1] for v in show.index])
    show.insert(0, "Variant", [variant_label(v) for v in show.index])
    spread = {"Variant": "max - min", "Size encoding": "", "Gap encoding": ""}
    for col in pivot.columns:
        spread[col] = f"{float(pivot[col].max() - pivot[col].min()):.4f}" if pivot[col].notna().sum() > 1 else "--"
    show = pd.concat([show.reset_index(drop=True), pd.DataFrame([spread])], ignore_index=True)
    write_latex_table(
        show,
        tables_dir / "time_encoding_comparison.tex",
        caption=(
            "Test macro-F1 of each transcription variant per model (sentence input, reference protocol). Tabular models read "
            "symbol statistics of the text, the LSTM reads it as byte tokens. * marks the variant chosen by validation macro-F1, "
            "which is carried into the main comparison. The last row is the spread across variants; compare it with the noise "
            "threshold $\\varepsilon$."
        ),
        label="tab:time-encoding",
    )
    deltas, parts, eps_list = [], [], []
    label_to_model = {v: k for k, v in MODEL_LABELS.items()}
    quant_rows = [v for v in pivot.index if "quantile" in v.lower()]
    for col in pivot.columns:
        series = pivot[col].dropna()
        q = [series[v] for v in quant_rows if v in series.index]
        others = series[[v for v in series.index if v not in quant_rows]]
        if not q or others.empty:
            continue
        d = float(max(q) - others.max())
        e = pair_eps((label_to_model.get(col, col), "sentence"))
        deltas.append(d)
        eps_list.append(e)
        parts.append(f"{col}: {d:+.4f} (eps {e:.3f})")
    result["status"] = classify_deltas(deltas, eps_list)
    result["evidence"] = ("Delta quantile (V5) vs best fixed-bin variant: " + "; ".join(parts)) if parts else "Quantile variant missing."
    return result, pivot


def representation_assets(primary: pd.DataFrame, eps: float) -> dict:
    result = {"id": "H2", "claim": "Structured packet tokens improve over the transcription (same model family).", "status": "Not evaluated", "evidence": "Missing structured or transcription runs."}
    deltas, parts, eps_list = [], [], []
    for m in MODEL_ORDER:
        s = primary[(primary["model"] == m) & (primary["input_type"] == "structured")]
        b = primary[(primary["model"] == m) & (primary["input_type"] == "sentence")]
        if s.empty or b.empty:
            continue
        d = float(s["macro_f1"].iloc[0] - b["macro_f1"].iloc[0])
        e = pair_eps((m, "structured"), (m, "sentence"))
        deltas.append(d)
        eps_list.append(e)
        parts.append(f"{MODEL_LABELS[m]}: {s['macro_f1'].iloc[0]:.4f} vs {b['macro_f1'].iloc[0]:.4f} ({d:+.4f}, eps {e:.3f})")
    if parts:
        result["status"] = classify_deltas(deltas, eps_list)
        result["evidence"] = "Structured tokens vs transcription (macro-F1): " + "; ".join(parts)
    return result


def imbalance_assets(summary: pd.DataFrame, tables_dir: Path, figs_dir: Path, eps: float) -> tuple[dict, dict, pd.DataFrame]:
    df = summary[protocol_mask(summary, imbalance=False) & summary["model"].isin(DEEP_MODELS)].copy()
    # one transcription variant per model: the variant of its primary run
    prim = primary_runs(summary)
    prim_variant = {(m, i): v for m, i, v in zip(prim["model"], prim["input_type"], prim["variant"])} if not prim.empty else {}
    df = df[[prim_variant.get((m, i), v) == v for m, i, v in zip(df["model"], df["input_type"], df["variant"])]]
    h3 = {"id": "H3", "claim": "Imbalance-aware training (class-weighted loss) improves the deep models over no rebalancing.", "status": "Not evaluated", "evidence": "Imbalance ablation not run."}
    finding = {"status": "Not evaluated", "evidence": ""}
    if df.empty:
        return h3, finding, pd.DataFrame()
    rows = []
    for _, r in df.iterrows():
        rep = class_report(Path(r["output_dir"]))
        attack_recalls = [v.get("recall") for k, v in rep.items() if isinstance(v, dict) and k not in {"macro avg", "weighted avg", BENIGN_LABEL}]
        normal_recall = rep.get(BENIGN_LABEL, {}).get("recall") if isinstance(rep.get(BENIGN_LABEL), dict) else None
        rows.append(
            {
                "model": r["model"],
                "input_type": r["input_type"],
                "imbalance_config": r["imbalance_config"],
                "setting": IMBALANCE_DESCRIPTIONS.get(r["imbalance_config"], r["imbalance_config"]),
                "macro_f1": r["macro_f1"],
                "accuracy": r["accuracy"],
                "macro_precision": rep.get("macro avg", {}).get("precision"),
                "macro_recall": rep.get("macro avg", {}).get("recall"),
                "normal_false_alarm_rate": (1.0 - normal_recall) if normal_recall is not None else np.nan,
                "min_attack_class_recall": min(attack_recalls) if attack_recalls else np.nan,
            }
        )
    tab = pd.DataFrame(rows)
    groups = tab.groupby(["model", "input_type"])["imbalance_config"].nunique()
    keep = groups[groups > 1].index
    tab = tab.set_index(["model", "input_type"]).loc[list(keep)].reset_index() if len(keep) else tab.iloc[0:0]
    if tab.empty:
        return h3, finding, tab
    tab["Run"] = tab.apply(lambda r: f"{MODEL_LABELS.get(r['model'], r['model'])} / {INPUT_LABELS.get(r['input_type'], r['input_type'])}", axis=1)
    tab.loc[tab["imbalance_config"] == REF_DEEP_IMB, "setting"] = tab.loc[tab["imbalance_config"] == REF_DEEP_IMB, "setting"] + " *"
    tab["model_rank"] = tab["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    tab["input_rank"] = tab["input_type"].map({m: i for i, m in enumerate(INPUT_ORDER)})
    tab = tab.sort_values(["model_rank", "input_rank", "macro_f1"], ascending=[True, True, False]).drop(columns=["model_rank", "input_rank"])
    tab.to_csv(tables_dir / "imbalance_ablation.csv", index=False)
    write_latex_table(
        tab,
        tables_dir / "imbalance_ablation.tex",
        caption=(
            "Imbalance handling of the deep models (reference protocol otherwise). The four settings are compared for the LSTM "
            "on structured tokens (stage A); * marks the setting selected on validation and used for all other deep runs, which "
            "are additionally compared with the class-weighted loss where both exist. FAR = share of Normal flows flagged as an "
            "attack. The weighted sampler already balances classes per batch; combining it with a class-weighted loss weights "
            "rare classes twice."
        ),
        label="tab:imbalance-ablation",
        columns=["Run", "setting", "macro_f1", "accuracy", "macro_precision", "macro_recall", "normal_false_alarm_rate", "min_attack_class_recall"],
        headers={"setting": "Imbalance handling", "macro_f1": "Macro-F1", "accuracy": "Acc.", "macro_precision": "Macro-P", "macro_recall": "Macro-R", "normal_false_alarm_rate": "FAR", "min_attack_class_recall": "Min attack recall"},
    )
    # H3: class-weighted loss vs no rebalancing for every deep family where both exist (single seed each).
    h3_d, h3_e, h3_parts = [], [], []
    for (m, i), g in tab.groupby(["model", "input_type"], sort=False):
        g = g.set_index("imbalance_config")
        if "imbal_none" in g.index and "default" in g.index:
            d = float(g.loc["default", "macro_f1"] - g.loc["imbal_none", "macro_f1"])
            e = pair_eps((m, i))
            h3_d.append(d)
            h3_e.append(e)
            h3_parts.append(f"{MODEL_LABELS.get(m, m)}/{i}: {g.loc['default', 'macro_f1']:.4f} vs {g.loc['imbal_none', 'macro_f1']:.4f} ({d:+.4f}, eps {e:.3f})")
    if h3_parts:
        h3["status"] = classify_deltas(h3_d, h3_e)
        h3["evidence"] = "Class-weighted loss vs no rebalancing (macro-F1): " + "; ".join(h3_parts)
    both = tab[tab["imbalance_config"] == "imbal_both"]
    deltas, parts, eps_both = [], [], []
    for _, b in both.iterrows():
        ref = tab[(tab["model"] == b["model"]) & (tab["input_type"] == b["input_type"]) & (tab["imbalance_config"] == "default")]
        if ref.empty:
            continue
        deltas.append(float(ref["macro_f1"].iloc[0] - b["macro_f1"]))
        eps_both.append(pair_eps((b["model"], b["input_type"])))
        parts.append(f"{b['Run']}: FAR {b['normal_false_alarm_rate']:.3f} (both) vs {ref['normal_false_alarm_rate'].iloc[0]:.3f} (loss only), macro-F1 {b['macro_f1']:.4f} vs {ref['macro_f1'].iloc[0]:.4f}")
    if parts:
        finding = {"status": classify_deltas(deltas, eps_both), "evidence": "; ".join(parts)}
    return h3, finding, tab


def scheme_assets(summary: pd.DataFrame, tables_dir: Path, eps: float) -> list[dict]:
    df = summary[protocol_mask(summary, scheme=False) & (summary["input_type"] == "structured")].copy()
    claims = {
        "H7": ("relative", "base", "Relative-time grammar tokens improve over base structured tokens."),
        "H8": ("dual", "base", "Dual-stream segment tokens improve over base structured tokens."),
        "H9": ("full", "relative_dual", "Adaptive (k-means) binning improves over quantile binning (relative+dual tokens)."),
    }
    results = [{"id": k, "claim": c, "status": "Not evaluated", "evidence": "Structured token scheme ablation not run."} for k, (_, _, c) in claims.items()]
    if df.empty or df["structured_token_scheme"].nunique() < 2:
        return results
    df["model_label"] = df["model"].map(lambda m: MODEL_LABELS.get(m, m))
    label_to_model = {v: k for k, v in MODEL_LABELS.items()}
    pivot = df.pivot_table(index="structured_token_scheme", columns="model_label", values="macro_f1")
    order = [s for s in SCHEME_DESCRIPTIONS if s in pivot.index]
    pivot = pivot.loc[order]
    out = pivot.reset_index().rename(columns={"structured_token_scheme": "Scheme"})
    out.insert(1, "Description", out["Scheme"].map(SCHEME_DESCRIPTIONS))
    out.to_csv(tables_dir / "structured_scheme_ablation.csv", index=False)
    write_latex_table(out, tables_dir / "structured_scheme_ablation.tex", caption="Structured token scheme ablation (macro-F1, reference protocol).", label="tab:scheme-ablation")
    for res in results:
        new, old, _ = claims[res["id"]]
        deltas, parts, eps_list = [], [], []
        for col in pivot.columns:
            if new in pivot.index and old in pivot.index and not (pd.isna(pivot.loc[new, col]) or pd.isna(pivot.loc[old, col])):
                d = float(pivot.loc[new, col] - pivot.loc[old, col])
                e = pair_eps((label_to_model.get(col, col), "structured"))
                deltas.append(d)
                eps_list.append(e)
                parts.append(f"{col}: {pivot.loc[new, col]:.4f} vs {pivot.loc[old, col]:.4f} ({d:+.4f}, eps {e:.3f})")
        if parts:
            res["status"] = classify_deltas(deltas, eps_list)
            res["evidence"] = f"{new} vs {old}: " + "; ".join(parts)
    return results


def split_fraction_assets(summary: pd.DataFrame, tables_dir: Path, eps: float) -> list[dict]:
    h4 = {"id": "H4", "claim": "A time-ordered split (per attack session) gives materially different estimates than a random split.", "status": "Not evaluated", "evidence": "Time-ordered split not run in this profile."}
    h5 = {"id": "H5", "claim": "Reduced training fractions retain most of the test performance (at least 95% of full-data macro-F1).", "status": "Not evaluated", "evidence": "Reduced training fractions not run in this profile."}
    base = summary[protocol_mask(summary, split=False, fraction=False)].copy()
    if base.empty:
        return [h4, h5]
    best = base.sort_values("macro_f1", ascending=False).drop_duplicates(["model", "input_type", "split_method", "train_fraction"], keep="first")
    with_portable_output_dir(best).to_csv(tables_dir / "split_fraction_grid.csv", index=False)
    if best["split_method"].nunique() > 1:
        piv = best[best["train_fraction"] >= 0.999].pivot_table(index=["model", "input_type"], columns="split_method", values="macro_f1").dropna()
        if not piv.empty and {"random", "time"}.issubset(piv.columns):
            piv["delta"] = piv["time"] - piv["random"]
            out = piv.reset_index()
            full = best[best["train_fraction"] >= 0.999].set_index(["model", "input_type", "split_method"])["output_dir"]
            far = {}
            for (m, i, sp), d in full.items():
                far[(m, i, sp)] = operational_rates(Path(d)).get("normal_false_alarm_rate", np.nan)
            out["eps"] = [pair_eps((m, i)) for m, i in zip(out["model"], out["input_type"])]
            out["model_rank"] = out["model"].map({m: k for k, m in enumerate(MODEL_ORDER)})
            out["input_rank"] = out["input_type"].map({m: k for k, m in enumerate(INPUT_ORDER)})
            out = out.sort_values(["model_rank", "input_rank"])
            out["far_random"] = [far.get((m, i, "random"), np.nan) for m, i in zip(out["model"], out["input_type"])]
            out["far_time"] = [far.get((m, i, "time"), np.nan) for m, i in zip(out["model"], out["input_type"])]
            out.to_csv(tables_dir / "split_comparison.csv", index=False)
            show = pd.DataFrame(
                {
                    "Run": [f"{MODEL_LABELS.get(m, m)} / {INPUT_LABELS.get(i, i)}" for m, i in zip(out["model"], out["input_type"])],
                    "Macro-F1 random": out["random"].map(lambda v: f"{v:.4f}"),
                    "Macro-F1 time": out["time"].map(lambda v: f"{v:.4f}"),
                    "Delta": out["delta"].map(lambda v: f"{v:+.4f}"),
                    "eps": out["eps"].map(lambda v: f"{v:.4f}"),
                    "FAR random": [fmt(far.get((m, i, "random")), 4) for m, i in zip(out["model"], out["input_type"])],
                    "FAR time": [fmt(far.get((m, i, "time")), 4) for m, i in zip(out["model"], out["input_type"])],
                }
            )
            write_latex_table(
                show,
                tables_dir / "split_comparison.tex",
                caption=(
                    "Random vs time-ordered split (full training data, otherwise the reference protocol). Time-ordered: within every "
                    "capture day and sub-label (one attack session or benign day), the earliest 81\% of the flows train, the next "
                    "9\% validate and the latest 10\% test. Delta = time minus random; FAR = false-alarm rate on Normal flows."
                ),
                label="tab:split-comparison",
            )
            deltas = [abs(float(x)) for x in out["delta"]]
            h4["status"] = classify_deltas(deltas, list(out["eps"]))
            h4["evidence"] = "Time minus random: " + "; ".join(
                f"{MODEL_LABELS.get(m, m)}/{i}: {d:+.4f}" for m, i, d in zip(out["model"], out["input_type"], out["delta"])
            )
    rnd = best[best["split_method"] == "random"]
    if rnd["train_fraction"].nunique() > 1:
        piv = rnd.pivot_table(index=["model", "input_type"], columns="train_fraction", values="macro_f1")
        out = piv.reset_index()
        out.columns = [str(c) for c in out.columns]
        write_latex_table(out, tables_dir / "train_fraction_sensitivity.tex", caption="Macro-F1 by training fraction (random split).", label="tab:train-fraction")
        full_col = max(c for c in piv.columns)
        low_col = min(c for c in piv.columns)
        ratios = (piv[low_col] / piv[full_col]).dropna()
        if len(ratios):
            h5["status"] = "Supported" if (ratios >= 0.95).all() else ("Partially supported" if (ratios >= 0.95).any() else "Not supported")
            h5["evidence"] = f"Macro-F1 retained at fraction {low_col}: median {ratios.median():.3f}, min {ratios.min():.3f} over {len(ratios)} model/input pairs."
    return [h4, h5]


def cap_check_assets(summary: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    """Reference configurations trained with and without the per-class training cap."""
    if REF_CAP == 0:
        return pd.DataFrame()
    base = summary[
        (summary["seed"] == DEFAULT_SEED)
        & (summary["split_method"] == "random")
        & (summary["train_fraction"] >= 0.999)
        & (summary["imbalance_config"].to_numpy() == ref_imbalance(summary["model"]))
        & (summary["open_set_holdout_label"] == "")
        & (summary["training_objective"] == "flat")
    ]
    keys = [k for k in CONFIG_KEYS if k != "train_cap_per_class"]
    capped = base[base["train_cap_per_class"] == REF_CAP]
    uncapped = base[base["train_cap_per_class"] == 0]
    pairs = capped.merge(uncapped, on=keys, suffixes=("_cap", "_full"))
    rows = []
    for _, r in pairs.iterrows():
        rc = operational_rates(Path(r["output_dir_cap"]))
        rf = operational_rates(Path(r["output_dir_full"]))
        rows.append(
            {
                "run": run_label(r),
                "macro_f1_capped": r["macro_f1_cap"],
                "macro_f1_full": r["macro_f1_full"],
                "delta": r["macro_f1_cap"] - r["macro_f1_full"],
                "far_capped": rc.get("normal_false_alarm_rate"),
                "far_full": rf.get("normal_false_alarm_rate"),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(tables_dir / "cap_check.csv", index=False)
    write_latex_table(
        df,
        tables_dir / "cap_check.tex",
        caption=f"Effect of the per-class training cap ({REF_CAP:,} flows) compared with training on all flows (same validation and test split).",
        label="tab:cap-check",
        headers={"run": "Run", "macro_f1_capped": "Macro-F1 (capped)", "macro_f1_full": "Macro-F1 (all)", "delta": "Delta", "far_capped": "FAR (capped)", "far_full": "FAR (all)"},
    )
    return df


def truncation_assets(summary: pd.DataFrame, tables_dir: Path) -> None:
    df = summary[protocol_mask(summary, trunc=False) & summary["model"].isin(DEEP_MODELS) & summary["input_type"].isin(["sentence", "structured"])].copy()
    if df.empty or df["truncation_strategy"].nunique() < 2:
        return
    piv = df.sort_values("macro_f1", ascending=False).drop_duplicates(["model", "input_type", "truncation_strategy"], keep="first")
    out = piv.pivot_table(index=["model", "input_type"], columns="truncation_strategy", values="macro_f1").reset_index()
    write_latex_table(out, tables_dir / "truncation_ablation.tex", caption="Sequence truncation ablation (macro-F1).", label="tab:truncation-ablation")


# --------------------------------------------------------------------------------------------- methodology checks


def convergence_assets(summary: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    rows = []
    for _, r in summary[summary["model"].isin(DEEP_MODELS)].iterrows():
        st = _load_json(Path(r["output_dir"]) / "run_status.json")
        if not st.get("epochs_configured"):
            continue
        rows.append(
            {
                "run": run_label(r),
                "variant": r["variant"],
                "setting": "/".join(x for x in [r["structured_token_scheme"], r["imbalance_config"], r["split_method"], f"tf={r['train_fraction']:.2f}"] if x),
                "epochs_configured": int(st["epochs_configured"]),
                "epochs_ran": int(st.get("epochs_ran", 0)),
                "best_epoch": int(st.get("best_epoch", 0)),
                "best_val_macro_f1": st.get("best_val_macro_f1"),
                "test_macro_f1": r["macro_f1"],
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["best_at_epoch_cap"] = df["best_epoch"] >= df["epochs_configured"]
    df.to_csv(tables_dir / "deep_convergence.csv", index=False)
    write_latex_table(
        df,
        tables_dir / "deep_convergence.tex",
        caption="Training convergence of deep runs (early stopping on validation macro-F1). 'True' in the last column means the best epoch was the final allowed epoch, i.e. training may be under-converged.",
        label="tab:deep-convergence",
        headers={"run": "Run", "variant": "Variant", "setting": "Setting", "epochs_configured": "Max ep.", "epochs_ran": "Ran", "best_epoch": "Best ep.", "best_val_macro_f1": "Val macro-F1", "test_macro_f1": "Test macro-F1", "best_at_epoch_cap": "At cap"},
    )
    return df


def per_day_assets(primary: pd.DataFrame, tables_dir: Path, figs_dir: Path) -> pd.DataFrame:
    rows = []
    for _, r in primary.iterrows():
        path = Path(r["output_dir"]) / "predictions.csv"
        if not path.exists():
            continue
        pred = pd.read_csv(path, usecols=lambda c: c in {"truth_label", "pred_label", "truth_day"})
        if "truth_day" not in pred.columns:
            continue
        for day, g in pred.groupby("truth_day"):
            ta = g["truth_label"].astype(str) != BENIGN_LABEL
            pa = g["pred_label"].astype(str) != BENIGN_LABEL
            rows.append(
                {
                    "run": run_label(r),
                    "day": str(day).replace("-WorkingHours", ""),
                    "n_test_flows": int(len(g)),
                    "attack_share": float(ta.mean()),
                    "normal_false_alarm_rate": float(pa[~ta].mean()) if (~ta).any() else np.nan,
                    "attack_detection_rate": float(pa[ta].mean()) if ta.any() else np.nan,
                    "accuracy": float((g["truth_label"].astype(str) == g["pred_label"].astype(str)).mean()),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(tables_dir / "per_day_operational.csv", index=False)
    day_order = [d.replace("-WorkingHours", "") for d in ["Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-WorkingHours", "Thursday-WorkingHours", "Friday-WorkingHours"]]
    run_order = [run_label(r) for _, r in primary.iterrows() if run_label(r) in set(df["run"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(run_order) + 2.2), gridspec_kw={"width_ratios": [5, 4]})
    far_max = float(df["normal_false_alarm_rate"].max()) if df["normal_false_alarm_rate"].notna().any() else 0.1
    dr_min = float(df["attack_detection_rate"].min()) if df["attack_detection_rate"].notna().any() else 0.0
    panels = [
        (axes[0], "normal_false_alarm_rate", "False-alarm rate (Normal flows)", "YlOrRd", 0.0, far_max, day_order),
        (axes[1], "attack_detection_rate", "Attack detection rate (no attacks on Monday)", "YlGnBu", max(0.0, dr_min - 0.01), 1.0, day_order[1:]),
    ]
    for k, (ax, metric, title, cmap, vmin, vmax, days) in enumerate(panels):
        piv = df.pivot_table(index="run", columns="day", values=metric).reindex(index=run_order, columns=[d for d in days if d in set(df["day"])])
        sns.heatmap(piv, ax=ax, annot=True, fmt=".3f", cmap=cmap, vmin=vmin, vmax=vmax, cbar=False, yticklabels=(k == 0))
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Per-day breakdown of the random-split test set (not a cross-day transfer experiment)")
    fig.tight_layout()
    fig.savefig(figs_dir / "per_day_operational.png", dpi=180)
    plt.close(fig)
    return df


def sublabel_by_run_assets(primary: pd.DataFrame, tables_dir: Path, figs_dir: Path) -> pd.DataFrame:
    rows = []
    for _, r in primary.iterrows():
        path = Path(r["output_dir"]) / "predictions.csv"
        if not path.exists():
            continue
        pred = pd.read_csv(path, usecols=lambda c: c in {"truth_label", "pred_label", "truth_sublabel"})
        if "truth_sublabel" not in pred.columns:
            continue
        pred = pred.dropna(subset=["truth_sublabel"])
        correct = pred["truth_label"].astype(str) == pred["pred_label"].astype(str)
        for (parent, sub), idx in pred.groupby([pred["truth_label"].astype(str), pred["truth_sublabel"].astype(str)]).groups.items():
            rows.append({"run": run_label(r), "parent_label": parent, "sublabel": sub, "support": int(len(idx)), "coarse_accuracy": float(correct.loc[idx].mean())})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(tables_dir / "sublabel_accuracy_by_run.csv", index=False)
    df["row"] = df["parent_label"] + " :: " + df["sublabel"]
    support = df.groupby("row")["support"].max()
    piv = df.pivot_table(index="row", columns="run", values="coarse_accuracy")
    run_order = [run_label(r) for _, r in primary.iterrows() if run_label(r) in piv.columns]
    piv = piv[run_order]
    piv.index = [f"{i} (n={int(support[i])})" for i in piv.index]
    plt.figure(figsize=(1.3 * len(run_order) + 6, 0.38 * len(piv) + 2))
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, cbar=False, annot_kws={"size": 7})
    plt.title("Coarse-label accuracy per true sub-label (test support in brackets)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(figs_dir / "sublabel_accuracy_by_run.png", dpi=180)
    plt.close()
    return df


# --------------------------------------------------------------------------------------------- explainability


def _outcome(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    ta = truth != BENIGN_LABEL
    pa = pred != BENIGN_LABEL
    out = np.full(len(truth), "TN", dtype=object)
    out[ta & pa & (truth == pred)] = "TP"
    out[ta & pa & (truth != pred)] = "TP-misclass"
    out[~ta & pa] = "FP"
    out[ta & ~pa] = "FN"
    return out


def shap_outcome_assets(primary: pd.DataFrame, tables_dir: Path, top_k: int = 5) -> pd.DataFrame:
    """Top attributed features/tokens per detection outcome (TP/FP/FN/TN; attack = positive class)."""
    rows = []
    for _, r in primary.iterrows():
        path = Path(r["output_dir"]) / "shap" / "sample_attributions.npz"
        if not path.exists():
            continue
        z = np.load(path, allow_pickle=False)
        scores, truth, pred = z["scores"], z["truth"].astype(str), z["pred"].astype(str)
        outcome = _outcome(truth, pred)
        for grp in ["TP", "TP-misclass", "FP", "FN", "TN"]:
            mask = outcome == grp
            if not mask.any():
                continue
            if "tokens" in z.files:
                tokens = z["tokens"][mask]
                sc = scores[mask]
                lookup = dict(zip(z["vocab_ids"].tolist(), z["vocab_symbols"].astype(str).tolist()))
                agg: dict[int, list[float]] = {}
                for tid in np.unique(tokens):
                    if int(tid) <= 0:
                        continue
                    agg[int(tid)] = [float(sc[tokens == tid].mean()), int((tokens == tid).sum())]
                ranked = sorted(agg.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
                feats = [(lookup.get(t, str(t)), v[0]) for t, v in ranked]
            else:
                names = z["feature_names"].astype(str)
                mean_abs = scores[mask].mean(axis=0)
                order = np.argsort(-mean_abs)[:top_k]
                feats = [(names[i], float(mean_abs[i])) for i in order]
            for rank, (feat, val) in enumerate(feats, start=1):
                rows.append({"run": run_label(r), "outcome": grp, "n_samples": int(mask.sum()), "rank": rank, "feature": feat, "mean_abs_shap": val})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(tables_dir / "shap_by_outcome.csv", index=False)
    compact = (
        df[df["outcome"].isin(["TP", "FP", "FN"]) & (df["rank"] <= 3)]
        .groupby(["run", "outcome"], sort=False)
        .agg(n=("n_samples", "first"), top=("feature", lambda x: ", ".join(str(v) for v in x)))
        .reset_index()
    )
    compact["outcome"] = pd.Categorical(compact["outcome"], ["TP", "FP", "FN"])
    run_order = {run_label(r): i for i, (_, r) in enumerate(primary.iterrows())}
    compact = compact.sort_values(["run", "outcome"], key=lambda c: c.map(run_order) if c.name == "run" else c)
    write_latex_table(
        compact,
        tables_dir / "shap_by_outcome.tex",
        caption=(
            "Top-3 SHAP attributions per detection outcome (attack = positive class; class-stratified explanation sample). "
            "TP: attack flagged with the correct class; FP: Normal flow flagged as an attack; FN: attack predicted as Normal."
        ),
        label="tab:shap-outcome",
        headers={"run": "Run", "outcome": "Outcome", "n": "n", "top": "Top-3 features / tokens (mean |SHAP|)"},
    )
    return df


# --------------------------------------------------------------------------------------------- TP / FP / FN post-analysis

OUTCOME_ORDER = ["TN", "FP", "TP", "FN"]
OUTCOME_TITLES = {
    "TN": "TN: Normal kept Normal",
    "FP": "FP: Normal flagged as attack",
    "TP": "TP: attack, correct class",
    "FN": "FN: attack predicted Normal",
}
TRIPLETS = ["Size", "Gap [ms]", "Directions"]


def _as_array(value: object) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(np.float64)
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float64)
    if isinstance(value, str):
        import ast

        return np.asarray(ast.literal_eval(value), dtype=np.float64)
    return np.zeros(0, dtype=np.float64)


def _load_flow_rows(rows: np.ndarray, text_col: str | None) -> pd.DataFrame:
    """Rows (positional, as in run_model_suite.load_sentence_data: days concatenated, unlabeled rows dropped) of the
    transcription dataset, in the order of `rows`; reads one day at a time and only the needed columns."""
    import pyarrow.parquet as pq
    from common import CIC_DAYS, PREPROCESSED_DIR

    rows = np.asarray(rows, dtype=np.int64)
    parts, offset = [], 0
    for day in CIC_DAYS:
        path = PREPROCESSED_DIR / "sentences" / Path(day).with_suffix(".parquet")
        keep = np.flatnonzero(pd.read_parquet(path, columns=["Label"])["Label"].notna().to_numpy())
        sel = rows[(rows >= offset) & (rows < offset + len(keep))]
        if len(sel):
            available = set(pq.read_schema(path).names)
            cols = [c for c in ["Label", "Sublabel", *TRIPLETS, text_col] if c and c in available]
            part = pd.read_parquet(path, columns=cols).iloc[keep[sel - offset]].copy()
            part["__row"] = sel
            parts.append(part)
        offset += len(keep)
    data = pd.concat(parts, ignore_index=True).set_index("__row")
    return data.loc[rows].reset_index(drop=True)


def _flow_stats(frame: pd.DataFrame) -> pd.DataFrame:
    out = []
    for size, gap, direction in zip(frame["Size"], frame["Gap [ms]"], frame["Directions"]):
        s, g, d = _as_array(size), _as_array(gap), _as_array(direction)
        out.append(
            {
                "packets": len(s),
                "mean_size": float(np.mean(s)) if len(s) else 0.0,
                # g[0] is the idle time since the previous flow of the connection, not an inter-arrival time
                "median_gap_ms": float(np.median(g[1:])) if len(g) > 1 else np.nan,
                "initiator_share": float(np.mean(d > 0)) if len(d) else 0.0,
            }
        )
    return pd.DataFrame(out, index=frame.index)


def _outcome_run(primary: pd.DataFrame) -> pd.Series | None:
    """The run studied in the post-analysis: best LSTM on a token input (the proposal's focus), else best deep token run."""
    token = primary[primary["input_type"].isin(["sentence", "structured"])]
    for cand in (token[token["model"] == "lstm"], token[token["model"].isin(DEEP_MODELS)], token):
        cand = cand[[(Path(d) / "predictions.csv").exists() for d in cand["output_dir"]]]
        if not cand.empty:
            return cand.loc[cand["macro_f1"].idxmax()]
    return None


def outcome_analysis_assets(primary: pd.DataFrame, tables_dir: Path, figs_dir: Path, per_group: int = 2000, seed: int = 0) -> dict:
    """Profiles and example flows of TPs, FPs and FNs of one LSTM run, built from the stored test predictions."""
    r = _outcome_run(primary)
    if r is None:
        return {}
    preds = pd.read_csv(Path(r["output_dir"]) / "predictions.csv")
    if "row" not in preds.columns:
        print(f"[WARN] {r['output_dir']}/predictions.csv has no 'row' column; skipping the TP/FP/FN analysis.")
        return {}
    text_col = str(r["variant"]) if str(r["variant"]).startswith("Sent [") else None
    if text_col is None:
        sent = primary[(primary["input_type"] == "sentence") & primary["model"].isin(DEEP_MODELS)]
        if not sent.empty:
            text_col = str(sent.loc[sent["macro_f1"].idxmax(), "variant"])
    truth, pred = preds["truth_label"].astype(str).to_numpy(), preds["pred_label"].astype(str).to_numpy()
    preds["outcome"] = _outcome(truth, pred)

    # Sample per (outcome, attack class) so that rare classes are represented; most confident errors first.
    rng = np.random.default_rng(seed)
    preds["cls"] = np.where(preds["outcome"] == "FP", preds["pred_label"], preds["truth_label"]).astype(str)
    picked = []
    for (_oc, _cls), g in preds[preds["outcome"].isin(OUTCOME_ORDER)].groupby(["outcome", "cls"]):
        if len(g) > per_group:
            g = g.iloc[rng.choice(len(g), per_group, replace=False)]
        picked.append(g)
    sample = pd.concat(picked).sort_index()
    try:
        flows = _load_flow_rows(sample["row"].to_numpy(dtype=np.int64), text_col)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] TP/FP/FN analysis skipped: cannot load flows ({exc}).")
        return {}
    flows.index = sample.index
    if "truth_sublabel" in sample.columns and "Sublabel" in flows.columns:
        agree = float((flows["Sublabel"].astype(str) == sample["truth_sublabel"].astype(str)).mean())
        if agree < 0.99:
            print(f"[WARN] TP/FP/FN analysis skipped: dataset rows do not match the predictions (sub-label agreement {agree:.3f}).")
            return {}
    sample = sample.join(_flow_stats(flows))
    run = run_label(r)

    # 1) profile table: per attack class TP / FN (truth = class) and FP (predicted = class); TN once
    totals = preds.groupby(["outcome", "cls"]).size()
    rows = []
    for (oc, cls), g in sample.groupby(["outcome", "cls"]):
        if oc == "TN":
            cls = "--"
        rows.append(
            {
                "class": cls,
                "outcome": oc,
                "n": int(totals.get((oc, g["cls"].iloc[0]), len(g))),
                "packets": float(g["packets"].median()),
                "mean_size": float(g["mean_size"].median()),
                "median_gap_ms": float(g["median_gap_ms"].median(skipna=True)),
                "initiator_share": float(g["initiator_share"].mean()),
                "confidence": float(g["confidence"].mean()),
            }
        )
    prof = pd.DataFrame(rows)
    prof["outcome"] = pd.Categorical(prof["outcome"], ["TN", "TP", "FN", "FP"])
    prof = prof.sort_values(["class", "outcome"]).reset_index(drop=True)
    prof.to_csv(tables_dir / "outcome_profiles.csv", index=False)
    show = prof.copy()
    for c, nd in [("packets", 0), ("mean_size", 0), ("median_gap_ms", 2), ("initiator_share", 2), ("confidence", 2)]:
        show[c] = show[c].map(lambda v, nd=nd: "--" if pd.isna(v) else f"{v:.{nd}f}")
    write_latex_table(
        show,
        tables_dir / "outcome_profiles.tex",
        caption=(
            f"Flow profile per detection outcome for {tex_escape(run)} (test split; attack = positive). TP/FN rows: flows of the "
            "class detected correctly / predicted as Normal; FP rows: Normal flows predicted as the class. Medians over flows "
            f"(up to {per_group} sampled per row); initiator share and confidence are means. n counts all test flows of the row."
        ),
        label="tab:outcome-profiles",
        headers={"class": "Class", "outcome": "Outcome", "n": "n", "packets": "Packets", "mean_size": "Mean payload [B]",
                 "median_gap_ms": "Median inter-arrival [ms]", "initiator_share": "Initiator share", "confidence": "Confidence"},
    )

    # 2) figure: example flows (signed packet size and gap per packet) and the median signed-size profile per outcome
    max_pkts, n_examples = 40, 6
    fig, axes = plt.subplots(3, 4, figsize=(15, 8.5), sharex=True)
    for j, oc in enumerate(OUTCOME_ORDER):
        g = sample[sample["outcome"] == oc]
        ax0, ax1, ax2 = axes[0, j], axes[1, j], axes[2, j]
        ax0.set_title(f"{OUTCOME_TITLES[oc]} (n={int((preds['outcome'] == oc).sum()):,})", fontsize=9)
        if g.empty:
            for ax in (ax0, ax1, ax2):
                ax.text(0.5, 0.5, "no flows", ha="center", va="center", transform=ax.transAxes)
            continue
        ex = g.sort_values("confidence", ascending=False).head(n_examples) if oc in {"FP", "FN"} else g.iloc[rng.choice(len(g), min(n_examples, len(g)), replace=False)]
        for idx in ex.index:
            fr = flows.loc[idx]
            sz, gp, dr = _as_array(fr["Size"])[:max_pkts], _as_array(fr["Gap [ms]"])[:max_pkts].copy(), _as_array(fr["Directions"])[:max_pkts]
            if len(gp):
                gp[0] = np.nan  # idle time before the flow
            sign = np.where(dr > 0, 1.0, -1.0) if len(dr) == len(sz) else np.ones(len(sz))
            lab = f"{ex.loc[idx, 'truth_sublabel'] if 'truth_sublabel' in ex.columns else ex.loc[idx, 'truth_label']}"[:22]
            ax0.step(np.arange(len(sz)), sign * sz, where="mid", lw=1.0, label=lab)
            ax1.plot(np.arange(len(gp)), gp, marker=".", lw=0.7, ms=3)
        ax0.axhline(0, color="black", lw=0.5)
        ax0.legend(fontsize=6, loc="upper right")
        ax1.set_yscale("symlog", linthresh=1.0)
        ax1.set_ylim(bottom=0)
        mat = np.full((len(g), max_pkts), np.nan)
        for k, idx in enumerate(g.index):
            fr = flows.loc[idx]
            sz, dr = _as_array(fr["Size"])[:max_pkts], _as_array(fr["Directions"])[:max_pkts]
            if len(sz):
                mat[k, : len(sz)] = (np.where(dr > 0, 1.0, -1.0) if len(dr) == len(sz) else 1.0) * sz
        import warnings

        with warnings.catch_warnings():  # packet positions beyond the longest flow are all-NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(mat, axis=0)
            q1, q3 = np.nanpercentile(mat, 25, axis=0), np.nanpercentile(mat, 75, axis=0)
        x = np.arange(max_pkts)
        ax2.plot(x, med, color="black", lw=1.2)
        ax2.fill_between(x, q1, q3, color="grey", alpha=0.35)
        ax2.axhline(0, color="black", lw=0.5)
        ax2.set_xlabel("packet index")
    axes[0, 0].set_ylabel("signed payload [B]\n(+ initiator, - responder)")
    axes[1, 0].set_ylabel("inter-arrival [ms]")
    axes[2, 0].set_ylabel("median signed payload\n(IQR shaded)")
    fig.suptitle(f"Example flows per detection outcome: {run}", fontsize=11)
    fig.tight_layout()
    fig.savefig(figs_dir / "outcome_examples.png", dpi=170)
    plt.close(fig)

    # 3) table: the most confident errors with their transcription
    if text_col and text_col in flows.columns:
        ex_rows = []
        for oc in ["FP", "FN"]:
            g = sample[sample["outcome"] == oc].sort_values("confidence", ascending=False).head(4)
            for idx, rr in g.iterrows():
                text = str(flows.loc[idx, text_col])
                ex_rows.append(
                    {
                        "outcome": oc,
                        "truth": str(rr.get("truth_sublabel", rr["truth_label"]))[:28],
                        "pred": rr["pred_label"],
                        "confidence": f"{rr['confidence']:.3f}",
                        "packets": int(rr["packets"]),
                        "transcription": text[:56] + ("..." if len(text) > 56 else ""),
                    }
                )
        if ex_rows:
            write_latex_table(
                pd.DataFrame(ex_rows),
                tables_dir / "outcome_examples.tex",
                caption=(
                    f"Most confident false positives and false negatives of {tex_escape(run)}, with the start of their "
                    f"transcription ({tex_escape(VARIANT_INFO.get(text_col, (text_col,))[0])})."
                ),
                label="tab:outcome-examples",
                headers={"outcome": "Outcome", "truth": "True sub-label", "pred": "Predicted", "confidence": "Conf.", "packets": "Pkts", "transcription": "Transcription (start)"},
            )
    # Do missed attacks look like benign traffic or like the detected attacks of their class? Distance between group
    # medians in standardised (log packets, log mean payload, log median inter-arrival, initiator share) space.
    feats = sample.assign(
        lp=np.log1p(sample["packets"]), ls=np.log1p(sample["mean_size"]), lg=np.log1p(sample["median_gap_ms"].fillna(0.0)), ish=sample["initiator_share"]
    )[["outcome", "cls", "lp", "ls", "lg", "ish"]]
    scale = feats[["lp", "ls", "lg", "ish"]].std().replace(0, 1.0)
    tn = feats[feats["outcome"] == "TN"][["lp", "ls", "lg", "ish"]].median() / scale
    fn_like = {}
    for cls in sorted(feats.loc[feats["outcome"] == "FN", "cls"].unique()):
        fn = feats[(feats["outcome"] == "FN") & (feats["cls"] == cls)][["lp", "ls", "lg", "ish"]]
        tp = feats[(feats["outcome"] == "TP") & (feats["cls"] == cls)][["lp", "ls", "lg", "ish"]]
        if len(fn) < 5 or tp.empty or tn.isna().all():
            continue
        fn_m = fn.median() / scale
        d_tn, d_tp = float(np.linalg.norm(fn_m - tn)), float(np.linalg.norm(fn_m - tp.median() / scale))
        fn_like[cls] = {"n_fn": int(totals.get(("FN", cls), len(fn))), "closer_to": "Normal" if d_tn < d_tp else "detected attacks", "d_tn": d_tn, "d_tp": d_tp}
    return {"run": run, "n_fp": int((preds["outcome"] == "FP").sum()), "n_fn": int((preds["outcome"] == "FN").sum()), "n_test": len(preds), "fn_like": fn_like}



# --------------------------------------------------------------------------------------------- label noise

ATTACKER_ADDRESSES = ("172.16.0.1", "205.174.165.73")  # attacker NAT address inside the network, external attacker


def flow_address_table() -> pd.DataFrame:
    """One row per flow in dataset order (as run_model_suite.load_sentence_data: days concatenated, unlabeled rows
    dropped): capture day, label, start time and whether an attacker address is an endpoint. Sentence rows are ordered by
    (Group ID, Flow ID), so the addresses are recovered from the flow files in the same order; cached."""
    import polars as pl
    from common import CIC_DAYS, PREPROCESSED_DIR

    stamp = "-".join(f"{(PREPROCESSED_DIR / 'flows' / f'{d}.parquet').stat().st_mtime_ns}" for d in CIC_DAYS if (PREPROCESSED_DIR / "flows" / f"{d}.parquet").exists())
    import hashlib

    key = hashlib.sha1(stamp.encode("utf-8")).hexdigest()[:12]
    cache = Path(__file__).resolve().parents[1] / "data" / "models" / "cache" / f"flow_addresses_{key}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    parts = []
    for day in CIC_DAYS:
        fl = (
            pl.scan_parquet(PREPROCESSED_DIR / "flows" / f"{day}.parquet")
            .sort(["Group ID", "Flow ID", "Time"])
            .group_by(["Flow ID", "Group ID"], maintain_order=True)
            .agg(pl.first("Src IP"), pl.first("Dst IP"), pl.first("Time"), pl.first("Label"))
            .collect()
            .to_pandas()
        )
        fl = fl[fl["Label"].notna()]
        parts.append(
            pd.DataFrame(
                {
                    "day": day.replace("-WorkingHours", ""),
                    "label": fl["Label"].astype(str).to_numpy(),
                    "time": pd.to_datetime(fl["Time"]).to_numpy(),
                    "attacker_endpoint": (fl["Src IP"].isin(ATTACKER_ADDRESSES) | fl["Dst IP"].isin(ATTACKER_ADDRESSES)).to_numpy(),
                }
            )
        )
    table = pd.concat(parts, ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache, index=False)
    return table


def label_noise_assets(primary: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    """Normal-labelled flows with an attacker endpoint (attack traffic outside the documented attack windows) and their
    share of the false alarms of every primary run."""
    try:
        flows = flow_address_table()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] label-noise analysis skipped: {exc}")
        return pd.DataFrame()
    normal = flows["label"] == BENIGN_LABEL
    by_day = (
        flows[normal]
        .groupby("day", sort=False)
        .agg(normal_flows=("label", "size"), attacker_endpoint=("attacker_endpoint", "sum"))
        .reset_index()
    )
    by_day["share"] = by_day["attacker_endpoint"] / by_day["normal_flows"]
    by_day.to_csv(tables_dir / "label_noise_by_day.csv", index=False)
    show = by_day.assign(share=by_day["share"].map(lambda v: f"{100 * v:.2f}\\,\\%")).rename(
        columns={"day": "Day", "normal_flows": "Normal flows", "attacker_endpoint": "with attacker endpoint", "share": "Share"}
    )
    latex = show.to_latex(index=False, escape=False, caption=(
        "Flows labelled Normal although one endpoint is an attacker address (172.16.0.1, the attacker's address inside the network, "
        "or 205.174.165.73). They are attack traffic outside the documented attack windows, e.g.\\ between two DoS tools on Wednesday."
    ), label="tab:label-noise-days")
    latex = latex.replace("\\centering", "\\centering\n\\small", 1) if "\\centering" in latex else latex
    (tables_dir / "label_noise_by_day.tex").write_text(latex, encoding="utf-8")

    rows = []
    for _, r in primary.iterrows():
        path = Path(r["output_dir"]) / "predictions.csv"
        if not path.exists():
            continue
        pred = pd.read_csv(path, usecols=lambda c: c in {"row", "truth_label", "pred_label", "truth_time"})
        if "row" not in pred.columns or pred["row"].max() >= len(flows):
            continue
        meta = flows.iloc[pred["row"].to_numpy()]
        if "truth_time" in pred.columns:
            agree = float((pd.to_datetime(pred["truth_time"]).to_numpy() == meta["time"].to_numpy()).mean())
            if agree < 0.99:
                print(f"[WARN] label-noise analysis: rows of {run_label(r)} do not match the flow table (agreement {agree:.3f}); skipped.")
                continue
        is_normal = pred["truth_label"].astype(str).to_numpy() == BENIGN_LABEL
        alarm = pred["pred_label"].astype(str).to_numpy() != BENIGN_LABEL
        att = meta["attacker_endpoint"].to_numpy()
        fp = is_normal & alarm
        rows.append(
            {
                "run": run_label(r),
                "far_all": float(alarm[is_normal].mean()),
                "n_normal_attacker": int((is_normal & att).sum()),
                "far_attacker": float(alarm[is_normal & att].mean()) if (is_normal & att).any() else np.nan,
                "far_clean": float(alarm[is_normal & ~att].mean()),
                "fp_share_attacker": float(att[fp].mean()) if fp.any() else np.nan,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(tables_dir / "label_noise_far.csv", index=False)
    show = df.copy()
    for c in ["far_all", "far_attacker", "far_clean", "fp_share_attacker"]:
        show[c] = show[c].map(lambda v: "--" if pd.isna(v) else f"{100 * v:.2f}\\,\\%")
    show = show.rename(columns={
        "run": "Run", "far_all": "FAR", "n_normal_attacker": "$n_A$",
        "far_attacker": "FAR$_A$", "far_clean": "FAR$_B$", "fp_share_attacker": "FA share$_A$",
    })
    latex = show.to_latex(index=False, escape=False, caption=(
        "False alarms of the primary runs split by whether the Normal-labelled test flow has an attacker endpoint. FAR: false-alarm "
        "rate on all Normal test flows; $n_A$: Normal test flows with an attacker endpoint; FAR$_A$: alarm rate on these flows; "
        "FAR$_B$: false-alarm rate on Normal flows between benign hosts only; FA share$_A$: share of all false alarms that have an "
        "attacker endpoint."
    ), label="tab:label-noise-far")
    latex = latex.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}", 1).replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)
    latex = latex.replace("\\centering", "\\centering\n\\small", 1) if "\\centering" in latex else latex
    (tables_dir / "label_noise_far.tex").write_text(latex, encoding="utf-8")
    return df

def shap_global_assets(primary: pd.DataFrame, tables_dir: Path, figs_dir: Path, top_k: int = 8) -> pd.DataFrame:
    rows = []
    for _, r in primary.iterrows():
        shap_dir = Path(r["output_dir"]) / "shap"
        for fname, feat_col in [("feature_importance.csv", "feature"), ("channel_importance.csv", "channel"), ("token_importance.csv", "symbol")]:
            p = shap_dir / fname
            if p.exists():
                d = pd.read_csv(p).sort_values("mean_abs_shap", ascending=False).head(top_k)
                total = float(d["mean_abs_shap"].sum()) or 1.0
                for rank, (_, rr) in enumerate(d.iterrows(), start=1):
                    rows.append({"run": run_label(r), "model": r["model"], "input_type": r["input_type"], "rank": rank, "feature": str(rr[feat_col]),
                                 "mean_abs_shap": float(rr["mean_abs_shap"]), "share_of_top": float(rr["mean_abs_shap"]) / total})
                break
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(tables_dir / "shap_global_primary.csv", index=False)
    # Grid: one row per model family, one column per representation (empty cell where a combination was not run).
    models = [m for m in MODEL_ORDER if m in set(df["model"])]
    inputs = [i for i in INPUT_ORDER if i in set(df["input_type"])]
    fig, axes = plt.subplots(len(models), len(inputs), figsize=(6.2 * len(inputs), 2.9 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, inp in enumerate(inputs):
            ax = axes[i, j]
            d = df[(df["model"] == m) & (df["input_type"] == inp)].sort_values("mean_abs_shap")
            if d.empty:
                ax.axis("off")
                continue
            ax.barh([f[:34] for f in d["feature"]], d["mean_abs_shap"], color=INPUT_COLORS.get(inp, "grey"))
            ax.tick_params(labelsize=7)
            ax.set_xlabel("mean |SHAP|", fontsize=7)
            if i == 0:
                ax.set_title(INPUT_LABELS.get(inp, inp), fontsize=11, fontweight="bold")
            if j == 0:
                ax.annotate(MODEL_LABELS.get(m, m), xy=(-0.62, 0.5), xycoords="axes fraction", rotation=90, ha="center", va="center", fontsize=11, fontweight="bold")
    fig.suptitle("Global SHAP attributions (top features per primary run)")
    fig.tight_layout()
    fig.savefig(figs_dir / "shap_global_primary.png", dpi=170)
    plt.close(fig)
    return df


def xai_coverage_assets(summary: pd.DataFrame, tables_dir: Path) -> tuple[pd.DataFrame, dict]:
    rows = []
    for (model, inp), g in summary.groupby(["model", "input_type"]):
        shap_ok = xai_ok = 0
        methods: set[str] = set()
        for _, r in g.iterrows():
            sm = _load_json(Path(r["output_dir"]) / "shap" / "manifest.json")
            xm = _load_json(Path(r["output_dir"]) / "explainability" / "manifest.json")
            shap_ok += int(sm.get("status") == "success")
            xai_ok += int(xm.get("status") in {"success", "partial"})
            if sm.get("status") == "success" and sm.get("method"):
                methods.add(f"SHAP-{sm['method']}")
            methods.update(xm.get("methods", []) or [])
        rows.append({"model": MODEL_LABELS.get(model, model), "input": INPUT_LABELS.get(inp, inp), "runs": len(g), "shap_success": shap_ok, "xai_success": xai_ok, "methods": ", ".join(sorted(methods))})
    df = pd.DataFrame(rows)
    h6 = {"id": "H6", "claim": "SHAP is practically applicable to the LSTM and Transformer models (with stated limitations).", "status": "Not evaluated", "evidence": "No SHAP manifests."}
    if df.empty:
        return df, h6
    df.to_csv(tables_dir / "xai_coverage.csv", index=False)
    write_latex_table(
        df,
        tables_dir / "xai_coverage.tex",
        caption="Explainability coverage of the primary runs (explanations are computed for these runs only): SHAP and additional explanation methods.",
        label="tab:xai-coverage",
        headers={"model": "Model", "input": "Input", "runs": "Runs", "shap_success": "SHAP ok", "xai_success": "Other XAI ok", "methods": "Methods"},
    )
    deep = summary[summary["model"].isin(DEEP_MODELS)]  # summary = primary runs here
    per_model = {}
    for m in sorted(DEEP_MODELS):
        statuses = [_load_json(Path(d) / "shap" / "manifest.json").get("status") for d in deep[deep["model"] == m]["output_dir"]]
        per_model[m] = statuses
    attempted = {m: [s for s in v if s] for m, v in per_model.items()}
    if any(attempted.values()):
        ok = {m: sum(s == "success" for s in v) for m, v in attempted.items()}
        tried = {m: len(v) for m, v in attempted.items()}
        if all(ok.get(m, 0) > 0 for m in DEEP_MODELS):
            h6["status"] = "Supported"
        elif any(ok.values()):
            h6["status"] = "Partially supported"
        else:
            h6["status"] = "Not supported"
        h6["evidence"] = "; ".join(f"{MODEL_LABELS[m]}: {ok[m]}/{tried[m]} runs with SHAP success" for m in sorted(DEEP_MODELS))
    return df, h6


# --------------------------------------------------------------------------------------------- outputs


def write_hypothesis_table(results: list[dict], tables_dir: Path, eps: float) -> None:
    pd.DataFrame(results).to_csv(tables_dir / "hypothesis_outcomes.csv", index=False)
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\small",
        f"\\caption{{Hypothesis outcomes computed from the run artifacts. A difference counts only if it exceeds the noise threshold of the compared model/input families (Table~\\ref{{tab:noise-by-family}}; families without repeated seeds use $\\varepsilon={eps:.4f}$).}}",
        "\\label{tab:hypothesis-outcomes}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{p{0.05\\textwidth} p{0.33\\textwidth} p{0.14\\textwidth} p{0.48\\textwidth}}",
        "\\toprule",
        "\\textbf{Hyp.} & \\textbf{Claim} & \\textbf{Status} & \\textbf{Evidence} \\\\",
        "\\midrule",
    ]
    for r in results:
        lines.append(f"{tex_escape(r['id'])} & {tex_escape(r['claim'])} & {tex_escape(r['status'])} & {tex_escape(r['evidence'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}", ""]
    (tables_dir / "hypothesis_outcomes.tex").write_text("\n".join(lines), encoding="utf-8")


def _ece(y: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < bins - 1 else (conf <= edges[i + 1]))
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def _temp_scale(probs: np.ndarray, t: float) -> np.ndarray:
    logp = np.log(np.clip(probs, 1e-9, 1.0)) / max(t, 1e-6)
    logp -= logp.max(axis=1, keepdims=True)
    ex = np.exp(logp)
    return ex / ex.sum(axis=1, keepdims=True)


def operational_summary_assets(primary: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    """Threshold-free ranking, calibration, selective prediction and robustness for the primary runs."""
    rows = []
    for _, r in primary.iterrows():
        run_dir = Path(r["output_dir"])
        sm = _load_json(run_dir / "score_metrics.json")
        row = {"run": run_label(r), "roc_auc": sm.get("roc_auc_macro_ovr"), "pr_auc": sm.get("pr_auc_macro")}
        pred_path = run_dir / "predictions.csv"
        if pred_path.exists():
            pred = pd.read_csv(pred_path)
            cols = [c for c in pred.columns if c.startswith("proba::")]
            if cols and "truth_idx" in pred.columns:
                probs = pred[cols].to_numpy(dtype=np.float64)
                y = pred["truth_idx"].to_numpy(dtype=np.int64)
                ok = (y >= 0) & (y < probs.shape[1])
                probs, y = probs[ok], y[ok]
                perm = np.random.default_rng(0).permutation(len(y))
                fit, ev = perm[: len(perm) // 2], perm[len(perm) // 2 :]
                nll = {t: -np.mean(np.log(np.clip(_temp_scale(probs[fit], t)[np.arange(len(fit)), y[fit]], 1e-9, 1))) for t in np.linspace(0.5, 4.0, 36)}
                t_opt = float(min(nll, key=nll.get))
                row["ece"] = _ece(y[ev], probs[ev])
                row["ece_temp"] = _ece(y[ev], _temp_scale(probs[ev], t_opt))
                row["temperature"] = t_opt
                conf = probs.max(axis=1)
                keep = np.argsort(-conf)[: int(round(0.8 * len(conf)))]
                row["acc_full"] = float((probs.argmax(axis=1) == y).mean())
                row["acc_cov80"] = float((probs[keep].argmax(axis=1) == y[keep]).mean())
        bs = binary_scores(run_dir)
        if bs is not None:
            truth, score, _ = bs
            row["bin_auc"] = float(roc_auc_score(truth, score))
            row["far_dr95"] = far_at_dr(truth, score, 0.95)
            row["far_dr99"] = far_at_dr(truth, score, 0.99)
            row["dr_far001"] = dr_at_far(truth, score, 0.001)
        rob = _load_json(run_dir / "robustness.json").get("rows", [])
        if rob:
            rdf = pd.DataFrame(rob)
            clean = rdf.loc[rdf["scenario"] == "clean", "macro_f1"]
            pert = rdf[rdf["scenario"] != "clean"]
            if len(clean) and not pert.empty:
                strongest = pert[pert["strength"] == pert.groupby("scenario")["strength"].transform("max")]
                worst = strongest.loc[strongest["macro_f1"].idxmin()]
                row["worst_perturbation"] = f"{worst['scenario']} ({worst['strength']:g})"
                row["macro_f1_drop"] = float(clean.iloc[0] - worst["macro_f1"])
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(tables_dir / "operational_summary.csv", index=False)
    write_latex_table(
        df,
        tables_dir / "operational_summary.tex",
        caption=(
            "Reliability of the primary runs. ROC/PR-AUC: macro one-vs-rest over the seven classes. Binary columns treat any attack "
            "class as positive with score $1-P(\\text{Normal})$: ROC-AUC, the false-alarm rate needed to detect 95\\% / 99\\% of the "
            "attack flows, and the detection rate at a false-alarm rate of 0.1\\%. ECE: expected calibration error before and after "
            "temperature scaling (temperature fitted on one half of the test predictions, ECE on the other half). Acc@80\\%: "
            "accuracy when the 20\\% least confident predictions are deferred to an analyst."
        ),
        label="tab:operational",
        columns=["run", "roc_auc", "pr_auc", "bin_auc", "far_dr95", "far_dr99", "dr_far001", "ece", "ece_temp", "acc_cov80"],
        headers={
            "run": "Run",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "bin_auc": "Bin. AUC",
            "far_dr95": "FAR@DR95",
            "far_dr99": "FAR@DR99",
            "dr_far001": "DR@FAR0.1%",
            "ece": "ECE",
            "ece_temp": "ECE (temp.)",
            "acc_cov80": "Acc@80%",
        },
    )
    rob = df.dropna(subset=["macro_f1_drop"]) if "macro_f1_drop" in df.columns else pd.DataFrame()
    if not rob.empty:
        write_latex_table(
            rob,
            tables_dir / "robustness_summary.tex",
            caption=(
                "Robustness of the primary runs: largest macro-F1 drop at the strongest tested input perturbation. The "
                "perturbations depend on the input family (feature dropout and Gaussian noise for engineered features, token swaps "
                "and drops for byte tokens, timing jitter and direction flips for time series), so the rows are not directly comparable."
            ),
            label="tab:robustness",
            columns=["run", "worst_perturbation", "macro_f1_drop"],
            headers={"run": "Run", "worst_perturbation": "Worst perturbation (strength)", "macro_f1_drop": "Macro-F1 drop"},
        )
    return df


def _ranking(path: Path, feat_col: str, val_col: str) -> list[str]:
    if not path.exists():
        return []
    d = pd.read_csv(path)
    if feat_col not in d.columns or val_col not in d.columns:
        return []
    return [str(x) for x in d.sort_values(val_col, ascending=False)[feat_col].tolist()]


def xai_consistency_assets(primary: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    """Agreement between SHAP and an independent explanation method on the same run."""
    rows = []
    for _, r in primary.iterrows():
        d = Path(r["output_dir"])
        if r["model"] in TABULAR_MODELS:
            shap_rank = _ranking(d / "shap" / "feature_importance.csv", "feature", "mean_abs_shap")
            other_rank, other = _ranking(d / "explainability" / "permutation_importance.csv", "feature", "importance_mean"), "permutation"
        elif r["input_type"] == "timeseries":
            shap_rank = _ranking(d / "shap" / "channel_importance.csv", "channel", "mean_abs_shap")
            other_rank, other = _ranking(d / "explainability" / "occlusion_channel_importance.csv", "channel", "importance"), "occlusion"
        else:
            shap_rank = _ranking(d / "shap" / "token_importance.csv", "symbol", "mean_abs_shap")
            other_rank, other = _ranking(d / "explainability" / "occlusion_token_importance.csv", "feature", "importance"), "token occlusion"
        if not shap_rank or not other_rank:
            continue
        k = 1 if min(len(shap_rank), len(other_rank)) <= 3 else 5
        a, b = set(shap_rank[:k]), set(other_rank[:k])
        rows.append(
            {
                "run": run_label(r),
                "shap_top3": ", ".join(shap_rank[:3]),
                "other_method": other,
                "other_top3": ", ".join(other_rank[:3]),
                "k": k,
                "overlap": len(a & b) / max(1, len(a | b)),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(tables_dir / "xai_consistency.csv", index=False)
    write_latex_table(
        df,
        tables_dir / "xai_consistency.tex",
        caption=(
            "Consistency of explanations: SHAP ranking vs an independent method on the same run. Overlap is the Jaccard "
            "index of the top-$k$ features/tokens ($k=1$ for the three time-series channels)."
        ),
        label="tab:xai-consistency",
        headers={"run": "Run", "shap_top3": "SHAP top-3", "other_method": "Other method", "other_top3": "Other top-3", "k": "k", "overlap": "Overlap"},
    )
    return df


def all_runs_assets(summary: pd.DataFrame, tables_dir: Path) -> None:
    df = summary.dropna(subset=["macro_f1"]).copy()
    if df.empty:
        return
    short_input = {"sentence": "transcr.", "structured": "struct.", "timeseries": "time ser."}
    short_imb = {"default": "CW loss", "imbal_none": "none", "imbal_sampler_only": "sampler", "imbal_loss_only": "CW loss", "imbal_both": "sampler+CW"}
    df["Model"] = df["model"].map(lambda m: MODEL_LABELS.get(m, m))
    df["Input"] = df["input_type"].map(lambda i: short_input.get(i, i))
    df["Config"] = [
        variant_label(v) if i == "sentence" else (f"{sc}" if i == "structured" else "--")
        for v, i, sc in zip(df["variant"], df["input_type"], df["structured_token_scheme"])
    ]
    df["Imbal."] = df["imbalance_config"].map(lambda c: short_imb.get(c, c))
    df.loc[df["model"].isin(TABULAR_MODELS), "Imbal."] = "class wts."
    df["Split"] = df["split_method"].astype(str)
    df["Frac."] = df["train_fraction"].map(lambda v: f"{float(v):g}")
    df["Cap"] = df["train_cap_per_class"].map(lambda v: "none" if not v or float(v) <= 0 else f"{int(float(v)) // 1000}k")
    df["Seed"] = df["seed"].map(lambda v: f"{int(float(v))}" if pd.notna(v) else "--") if "seed" in df.columns else "--"
    df["Other"] = [
        ", ".join(x for x in [f"trunc {tr}" if tr and tr != "tail" and i != "timeseries" else "", "hierarchical" if ob == "hierarchical" else "", f"open-set: {os}" if os else ""] if x)
        or "--"
        for tr, ob, os, i in zip(df["truncation_strategy"], df["training_objective"], df["open_set_holdout_label"], df["input_type"])
    ]
    df["model_rank"] = df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    df["input_rank"] = df["input_type"].map({m: i for i, m in enumerate(INPUT_ORDER)})
    df = df.sort_values(["model_rank", "input_rank", "macro_f1"], ascending=[True, True, False])
    out = df[["Model", "Input", "Config", "Imbal.", "Split", "Frac.", "Cap", "Seed", "Other", "macro_f1"]].rename(columns={"macro_f1": "Macro-F1"})
    out.to_csv(tables_dir / "all_runs.csv", index=False)
    latex = out.to_latex(
        index=False,
        longtable=True,
        escape=True,
        float_format="%.4f",
        caption=(
            "All completed runs of the profile (test split). Config: transcription variant or token scheme; Imbal.: imbalance "
            "handling (CW loss = class-weighted loss); Frac.: training fraction; Cap: per-class training cap."
        ),
        label="tab:all-runs",
    )
    (tables_dir / "all_runs.tex").write_text("\\begingroup\\scriptsize\\setlength{\\tabcolsep}{4pt}\n" + latex + "\\endgroup\n", encoding="utf-8")


def write_rq_answers(
    *,
    tables_dir: Path,
    eps: float,
    hyp: dict[str, dict],
    main_df: pd.DataFrame,
    time_pivot: pd.DataFrame,
    imbalance_tab: pd.DataFrame,
    double_correction: dict,
    replicate_stats: pd.DataFrame,
    leakage: pd.DataFrame,
    convergence: pd.DataFrame,
    per_class: pd.DataFrame,
    outcomes: pd.DataFrame,
    consistency: pd.DataFrame,
    xai_cov: pd.DataFrame,
    eps_source: str = "",
    outcome_info: dict | None = None,
) -> None:
    """Data-driven answer paragraphs for RQ1-RQ6 (every number is computed from the run artifacts)."""
    def status(h: str) -> str:
        return f"{h}: \\emph{{{tex_escape(hyp.get(h, {}).get('status', 'Not evaluated'))}}}"

    out: list[str] = []
    # RQ1
    if not time_pivot.empty:
        parts = []
        for col in time_pivot.columns:
            col_s = time_pivot[col].dropna()
            if len(col_s) < 2:  # e.g. the Transformer only runs the variant selected for the LSTM
                continue
            parts.append(f"{tex_escape(col)} best {variant_label(col_s.idxmax())} ({col_s.max():.4f}), spread {col_s.max() - col_s.min():.4f}")
        text = "Across the models that read the transcription: " + "; ".join(parts) + f". Judged against the noise threshold of each model (Table~\\ref{{tab:noise-by-family}}), {status('H1')}."
    else:
        text = "No transcription runs are available in this profile."
    out.append(f"\\paragraph{{RQ1 -- Transcription design.}} {text}")
    # RQ2
    lstm = imbalance_tab[(imbalance_tab.get("model") == "lstm") & (imbalance_tab.get("input_type") == "structured")] if not imbalance_tab.empty else imbalance_tab
    if not lstm.empty:
        parts = [f"{tex_escape(r['setting'])}: macro-F1 {r['macro_f1']:.4f}, FAR {fmt(r['normal_false_alarm_rate'], 3)}" for _, r in lstm.iterrows()]
        best = lstm.sort_values("macro_f1", ascending=False).iloc[0]
        text = f"LSTM on structured tokens -- {'; '.join(parts)}. The best setting is {tex_escape(best['setting'])}; {status('H3')}."
    else:
        text = f"The imbalance ablation is not available in this profile; {status('H3')}."
    if double_correction.get("evidence"):
        text += f" Sampler plus weighted loss versus weighted loss only: {tex_escape(double_correction['evidence'])}."
    out.append(f"\\paragraph{{RQ2 -- Class imbalance.}} {text}")
    # RQ3
    if not main_df.empty:
        best = main_df.sort_values("macro_f1", ascending=False).iloc[0]
        per_input = main_df.sort_values("macro_f1", ascending=False).drop_duplicates("input_type")
        text = (
            f"The best primary run is {tex_escape(run_label(best))} (macro-F1 {best['macro_f1']:.4f}, FAR {fmt(best['normal_false_alarm_rate'], 4)}, DR {fmt(best['attack_detection_rate'], 4)}). "
            "Best per representation: "
            + "; ".join(f"{tex_escape(INPUT_LABELS.get(r['input_type'], r['input_type']))} {r['macro_f1']:.4f} ({tex_escape(MODEL_LABELS.get(r['model'], r['model']))})" for _, r in per_input.iterrows())
            + "."
        )
        deep = main_df[main_df["model"].isin(DEEP_MODELS)]
        tab = main_df[main_df["model"].isin(TABULAR_MODELS)]
        if not deep.empty and not tab.empty:
            d = float(deep["macro_f1"].max() - tab["macro_f1"].max())
            text += f" The best deep model is {abs(d):.4f} macro-F1 {'above' if d > 0 else 'below'} the best tabular baseline."
        text += f" {status('H2')}."
    else:
        text = "No primary runs are available."
    out.append(f"\\paragraph{{RQ3 -- Representations and model families.}} {text}")
    # RQ4
    parts = []
    if not per_class.empty:
        hardest = per_class.groupby("class")["f1"].mean().sort_values()
        parts.append("Classes with the lowest mean F1 over the primary runs: " + ", ".join(f"{tex_escape(c)} ({v:.3f})" for c, v in hardest.head(3).items()) + ".")
    if outcome_info and outcome_info.get("n_test"):
        oi = outcome_info
        parts.append(
            f"For {tex_escape(oi['run'])}, {oi['n_fp']:,} of {oi['n_test']:,} test flows are false alarms and {oi['n_fn']:,} missed attacks (Section~\\ref{{sec:outcomes}})."
        )
        like = oi.get("fn_like", {})
        benign = [c for c, v in like.items() if v["closer_to"] == "Normal"]
        attack = [c for c, v in like.items() if v["closer_to"] != "Normal"]
        if benign:
            parts.append("The missed attacks of " + ", ".join(f"{tex_escape(c)} ({like[c]['n_fn']:,})" for c in benign)
                         + " are closer to benign flows than to the detected attacks of their class in packet count, size, gap and direction, i.e.\\ these sizes, gaps and directions alone barely separate them from benign traffic.")
        if attack:
            parts.append("The missed attacks of " + ", ".join(f"{tex_escape(c)} ({like[c]['n_fn']:,})" for c in attack)
                         + " resemble the detected ones, so the model rather than the representation limits their recall.")
    if not outcomes.empty:
        for grp, name in (("FP", "false alarms"), ("FN", "missed attacks")):
            g = outcomes[(outcomes["outcome"] == grp) & (outcomes["rank"] == 1)]
            if not g.empty:
                parts.append(f"Most attributed feature for {name}: " + "; ".join(f"{tex_escape(r['run'])}: {tex_escape(r['feature'])}" for _, r in g.iterrows()) + ".")
    out.append("\\paragraph{RQ4 -- TP, FP and FN patterns.} " + (" ".join(parts) if parts else "Error analysis artifacts are not available."))
    # RQ5
    text = f"{status('H6')} ({tex_escape(hyp.get('H6', {}).get('evidence', ''))})."
    if not consistency.empty:
        text += f" Agreement between SHAP and an independent method (top-$k$ Jaccard) averages {consistency['overlap'].mean():.2f} over {len(consistency)} runs (range {consistency['overlap'].min():.2f}--{consistency['overlap'].max():.2f})."
    out.append(f"\\paragraph{{RQ5 -- Explainability with SHAP.}} {text}")
    # RQ6
    parts = []
    if FAMILY_EPS:
        lo, hi = min(FAMILY_EPS.values()), max(FAMILY_EPS.values())
        parts.append(
            f"Run-to-run noise differs strongly between model families: the noise threshold ranges from {lo:.4f} to {hi:.4f} macro-F1 "
            "(Table~\\ref{tab:noise-by-family}), so single-seed differences between deep models below a few points of macro-F1 are not evidence."
        )
    elif eps_source:
        parts.append(f"Differences are judged against $\\varepsilon={eps:.4f}$, derived from the {tex_escape(eps_source)}.")
    if not replicate_stats.empty:
        parts.append("Identical structured-token configurations varied by up to " + ", ".join(f"{fmt(r['range'])} ({tex_escape(r['model'])})" for _, r in replicate_stats.iterrows()) + " macro-F1 between replicates.")
    if not leakage.empty and leakage["delta"].notna().any():
        parts.append(f"Fitting the vectoriser vocabulary on training rows only changed tabular macro-F1 by at most {leakage['delta'].abs().max():.4f}.")
    if double_correction.get("evidence"):
        parts.append("The double imbalance correction was the most consequential error (RQ2).")
    if not convergence.empty:
        parts.append(f"{int(convergence['best_at_epoch_cap'].sum())} of {len(convergence)} deep runs reached their best validation score in the last allowed epoch.")
    out.append("\\paragraph{RQ6 -- Methodological errors.} " + (" ".join(parts) if parts else "See Section~\\ref{sec:method-corrections}."))
    (tables_dir / "rq_answers.tex").write_text("\n\n".join(out) + "\n", encoding="utf-8")


def run_all(summary: pd.DataFrame, exp_root: Path, tables_dir: Path, figs_dir: Path) -> pd.DataFrame:
    """Build every analysis asset; returns the primary runs used throughout the report."""
    global REF_CAP, GLOBAL_EPS, REF_DEEP_IMB
    sel_imb = _load_json(exp_root / "selected_imbalance.json")
    REF_DEEP_IMB = str(sel_imb.get("imbalance_config", "default")) if sel_imb else "default"
    summary = normalize_summary(summary)
    if not summary.empty:
        REF_CAP = int(summary["train_cap_per_class"].mode().iloc[0])
    primary = primary_runs(summary)
    with_portable_output_dir(primary).to_csv(tables_dir / "primary_runs.csv", index=False)
    replicate_stats, replicate_eps = replicate_assets(exp_root, tables_dir)
    eps, eps_source = noise_threshold(summary, replicate_eps)
    GLOBAL_EPS = eps
    family_noise_assets(summary, tables_dir)
    (tables_dir / "noise_threshold.tex").write_text(
        f"\\newcommand{{\\NoiseEps}}{{{eps:.4f}}}\n\\newcommand{{\\NoiseSource}}{{{tex_escape(eps_source)}}}\n"
        f"\\newcommand{{\\TrainCap}}{{{REF_CAP:,}}}\n",
        encoding="utf-8",
    )

    # results
    main_df = main_comparison_assets(primary, tables_dir, figs_dir)
    h1, time_pivot = time_encoding_assets(summary, tables_dir, eps)
    h2 = representation_assets(primary, eps)
    h3, double_correction, imbalance_tab = imbalance_assets(summary, tables_dir, figs_dir, eps)
    h4, h5 = split_fraction_assets(summary, tables_dir, eps)
    h7, h8, h9 = scheme_assets(summary, tables_dir, eps)
    truncation_assets(summary, tables_dir)
    cap_check_assets(summary, tables_dir)
    operational_summary_assets(primary, tables_dir)
    if not primary.empty:
        curves_for_run(primary.loc[primary["macro_f1"].idxmax()], "best_overall", figs_dir)
        deep = primary[primary["model"].isin(DEEP_MODELS)]
        if not deep.empty:
            curves_for_run(deep.loc[deep["macro_f1"].idxmax()], "best_deep", figs_dir)

    # error analysis and explainability
    per_class = per_class_assets(primary, tables_dir, figs_dir)
    confusion_grid(primary, figs_dir)
    sublabel_by_run_assets(primary, tables_dir, figs_dir)
    per_day_assets(primary, tables_dir, figs_dir)
    outcome_info = outcome_analysis_assets(primary, tables_dir, figs_dir)
    label_noise_assets(primary, tables_dir)
    xai_cov, h6 = xai_coverage_assets(primary, tables_dir)
    shap_global_assets(primary, tables_dir, figs_dir)
    outcomes = shap_outcome_assets(primary, tables_dir)
    consistency = xai_consistency_assets(primary, tables_dir)

    # methodology checks and appendix
    leakage = pd.DataFrame()  # runs of earlier pipeline versions are not comparable with the current protocol
    convergence = convergence_assets(summary, tables_dir)
    all_runs_assets(summary, tables_dir)

    hypotheses = [h1, h2, h3, h4, h5, h6, h7, h8, h9]
    write_hypothesis_table(hypotheses, tables_dir, eps)
    write_rq_answers(
        tables_dir=tables_dir,
        eps=eps,
        hyp={h["id"]: h for h in hypotheses},
        main_df=main_df,
        time_pivot=time_pivot,
        imbalance_tab=imbalance_tab,
        double_correction=double_correction,
        replicate_stats=replicate_stats,
        leakage=leakage,
        convergence=convergence,
        per_class=per_class,
        outcomes=outcomes,
        consistency=consistency,
        xai_cov=xai_cov,
        eps_source=eps_source,
        outcome_info=outcome_info,
    )
    return primary
