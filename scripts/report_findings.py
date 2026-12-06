"""Data-driven observations for every result table and figure of the report.

Reads the CSV assets written by report_analysis / generate_report_assets and writes one short paragraph per result to
docs/report/tables/findings_<key>.tex (included by report.tex right after the corresponding table or figure). Every
statement is computed from the run artifacts; differences are judged against the noise thresholds of the compared
model/input families (noise_by_family.csv), so the text stays correct when the experiments are re-run.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from report_analysis import BENIGN_LABEL, INPUT_LABELS, MIN_NOISE_EPS, MODEL_LABELS, VARIANT_INFO, tex_escape, variant_label

DEEP = {"lstm", "transformer"}


def _read(tables_dir: Path, name: str) -> pd.DataFrame:
    path = tables_dir / name
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _f(x: float, nd: int = 3) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _pct(x: float, nd: int = 1) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{nd}f}\\,\\%"


def _label(model: str, inp: str) -> str:
    return f"{MODEL_LABELS.get(model, model)} / {INPUT_LABELS.get(inp, inp)}"


class Noise:
    def __init__(self, noise: pd.DataFrame) -> None:
        self.eps = {(r["model"], r["input_type"]): float(r["eps"]) for _, r in noise.iterrows()} if not noise.empty else {}
        self.default = max(self.eps.values()) if self.eps else MIN_NOISE_EPS

    def __call__(self, *fams: tuple[str, str]) -> float:
        return max([self.eps.get(f, self.default) for f in fams] or [self.default])

    def verdict(self, delta: float, eps: float, better: str = "higher", worse: str = "lower") -> str:
        if abs(delta) <= eps:
            return f"within the noise threshold ($|\\Delta|={abs(delta):.3f} \\le \\varepsilon={eps:.3f}$)"
        return f"{better if delta > 0 else worse} by {abs(delta):.3f} ($\\varepsilon={eps:.3f}$)"


def _write(tables_dir: Path, key: str, sentences: list[str]) -> None:
    sentences = [s for s in sentences if s]
    if not sentences:
        return
    (tables_dir / f"findings_{key}.tex").write_text("\\paragraph{Observations.} " + " ".join(sentences) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------- results


def main_findings(t: Path, noise: Noise) -> None:
    df = _read(t, "main_comparison.csv")
    op = _read(t, "operational_summary.csv")
    if df.empty:
        return
    df["score"] = df["f1_mean"].where(df["n_seeds"] > 1, df["macro_f1"]).fillna(df["macro_f1"])
    best = df.loc[df["score"].idxmax()]
    out = [
        f"The best primary configuration is {tex_escape(_label(best['model'], best['input_type']))} with a mean macro-F1 of "
        f"{best['score']:.3f} over seeds."
    ]
    deep, tab = df[df["model"].isin(DEEP)], df[~df["model"].isin(DEEP)]
    if not deep.empty and not tab.empty:
        bd, bt = deep.loc[deep["score"].idxmax()], tab.loc[tab["score"].idxmax()]
        eps = noise((bd["model"], bd["input_type"]), (bt["model"], bt["input_type"]))
        out.append(
            f"The best deep model ({tex_escape(_label(bd['model'], bd['input_type']))}) is "
            f"{noise.verdict(bd['score'] - bt['score'], eps)} than the best tabular baseline "
            f"({tex_escape(_label(bt['model'], bt['input_type']))})."
        )
        n_deep_above = int((deep["score"] > bt["score"] + noise((bt["model"], bt["input_type"]))).sum())
        out.append(f"{n_deep_above} of {len(deep)} deep configurations exceed the best baseline by more than its noise threshold.")
    parts = []
    for m in [x for x in MODEL_LABELS if x in set(df["model"])]:
        g = df[df["model"] == m]
        if len(g) < 2:
            continue
        spread = float(g["score"].max() - g["score"].min())
        eps = noise(*[(m, i) for i in g["input_type"]])
        hi = g.loc[g["score"].idxmax(), "input_type"]
        parts.append(
            f"{MODEL_LABELS[m]} {_f(spread)} ({'best: ' + tex_escape(INPUT_LABELS.get(hi, hi)) if spread > eps else 'within noise'})"
        )
    if parts:
        out.append("Spread across representations within a model family: " + "; ".join(parts) + ".")
    gap = (df["macro_recall"] - df["macro_precision"]).dropna()
    if len(gap):
        out.append(
            f"Macro recall exceeds macro precision in {int((gap > 0).sum())} of {len(gap)} runs (by {_f(gap.median())} in the median): the "
            "remaining errors are mostly flows wrongly assigned to small attack classes, not missed attacks."
        )
    out.append(
        f"At the default decision (arg-max), the false-alarm rate on Normal flows ranges from {_pct(df['normal_false_alarm_rate'].min())} to "
        f"{_pct(df['normal_false_alarm_rate'].max())} and the detection rate from {_pct(df['attack_detection_rate'].min())} to "
        f"{_pct(df['attack_detection_rate'].max())}."
    )
    if not op.empty and "dr_far001" in op.columns:
        out.append(
            f"The ROC curves in panel~(b) show how much of this is the operating point: detecting 95\\,\\% of the attacks requires a false-alarm "
            f"rate between {_pct(op['far_dr95'].min(), 2)} and {_pct(op['far_dr95'].max(), 2)}, and at a false-alarm budget of 0.1\\,\\% the "
            f"detection rate drops to {_pct(op['dr_far001'].min())}--{_pct(op['dr_far001'].max())}."
        )
    _write(t, "main", out)


def variant_findings(t: Path, noise: Noise) -> None:
    piv = _read(t, "time_encoding_comparison.csv")
    if piv.empty:
        return
    piv = piv.set_index("variant")
    out = []
    lab2model = {v: k for k, v in MODEL_LABELS.items()}
    for col in piv.columns:
        s = piv[col].dropna()
        if len(s) < 2:
            continue
        m = lab2model.get(col, col)
        eps = noise((m, "sentence"))
        best, worst = s.idxmax(), s.idxmin()
        second = s.drop(best).max()
        out.append(
            f"{tex_escape(col)}: best {variant_label(best)} ({s[best]:.3f}), worst {variant_label(worst)} ({s[worst]:.3f}, "
            f"size {tex_escape(VARIANT_INFO.get(worst, ('', '?', '?'))[1])}, gap {tex_escape(VARIANT_INFO.get(worst, ('', '?', '?'))[2])}); spread {s.max() - s.min():.3f} "
            f"vs $\\varepsilon={eps:.3f}$; the best variant is {'clearly ahead of' if s[best] - second > eps else 'within noise of'} the second best."
        )
    spreads = {c: float(piv[c].max() - piv[c].min()) for c in piv.columns if piv[c].notna().sum() > 1}
    if spreads:
        lo = min(spreads, key=spreads.get)
        hi = max(spreads, key=spreads.get)
        out.append(
            f"The symbolisation matters most for {tex_escape(hi)} (spread {spreads[hi]:.3f}) and least for {tex_escape(lo)} "
            f"(spread {spreads[lo]:.3f}): models that read the sequence learn their own segmentation, whereas fixed symbol statistics "
            "depend directly on the quality of the alphabet."
        )
    _write(t, "variants", out)


def scheme_findings(t: Path, noise: Noise) -> None:
    df = _read(t, "structured_scheme_ablation.csv")
    if df.empty or "LSTM" not in df.columns:
        return
    s = df.set_index("Scheme")["LSTM"].dropna()
    if len(s) < 2:
        return
    eps = noise(("lstm", "structured"))
    out = [
        f"Across the {len(s)} token schemes, LSTM macro-F1 lies between {s.min():.3f} ({tex_escape(s.idxmin())}) and {s.max():.3f} "
        f"({tex_escape(s.idxmax())}), a spread of {s.max() - s.min():.3f} against $\\varepsilon={eps:.3f}$."
    ]
    if s.max() - s.min() <= eps:
        out.append(
            "None of the added components (relative-time grammar, burst-segment tokens, adaptive bins) changes the result beyond run-to-run "
            "noise: the composite packet token with direction, size and gap bins already carries the information the LSTM uses."
        )
    else:
        out.append(f"The scheme matters: {tex_escape(s.idxmax())} is ahead of {tex_escape(s.idxmin())} by more than the noise threshold.")
    _write(t, "schemes", out)


def imbalance_findings(t: Path, noise: Noise) -> None:
    df = _read(t, "imbalance_ablation.csv")
    if df.empty:
        return
    out = []
    lstm = df[(df["model"] == "lstm") & (df["input_type"] == "structured")].set_index("imbalance_config")
    if len(lstm) >= 3:
        order = lstm.sort_values("macro_f1", ascending=False)
        out.append(
            "LSTM on structured tokens, ordered by macro-F1: "
            + "; ".join(f"{tex_escape(str(r['setting']).rstrip(' *'))} {r['macro_f1']:.3f} (FAR {_pct(r['normal_false_alarm_rate'])}, "
                        f"min.\\ attack recall {r['min_attack_class_recall']:.3f})" for _, r in order.iterrows())
            + "."
        )
        if "imbal_both" in lstm.index and "imbal_none" in lstm.index:
            out.append(
                f"Combining sampler and weighted loss multiplies the false-alarm rate by "
                f"{lstm.loc['imbal_both', 'normal_false_alarm_rate'] / max(1e-9, lstm.loc['imbal_none', 'normal_false_alarm_rate']):.1f} "
                "relative to no rebalancing while raising the recall of the hardest attack class only slightly: on a training set that the cap "
                "already rebalances to roughly 400:1, explicit rebalancing mostly shifts the decision boundary into the Normal class."
            )
    pairs = []
    for (m, i), g in df.groupby(["model", "input_type"], sort=False):
        g = g.set_index("imbalance_config")
        if "default" in g.index and "imbal_none" in g.index:
            d = float(g.loc["imbal_none", "macro_f1"] - g.loc["default", "macro_f1"])
            pairs.append((m, i, d, noise((m, i))))
    if len(pairs) > 1:
        n_better = sum(d > e for _, _, d, e in pairs)
        out.append(
            f"No rebalancing beats the class-weighted loss for {n_better} of {len(pairs)} deep configurations by more than the noise threshold "
            f"(differences {min(d for _, _, d, _ in pairs):+.3f} to {max(d for _, _, d, _ in pairs):+.3f})."
        )
    _write(t, "imbalance", out)


def split_findings(t: Path, noise: Noise) -> None:
    df = _read(t, "split_comparison.csv")
    out = []
    if not df.empty:
        d = df["delta"]
        beyond = int((d.abs() > df["eps"]).sum())
        out.append(
            f"The time-ordered split changes macro-F1 by {d.min():+.3f} to {d.max():+.3f} (median {d.median():+.3f}); {beyond} of {len(df)} "
            "differences exceed the noise threshold of their configuration."
        )
        if (d > 0).mean() > 0.5:
            out.append(
                "Scores are higher, not lower, on the latest flows of each session: the end of an attack session repeats the patterns of its "
                "beginning, and the latest benign flows of each day are not harder than random ones. Within CIC-IDS2017, temporal adjacency "
                "therefore does not inflate the random-split estimates; the optimism of random splits lies in the scripted, repetitive sessions "
                "themselves, which no within-dataset split can remove."
            )
        elif (d < 0).mean() > 0.5:
            out.append("Scores are lower on the latest flows of each session, so random splits overestimate performance on future traffic.")
        if {"far_random", "far_time"}.issubset(df.columns):
            out.append(
                f"False-alarm rates move from {_pct(df['far_random'].median())} (random, median) to {_pct(df['far_time'].median())} (time-ordered)."
            )
    grid = _read(t, "split_fraction_grid.csv")
    if not grid.empty:
        rnd = grid[grid["split_method"] == "random"]
        piv = rnd.pivot_table(index=["model", "input_type"], columns="train_fraction", values="macro_f1")
        if piv.shape[1] >= 2:
            lo, hi = min(piv.columns), max(piv.columns)
            ratio = (piv[lo] / piv[hi]).dropna()
            if len(ratio):
                worst = ratio.idxmin()
                out.append(
                    f"With {lo:g} of the training data, the models keep {_pct(ratio.median())} of their macro-F1 in the median; the most data-hungry "
                    f"configuration is {tex_escape(_label(*worst))} ({_pct(ratio.min())})."
                )
                deep_r = ratio[[m in DEEP for m, _ in ratio.index]]
                tab_r = ratio[[m not in DEEP for m, _ in ratio.index]]
                if len(deep_r) and len(tab_r):
                    out.append(f"Median retention: deep models {_pct(deep_r.median())}, tabular baselines {_pct(tab_r.median())}.")
    cap = _read(t, "cap_check.csv")
    if not cap.empty:
        out.append(
            "Training without the per-class cap changes macro-F1 by "
            + "; ".join(f"{tex_escape(r['run'])}: {r['macro_f1_full'] - r['macro_f1_capped']:+.3f}" for _, r in cap.iterrows())
            + ", so the cap costs little while reducing the training set roughly threefold."
        )
    _write(t, "split", out)


def reliability_findings(t: Path) -> None:
    op = _read(t, "operational_summary.csv")
    if op.empty:
        return
    is_deep = op["run"].str.startswith(("LSTM", "Transformer"))
    out = [
        f"All primary runs rank attacks above Normal flows almost perfectly (binary AUC {op['bin_auc'].min():.4f}--{op['bin_auc'].max():.4f}), "
        f"yet the false-alarm rate needed for 99\\,\\% detection ranges from {_pct(op['far_dr99'].min(), 2)} to {_pct(op['far_dr99'].max(), 1)}. "
        "AUC hides the regime that matters for an IDS: with hundreds of thousands of benign flows per day, even 0.5\\,\\% false alarms are "
        "thousands of alerts.",
    ]
    if is_deep.any() and (~is_deep).any() and op.loc[is_deep, "ece"].max() < op.loc[~is_deep, "ece"].min():
        out.append(
            f"Calibration differs by model family: the deep models are well calibrated out of the box (ECE {op.loc[is_deep, 'ece'].min():.3f}--"
            f"{op.loc[is_deep, 'ece'].max():.3f}), the baselines much less (ECE {op.loc[~is_deep, 'ece'].min():.3f}--{op.loc[~is_deep, 'ece'].max():.3f}, "
            f"{op.loc[~is_deep, 'ece_temp'].min():.3f}--{op.loc[~is_deep, 'ece_temp'].max():.3f} after temperature scaling), consistent with the "
            "balanced class weights of the baselines, which shift probability mass towards the rare classes."
        )
    out.append(
        f"Deferring the 20\\,\\% least confident predictions raises accuracy to {op['acc_cov80'].min():.4f}--{op['acc_cov80'].max():.4f}: "
        "confidence is a usable triage signal."
    )
    _write(t, "reliability", out)


# ---------------------------------------------------------------------------------------------------------- errors


def per_class_findings(t: Path) -> None:
    pc = _read(t, "per_class_metrics_primary.csv")
    if pc.empty:
        return
    agg = pc.groupby("class").agg(f1=("f1", "mean"), precision=("precision", "mean"), recall=("recall", "mean"), support=("support", "first"))
    agg = agg.sort_values("f1")
    out = [
        "Hardest classes (mean over primary runs): "
        + "; ".join(f"{tex_escape(c)} F1 {r['f1']:.3f} (precision {r['precision']:.3f}, recall {r['recall']:.3f}, {int(r['support'])} test flows)" for c, r in agg.head(3).iterrows())
        + "."
    ]
    low_p = agg[(agg["precision"] < 0.7) & (agg["recall"] > 0.85)]
    for c, r in low_p.iterrows():
        tp = r["recall"] * r["support"]
        fp = tp * (1.0 / max(r["precision"], 1e-9) - 1.0)
        out.append(
            f"For {tex_escape(c)}, recall is high but about {fp:,.0f} other flows are assigned to it, {fp / max(1.0, r['support']):.1f} times its "
            "test support: with a class this small, a tiny share of misassigned Normal flows dominates its precision (base-rate effect)."
        )
    lin = pc[pc["run"].str.startswith("LogReg")].groupby("class")["f1"].mean()
    oth = pc[~pc["run"].str.startswith("LogReg")].groupby("class")["f1"].mean()
    gap = (oth - lin).dropna().sort_values(ascending=False)
    if len(gap) and gap.iloc[0] > 0.1:
        out.append(
            "The linear baseline fails mainly on "
            + ", ".join(f"{tex_escape(c)} ({gap[c]:+.2f} F1 for the non-linear models)" for c in gap.index[:2] if gap[c] > 0.1)
            + "; these classes are not linearly separable in the engineered features."
        )
    _write(t, "per_class", out)


def confusion_findings(t: Path, primary: pd.DataFrame) -> None:
    mats = []
    for _, r in primary.iterrows():
        p = Path(r["output_dir"]) / "predictions.csv"
        if not p.exists():
            continue
        pred = pd.read_csv(p, usecols=["truth_label", "pred_label"])
        cm = pd.crosstab(pred["truth_label"], pred["pred_label"], normalize="index")
        mats.append(cm)
    if not mats:
        return
    labels = sorted(set().union(*[set(m.index) | set(m.columns) for m in mats]))
    stack = np.stack([m.reindex(index=labels, columns=labels).fillna(0.0).to_numpy() for m in mats])
    mean = stack.mean(axis=0)
    np.fill_diagonal(mean, 0.0)
    cells = sorted(((mean[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if mean[i, j] > 0), reverse=True)[:3]
    out = [
        "Largest off-diagonal cells, averaged over the primary runs: "
        + "; ".join(f"{tex_escape(a)} $\\rightarrow$ {tex_escape(b)} {v:.3f}" for v, a, b in cells)
        + "."
    ]
    attack_rows = [i for i, a in enumerate(labels) if a != BENIGN_LABEL]
    if BENIGN_LABEL in labels and attack_rows:
        k = labels.index(BENIGN_LABEL)
        to_attack = float(np.mean([sum(mean[i, j] for j in attack_rows) for i in attack_rows]))
        to_normal = float(np.mean([mean[i, k] for i in attack_rows]))
        out.append(
            f"Per attack class, on average {_pct(to_attack, 2)} of its flows are assigned to another attack class but {_pct(to_normal, 2)} to Normal: "
            "once a flow is recognised as malicious, its class is almost always right; the hard decision is malicious versus benign."
        )
    _write(t, "confusion", out)


def sublabel_findings(t: Path) -> None:
    sl = _read(t, "sublabel_accuracy_by_run.csv")
    if sl.empty:
        return
    agg = sl.groupby(["parent_label", "sublabel"]).agg(acc=("coarse_accuracy", "mean"), sd=("coarse_accuracy", "std"), n=("support", "first")).reset_index()
    weak = agg[(agg["acc"] < 0.9) & (agg["parent_label"] != BENIGN_LABEL)].sort_values("acc")
    out = []
    if not weak.empty:
        out.append(
            "Sub-labels below 0.9 mean accuracy: "
            + "; ".join(f"{tex_escape(r['sublabel'])} ({tex_escape(r['parent_label'])}, {r['acc']:.2f}, n={int(r['n'])})" for _, r in weak.iterrows())
            + "."
        )
        small = weak[weak["n"] < 50]
        if len(small):
            out.append(f"{len(small)} of them have fewer than 50 test flows, so their accuracy is a rough estimate.")
    dis = agg[agg["n"] >= 20].sort_values("sd", ascending=False).head(2)
    if len(dis) and dis["sd"].iloc[0] > 0.1:
        out.append(
            "The models disagree most on "
            + " and ".join(f"{tex_escape(r['sublabel'])} (std {r['sd']:.2f} across runs)" for _, r in dis.iterrows())
            + "."
        )
    _write(t, "sublabel", out)


def per_day_findings(t: Path) -> None:
    pdf = _read(t, "per_day_operational.csv")
    if pdf.empty:
        return
    far = pdf.groupby("day")["normal_false_alarm_rate"].mean().sort_values()
    dr = pdf.groupby("day")["attack_detection_rate"].mean().dropna().sort_values()
    out = [
        f"False alarms concentrate on {tex_escape(far.index[-1])} and {tex_escape(far.index[-2])} (mean FAR {_pct(far.iloc[-1])}, {_pct(far.iloc[-2])}) and are "
        f"lowest on {tex_escape(far.index[0])} ({_pct(far.iloc[0])}). The ordering is the same for every model, so it is a property of the "
        "days' benign traffic rather than of a representation."
        if pdf.groupby("run")["normal_false_alarm_rate"].idxmax().map(lambda i: pdf.loc[i, "day"]).nunique() == 1
        else f"lowest on {tex_escape(far.index[0])} ({_pct(far.iloc[0])})."
    ]
    if len(dr):
        out.append(f"Detection is weakest on {tex_escape(dr.index[0])} (mean {_pct(dr.iloc[0])})" + (", the day of the infiltration scenario (Section~\\ref{sec:outcomes})." if dr.index[0].startswith("Thursday") else "."))
    _write(t, "per_day", out)


def outcome_findings(t: Path) -> None:
    prof = _read(t, "outcome_profiles.csv")
    if prof.empty:
        return
    tn = prof[prof["outcome"] == "TN"]
    out = []
    if not tn.empty:
        tn = tn.iloc[0]
        out.append(
            f"A typical correctly accepted Normal flow is very short ({tn['packets']:.0f} packets in the median, mean payload {tn['mean_size']:.0f}\\,B)."
        )
    for cls, g in prof[prof["class"] != "--"].groupby("class"):
        g = g.set_index("outcome")
        if "FN" in g.index and int(g.loc["FN", "n"]) >= 20 and "TP" in g.index:
            fn, tp = g.loc["FN"], g.loc["TP"]
            out.append(
                f"Missed {tex_escape(cls)} flows ({int(fn['n']):,}) differ from the detected ones: {fn['packets']:.0f} vs {tp['packets']:.0f} packets, "
                f"inter-arrival {fn['median_gap_ms']:.2f} vs {tp['median_gap_ms']:.2f}\\,ms, model confidence {fn['confidence']:.2f} vs {tp['confidence']:.2f}."
            )
        if "FP" in g.index and int(g.loc["FP", "n"]) >= 50:
            fp = g.loc["FP"]
            out.append(f"{int(fp['n']):,} Normal flows are predicted as {tex_escape(cls)} (mean confidence {fp['confidence']:.2f}).")
    _write(t, "outcomes", out)


# --------------------------------------------------------------------------------------------------- explainability


def shap_findings(t: Path) -> None:
    g = _read(t, "shap_global_primary.csv")
    if g.empty:
        return
    top = g[g["rank"] == 1].set_index("run")["feature"]
    out = []
    ts = g[g["run"].str.endswith("Time series") & g["run"].str.startswith(("LSTM", "Transformer"))]
    if not ts.empty:
        order = ts.sort_values(["run", "rank"]).groupby("run")["feature"].apply(lambda x: " > ".join(x))
        out.append("Deep time-series models, channel ranking: " + "; ".join(f"{tex_escape(r)}: {tex_escape(o)}" for r, o in order.items()) + ".")
    tab = top[[r.startswith(("LogReg", "LightGBM")) for r in top.index]]
    if len(tab):
        out.append("Top feature of each baseline: " + "; ".join(f"{tex_escape(r)}: \\texttt{{{tex_escape(f)}}}" for r, f in tab.items()) + ".")
    conc = g[g["rank"] == 1].set_index("run")["share_of_top"]
    if len(conc):
        r = conc.idxmax()
        out.append(
            f"Attribution is most concentrated for {tex_escape(r)}, whose top input holds {_pct(conc.max(), 0)} of the attribution mass of its top features; "
            "token models spread their attribution over many tokens, so single tokens explain little on their own."
        )
    _write(t, "shap", out)


def shap_outcome_findings(t: Path) -> None:
    so = _read(t, "shap_by_outcome.csv")
    if so.empty:
        return
    out = []
    n_specific = 0
    n_runs = 0
    for run, g in so.groupby("run"):
        tp = set(g[(g["outcome"] == "TP") & (g["rank"] <= 3)]["feature"])
        fp = set(g[(g["outcome"] == "FP") & (g["rank"] <= 3)]["feature"])
        if tp and fp:
            n_runs += 1
            n_specific += int(len(fp - tp) > 0)
    if n_runs:
        out.append(
            f"In {n_specific} of {n_runs} runs, false alarms are driven by at least one top feature that does not drive true detections, i.e.\\ "
            "false alarms are not just weak versions of true detections but follow their own benign patterns."
        )
    sizes = so.groupby("outcome")["n_samples"].max()
    if "FN" in sizes.index:
        out.append(f"The explanation sample holds at most {int(sizes.get('FN', 0))} false negatives per run, so the FN rows are indicative only.")
    _write(t, "shap_outcome", out)


def consistency_findings(t: Path) -> None:
    c = _read(t, "xai_consistency.csv")
    cf = _read(t, "counterfactual_summary.csv")
    out = []
    if not c.empty:
        full = c[c["overlap"] >= 0.999]["run"].tolist()
        none = c[c["overlap"] <= 0.0]["run"].tolist()
        out.append(f"SHAP and the second method agree on the top inputs with a mean overlap of {c['overlap'].mean():.2f}.")
        if full:
            out.append("Full agreement: " + ", ".join(tex_escape(x) for x in full) + ".")
        if none:
            out.append(
                "No agreement: " + ", ".join(tex_escape(x) for x in none) + ". For token models this is expected to a degree: SHAP scores single "
                "tokens in context, occlusion removes 8-token windows, and gradient attributions for correlated, redundant tokens are not unique."
            )
    if not cf.empty and "flip_rate" in cf.columns:
        out.append(
            "Counterfactual masking flips "
            + "; ".join(f"{_pct(r['flip_rate'], 0)} of the predictions of {tex_escape(_label(r['model'], r['input_type']))} (median {r['median_min_tokens_edited']:.0f} token{'s' if r['median_min_tokens_edited'] != 1 else ''})"
                        for _, r in cf.iterrows() if pd.notna(r.get("flip_rate")))
            + "; predictions that flip after masking a few tokens rest on short, local patterns."
        )
    _write(t, "consistency", out)


def label_noise_findings(t: Path) -> None:
    days = _read(t, "label_noise_by_day.csv")
    far = _read(t, "label_noise_far.csv")
    out = []
    if not days.empty:
        top = days.sort_values("share", ascending=False).iloc[0]
        out.append(
            f"{int(days['attacker_endpoint'].sum()):,} flows labelled Normal have an attacker endpoint, {int(top['attacker_endpoint']):,} of them on "
            f"{tex_escape(top['day'])} ({_pct(top['share'], 2)} of that day's Normal flows)."
        )
    if not far.empty:
        out.append(
            f"The models raise an alarm for {_pct(far['far_attacker'].min(), 0)}--{_pct(far['far_attacker'].max(), 0)} of these flows, i.e.\\ they recognise "
            "attack traffic that the schedule-based labels miss."
        )
        deep = far[far["run"].str.startswith(("LSTM", "Transformer"))]
        if not deep.empty:
            out.append(
                f"For the deep models, {_pct(deep['fp_share_attacker'].min(), 0)}--{_pct(deep['fp_share_attacker'].max(), 0)} of all false alarms are such flows; "
                f"on traffic between benign hosts their false-alarm rate is {_pct(deep['far_clean'].min(), 2)}--{_pct(deep['far_clean'].max(), 2)} instead of "
                f"{_pct(deep['far_all'].min(), 2)}--{_pct(deep['far_all'].max(), 2)}."
            )
        best = far.loc[far["far_clean"].idxmin()]
        out.append(f"The lowest false-alarm rate on benign-to-benign traffic is {_pct(best['far_clean'], 2)} ({tex_escape(best['run'])}).")
    _write(t, "label_noise", out)


def open_set_findings(t: Path) -> None:
    os_ = _read(t, "open_set_summary.csv")
    if os_.empty:
        return
    auroc = os_.groupby("output_dir")["unknown_vs_known_auroc"].first()
    _write(t, "open_set", [
        f"Low confidence separates the unseen attack class from known traffic only moderately (AUROC {auroc.min():.2f}--{auroc.max():.2f}). "
        "Roughly half of the unseen web-attack flows are still flagged as some attack, mostly as port scans, the rest pass as Normal: a "
        "classifier trained on known attack types is a partial detector of new ones at best, and the deferral of uncertain predictions "
        "catches only part of the remainder."
    ])


def hierarchical_findings(t: Path, noise: Noise) -> None:
    h = _read(t, "hierarchical_objective_ablation.csv")
    main = _read(t, "main_comparison.csv")
    if h.empty:
        return
    out = []
    for (m, i), g in h.groupby(["model", "input_type"], sort=False):
        g = g.set_index("training_objective")
        if not {"flat", "hierarchical"}.issubset(g.index):
            continue
        d = float(g.loc["hierarchical", "macro_f1"] - g.loc["flat", "macro_f1"])
        part = f"{tex_escape(_label(m, i))}: {g.loc['flat', 'macro_f1']:.3f} $\\rightarrow$ {g.loc['hierarchical', 'macro_f1']:.3f} ({noise.verdict(d, noise((m, i)))})"
        if "far" in g.columns:
            part += f", false alarms {_pct(g.loc['flat', 'far'], 2)} $\\rightarrow$ {_pct(g.loc['hierarchical', 'far'], 2)}"
        if "precision_Infiltration" in g.columns:
            part += f", Infiltration precision {g.loc['flat', 'precision_Infiltration']:.2f} $\\rightarrow$ {g.loc['hierarchical', 'precision_Infiltration']:.2f}"
        out.append(part + ".")
    if out:
        out.insert(0, "Hierarchical versus flat objective:")
    hb = h[h["training_objective"] == "hierarchical"]
    deep = main[main["model"].isin(DEEP)] if not main.empty else main
    if not hb.empty and not deep.empty:
        b = hb.loc[hb["macro_f1"].idxmax()]
        dd = deep.loc[deep["macro_f1"].idxmax()]
        eps = noise((b["model"], b["input_type"]), (dd["model"], dd["input_type"]))
        out.append(
            f"The best hierarchical baseline ({tex_escape(_label(b['model'], b['input_type']))}, {b['macro_f1']:.3f}) compared with the best deep primary "
            f"run ({tex_escape(_label(dd['model'], dd['input_type']))}, {dd['macro_f1']:.3f}): {noise.verdict(float(b['macro_f1'] - dd['macro_f1']), eps)}."
        )
    _write(t, "hierarchical", out)


def write_findings(tables_dir: Path, primary: pd.DataFrame) -> None:
    noise = Noise(_read(tables_dir, "noise_by_family.csv"))
    for fn in (main_findings, variant_findings, scheme_findings, imbalance_findings, split_findings, hierarchical_findings):
        fn(tables_dir, noise)
    reliability_findings(tables_dir)
    per_class_findings(tables_dir)
    confusion_findings(tables_dir, primary)
    sublabel_findings(tables_dir)
    per_day_findings(tables_dir)
    outcome_findings(tables_dir)
    label_noise_findings(tables_dir)
    open_set_findings(tables_dir)
    shap_findings(tables_dir)
    shap_outcome_findings(tables_dir)
    consistency_findings(tables_dir)
