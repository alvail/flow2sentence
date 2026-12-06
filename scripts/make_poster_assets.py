"""Build the assets of the A0 project poster (docs/poster).

1. Extracts the Roboto fonts of the TU Wien Informatics poster template.
2. Writes ``template_clean.pdf``: the template with the placeholder texts and the info box removed
   (header graphics untouched), used as the poster background.
3. Renders poster figures with large fonts from the report tables (docs/report/tables), so
   ``generate_report_assets.py`` must have been run before.

Usage: python scripts/make_poster_assets.py
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from common import PROJECT_ROOT as ROOT, resolve_project_path  # noqa: E402

TEMPLATE_DIR = ROOT / "docs" / "report" / "poster_templates"
POSTER_DIR = ROOT / "docs" / "poster"
TABLES = ROOT / "docs" / "report" / "tables"

INK = "#1d1d1b"
ACCENT = "#006699"
MUTED = "#5c7577"
LIGHT = "#b8c7c9"
WARN = "#c0504d"
MEDIUM = "Roboto Medium"  # family names of the template fonts; Light is the default
FIG_W = 10.1  # inches, equals one poster column (about 730 pt)

MODELS = ["logreg", "lightgbm", "lstm", "transformer"]
MODEL_NAMES = {"logreg": "LogReg", "lightgbm": "LightGBM", "lstm": "LSTM", "transformer": "Transformer"}
INPUTS = ["sentence", "structured", "timeseries"]
INPUT_NAMES = {"sentence": "Transcription", "structured": "Structured\ntokens", "timeseries": "Time series"}


def extract_fonts() -> Path:
    font_dir = POSTER_DIR / "fonts"
    font_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TEMPLATE_DIR / "Poster_Template.zip") as zf:
        for name in zf.namelist():
            base = name.rsplit("/", 1)[-1]
            if "Document fonts/" in name and base.startswith("Roboto-") and base.endswith(".ttf"):
                (font_dir / base).write_bytes(zf.read(name))
    return font_dir


def clean_template() -> None:
    """Remove placeholder texts and the info box; keep the header band and the TU Wien logo."""
    import pymupdf

    doc = pymupdf.open(TEMPLATE_DIR / "Poster_Template.pdf")
    page = doc[0]
    # Pass 1: info box text and its border (content area below the header band, which ends at y=572.6).
    page.add_redact_annot(pymupdf.Rect(30, 590, page.rect.width - 30, page.rect.height - 30), fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    # Pass 2: header placeholders (text only, the grey band and the logo stay).
    keep = "TU Wien Informatics"
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["text"].strip() and keep not in span["text"]:
                    page.add_redact_annot(pymupdf.Rect(span["bbox"]), fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    left = [s["text"] for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"]]
    assert all(keep in t or not t.strip() for t in left), left
    doc.save(POSTER_DIR / "template_clean.pdf", garbage=4, deflate=True)


def setup_matplotlib(font_dir: Path) -> None:
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    for ttf in font_dir.glob("*.ttf"):
        font_manager.fontManager.addfont(str(ttf))
    plt.rcParams.update({
        "font.family": "Roboto Light",
        "font.size": 24,
        "axes.titlesize": 26,
        "axes.labelsize": 24,
        "axes.labelweight": "light",
        "xtick.labelsize": 22,
        "ytick.labelsize": 22,
        "legend.fontsize": 21,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def _save(fig, name: str) -> None:
    out = POSTER_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def fig_classes() -> None:
    df = pd.read_csv(TABLES / "class_distribution.csv").sort_values("Flows")
    fig, ax = plt.subplots(figsize=(FIG_W, 4.6))
    colors = [MUTED if c == "Normal" else ACCENT for c in df["Class"]]
    ax.barh(df["Class"], df["Flows"], color=colors, height=0.7)
    ax.set_xscale("log")
    ax.set_xlim(300, 2e7)
    for y, (n, share) in enumerate(zip(df["Flows"], df["Share"])):
        ax.text(n * 1.15, y, f"{n:,}  ({100 * share:.2g} %)".replace("(0.0", "(0.0"), va="center", fontsize=20)
    ax.set_xlabel("Flows (log scale)")
    ax.tick_params(axis="y", length=0)
    _save(fig, "classes")


def fig_main_heatmap() -> None:
    main = pd.read_csv(TABLES / "main_comparison.csv")
    hier = pd.read_csv(TABLES / "hierarchical_objective_ablation.csv")
    rows = [("logreg", "LogReg"), ("lightgbm", "LightGBM"), ("lightgbm_h", "LightGBM\nhierarchical"),
            ("lstm", "LSTM"), ("transformer", "Transformer")]
    val = np.full((len(rows), len(INPUTS)), np.nan)
    std = np.full_like(val, np.nan)
    for i, (key, _) in enumerate(rows):
        for j, inp in enumerate(INPUTS):
            if key == "lightgbm_h":
                sel = hier[(hier.input_type == inp) & (hier.training_objective == "hierarchical")]
                if len(sel):
                    val[i, j] = sel.macro_f1.iloc[0]
            else:
                sel = main[(main.model == key) & (main.input_type == inp)]
                if len(sel):
                    val[i, j] = sel.macro_f1.iloc[0]
                    std[i, j] = sel.f1_std.iloc[0]
    fig, ax = plt.subplots(figsize=(FIG_W, 6.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("tu", ["#f2f5f5", "#9fc3d4", ACCENT])
    masked = np.ma.masked_invalid(val)
    ax.imshow(masked, cmap=cmap, vmin=0.70, vmax=0.98, aspect="auto")
    best = np.nanmax(val)
    for i in range(val.shape[0]):
        for j in range(val.shape[1]):
            if np.isnan(val[i, j]):
                ax.text(j, i, "–", ha="center", va="center", fontsize=26, color=MUTED)
                continue
            dark = val[i, j] > 0.90
            txt = f"{val[i, j]:.3f}"
            ax.text(j, i - (0.1 if not np.isnan(std[i, j]) else 0), txt, ha="center", va="center", fontsize=30,
                    fontfamily=MEDIUM if val[i, j] >= best - 0.01 else "Roboto Light",
                    color="white" if dark else INK)
            if not np.isnan(std[i, j]):
                ax.text(j, i + 0.28, f"± {std[i, j]:.3f}", ha="center", va="center", fontsize=18,
                        color="white" if dark else MUTED)
    ax.set_xticks(range(len(INPUTS)), [INPUT_NAMES[x] for x in INPUTS], fontfamily=MEDIUM)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(INPUTS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=4)
    ax.tick_params(which="minor", length=0)
    _save(fig, "main_heatmap")


def fig_operating() -> None:
    ops = pd.read_csv(TABLES / "operational_summary.csv")
    ops["model"] = ops["run"].str.split(" / ").str[0]
    ops["rep"] = ops["run"].str.split(" / ").str[1]
    reps = ["Sentence (transcription)", "Structured tokens", "Time series"]
    rep_lbl = ["Transcription", "Structured tokens", "Time series"]
    colors = [LIGHT, MUTED, ACCENT]
    models = ["LogReg", "LightGBM", "LSTM", "Transformer"]
    fig, ax = plt.subplots(figsize=(FIG_W, 5.0))
    width = 0.26
    x = np.arange(len(models))
    for k, (rep, lbl, c) in enumerate(zip(reps, rep_lbl, colors)):
        vals = [ops[(ops.model == m) & (ops.rep == rep)].dr_far001.iloc[0] for m in models]
        bars = ax.bar(x + (k - 1) * width, vals, width, label=lbl, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=17)
    ax.set_xticks(x, models)
    ax.set_ylim(0, 0.85)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "20", "40", "60", "80"])
    ax.set_ylabel("Detection rate (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False, handlelength=1.0,
              columnspacing=1.0)
    ax.tick_params(axis="x", length=0)
    _save(fig, "operating")


def fig_imbalance_hierarchical() -> None:
    imb = pd.read_csv(TABLES / "imbalance_ablation.csv")
    hier = pd.read_csv(TABLES / "hierarchical_objective_ablation.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(FIG_W, 4.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.38})
    labels = {"imbal_none": "none", "default": "class-\nweighted", "imbal_sampler_only": "sampler",
              "imbal_both": "both"}
    order = ["imbal_none", "default", "imbal_sampler_only", "imbal_both"]
    imb = imb.set_index("imbalance_config").loc[order]
    cols = [ACCENT] + [LIGHT] * 3
    bars = a.bar(range(4), imb.macro_f1, color=cols, width=0.7)
    for bar, f1, far, c in zip(bars, imb.macro_f1, imb.normal_false_alarm_rate, cols):
        a.text(bar.get_x() + bar.get_width() / 2, f1 + 0.004, f"{f1:.3f}", ha="center", va="bottom", fontsize=19)
        a.text(bar.get_x() + bar.get_width() / 2, 0.705, f"FAR\n{100 * far:.1f}%", ha="center", va="bottom",
               fontsize=16, color=WARN if far > 0.05 else ("white" if c == ACCENT else INK))
    a.set_xticks(range(4), [labels[o] for o in order], fontsize=18)
    a.set_ylim(0.70, 1.0)
    a.set_ylabel("Macro-F1")
    a.set_title("(a) LSTM: rebalancing", loc="left", fontsize=23, fontfamily=MEDIUM)
    a.tick_params(axis="x", length=0)

    x = np.arange(2)
    reps = ["sentence", "timeseries"]
    flat = [hier[(hier.input_type == r) & (hier.training_objective == "flat")].iloc[0] for r in reps]
    hie = [hier[(hier.input_type == r) & (hier.training_objective == "hierarchical")].iloc[0] for r in reps]
    for off, rows, c, lbl in [(-0.19, flat, LIGHT, "flat"), (0.19, hie, ACCENT, "hierarchical")]:
        bs = b.bar(x + off, [r.macro_f1 for r in rows], 0.36, color=c, label=lbl)
        txt = "white" if c == ACCENT else INK
        for bar, r in zip(bs, rows):
            b.text(bar.get_x() + bar.get_width() / 2, r.macro_f1 - 0.0015, f"{r.macro_f1:.3f}", ha="center",
                   va="top", fontsize=17, color=txt, rotation=90)
            b.text(bar.get_x() + bar.get_width() / 2, 0.902, f"FAR\n{100 * r.far:.1f}%", ha="center", va="bottom",
                   fontsize=15, color=txt)
    b.axhline(0.977, color=WARN, linestyle="--", linewidth=2)
    b.text(-0.45, 0.9785, "best LSTM 0.977", ha="left", va="bottom", fontsize=16, color=WARN)
    b.set_xticks(x, ["Transcr.", "Time series"], fontsize=18)
    b.set_ylim(0.90, 1.0)
    b.set_title("(b) LightGBM: objective", loc="left", fontsize=23, fontfamily=MEDIUM)
    b.legend(loc="upper left", frameon=False, fontsize=17, handlelength=1.0, ncol=2, columnspacing=0.6,
             bbox_to_anchor=(-0.02, 1.02))
    b.tick_params(axis="x", length=0)
    _save(fig, "imbalance_hierarchical")


def fig_label_noise() -> None:
    ln = pd.read_csv(TABLES / "label_noise_far.csv")
    ln["model"] = ln["run"].str.split(" / ").str[0]
    ln["rep"] = ln["run"].str.split(" / ").str[1]
    ln = ln[ln.rep == "Sentence (transcription)"].set_index("model").loc[["LogReg", "LightGBM", "LSTM",
                                                                          "Transformer"]]
    noise = 100 * ln.far_all * ln.fp_share_attacker
    clean = 100 * ln.far_all - noise
    fig, ax = plt.subplots(figsize=(FIG_W, 3.9))
    y = np.arange(len(ln))[::-1]
    ax.barh(y, clean, color=MUTED, height=0.62, label="other Normal flows")
    ax.barh(y, noise, left=clean, color=WARN, height=0.62, label="Normal flows with attacker endpoint")
    for yi, c, n, share in zip(y, clean, noise, ln.fp_share_attacker):
        ax.text(c + n + 0.05, yi, f"{c + n:.2f} %  ({100 * share:.0f} % suspect)", va="center", fontsize=19)
    ax.set_yticks(y, ln.index)
    ax.set_xlim(0, 4.6)
    ax.set_xlabel("False-alarm rate on Normal flows (%), transcription")
    ax.legend(loc="lower center", frameon=False, fontsize=18, ncol=2, bbox_to_anchor=(0.42, 0.98),
              handlelength=1.0, columnspacing=1.0)
    ax.tick_params(axis="y", length=0)
    _save(fig, "label_noise")


def _channel(feature: str) -> str:
    head = feature.split("_")[0]
    return {"gap": "Timing (gaps)", "size": "Payload size", "dir": "Direction"}.get(head, "Length")


def fig_shap_channels() -> None:
    prim = pd.read_csv(TABLES / "primary_runs.csv")
    shares = {}
    for _, r in prim[prim.input_type == "timeseries"].iterrows():
        d = resolve_project_path(r.output_dir) / "shap"
        if (d / "channel_importance.csv").exists():
            x = pd.read_csv(d / "channel_importance.csv")
            x["group"] = x["channel"].map(lambda c: _channel("gap" if c.startswith("gap") else c))
        elif (d / "feature_importance.csv").exists():
            x = pd.read_csv(d / "feature_importance.csv")
            x["group"] = x["feature"].map(_channel)
        else:
            continue
        g = x.groupby("group")["mean_abs_shap"].sum()
        shares[MODEL_NAMES[r.model]] = g / g.sum()
    if not shares:
        return
    df = pd.DataFrame(shares).T.fillna(0).loc[[m for m in ["LogReg", "LightGBM", "LSTM", "Transformer"]
                                                  if m in shares]]
    groups = ["Payload size", "Direction", "Timing (gaps)", "Length"]
    colors = [ACCENT, MUTED, "#e3a33b", LIGHT]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.7))
    y = np.arange(len(df))[::-1]
    left = np.zeros(len(df))
    for g, c in zip(groups, colors):
        v = df[g].values if g in df else np.zeros(len(df))
        ax.barh(y, v, left=left, color=c, height=0.62, label=g)
        for yi, l, vi in zip(y, left, v):
            if vi >= 0.08:
                ax.text(l + vi / 2, yi, f"{100 * vi:.0f}%", ha="center", va="center", fontsize=18,
                        color="white" if c in (ACCENT, MUTED) else INK)
        left += v
    ax.set_yticks(y, df.index)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50", "100"])
    ax.set_xlabel("Share of mean |SHAP| (%), time-series input")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.24), frameon=False, fontsize=18,
              handlelength=1.0, columnspacing=0.8)
    ax.tick_params(axis="y", length=0)
    for s in ["left", "bottom"]:
        ax.spines[s].set_visible(False)
    _save(fig, "shap_channels")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-template", action="store_true", help="Do not rebuild template_clean.pdf.")
    args = ap.parse_args()
    POSTER_DIR.mkdir(parents=True, exist_ok=True)
    font_dir = extract_fonts()
    if not args.skip_template:
        clean_template()
    setup_matplotlib(font_dir)
    fig_classes()
    fig_main_heatmap()
    fig_operating()
    fig_imbalance_hierarchical()
    fig_label_noise()
    fig_shap_channels()
    print(f"Poster assets written to {POSTER_DIR}")


if __name__ == "__main__":
    main()
