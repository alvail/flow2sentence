"""Validation-based configuration selection of the staged pipeline (the test split is never used).

--stage imbalance  imbalance handling of the deep models, chosen among the imbalance-ablation runs of the LSTM on
                   structured tokens; writes <root>/selected_imbalance.{json,env} (SEL_IMBALANCE, SEL_IMBALANCE_FLAGS)
--stage variants   transcription variant per model (screening stage); writes <root>/selected_variants.{json,env}
                   (SEL_LOGREG, SEL_LIGHTGBM, SEL_LSTM, SEL_TRANSFORMER). The Transformer reuses the LSTM's choice
                   because both read the transcription as byte tokens. Deep runs are compared under the selected
                   imbalance handling.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

DEFAULT_SEED = 9
SCREENED_MODELS = ["logreg", "lightgbm", "lstm"]
DEEP_MODELS = {"lstm", "transformer"}
IMBALANCE_FLAGS = {
    "default": "--class-weighted-loss",
    "imbal_none": "",
    "imbal_sampler_only": "--weighted-sampler",
    "imbal_both": "--weighted-sampler --class-weighted-loss",
}


def _bash_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _reference(summary: pd.DataFrame, cap: int) -> pd.DataFrame:
    df = summary.copy()
    for col in ["imbalance_config", "split_method", "training_objective", "open_set_holdout_label", "truncation_strategy", "structured_token_scheme"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    df["imbalance_config"] = df["imbalance_config"].replace("", "default")
    return df[
        (df["data_scope"] == "union")
        & (df["split_method"] == "random")
        & (pd.to_numeric(df["train_fraction"], errors="coerce") >= 0.999)
        & (df["training_objective"].isin(["flat", ""]))
        & (df["open_set_holdout_label"] == "")
        & (df["truncation_strategy"].isin(["", "tail"]))
        & (pd.to_numeric(df["seed"], errors="coerce").fillna(DEFAULT_SEED) == DEFAULT_SEED)
        & (pd.to_numeric(df["train_cap_per_class"], errors="coerce").fillna(0) == cap)
    ]


def deep_imbalance(root: Path) -> str:
    path = root / "selected_imbalance.json"
    if path.exists():
        return str(json.loads(path.read_text(encoding="utf-8")).get("imbalance_config", "default"))
    return "default"


def select_imbalance(summary: pd.DataFrame, cap: int) -> dict[str, object]:
    df = _reference(summary, cap)
    g = df[(df["model"] == "lstm") & (df["input_type"] == "structured") & (df["structured_token_scheme"].isin(["", "full"]))]
    g = g[g["imbalance_config"].isin(IMBALANCE_FLAGS)].dropna(subset=["val_macro_f1"])
    if g.empty:
        raise SystemExit("[SELECT] No completed imbalance-ablation runs (LSTM / structured) with a validation score.")
    best = g.sort_values("val_macro_f1", ascending=False).iloc[0]
    return {
        "imbalance_config": str(best["imbalance_config"]),
        "flags": IMBALANCE_FLAGS[str(best["imbalance_config"])],
        "val_macro_f1": float(best["val_macro_f1"]),
        "candidates": {str(r["imbalance_config"]): float(r["val_macro_f1"]) for _, r in g.iterrows()},
    }


def select_variants(summary: pd.DataFrame, cap: int, deep_imb: str) -> dict[str, dict[str, object]]:
    df = _reference(summary, cap)
    ref_imb = df["model"].map(lambda m: deep_imb if m in DEEP_MODELS else "default")
    df = df[(df["input_type"] == "sentence") & (df["imbalance_config"] == ref_imb)]
    out: dict[str, dict[str, object]] = {}
    for model in SCREENED_MODELS:
        g = df[df["model"] == model].dropna(subset=["val_macro_f1"])
        if g.empty:
            continue
        best = g.sort_values("val_macro_f1", ascending=False).iloc[0]
        out[model] = {"variant": str(best["variant"]), "val_macro_f1": float(best["val_macro_f1"]), "candidates": int(len(g))}
    if "lstm" in out:
        out["transformer"] = dict(out["lstm"], inherited_from="lstm")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments-root", required=True)
    parser.add_argument("--train-cap-per-class", type=int, default=0)
    parser.add_argument("--stage", choices=["imbalance", "variants"], default="variants")
    args = parser.parse_args()
    root = Path(args.experiments_root)
    summary = pd.read_csv(root / "summary.csv")
    cap = int(args.train_cap_per_class)
    if args.stage == "imbalance":
        chosen = select_imbalance(summary, cap)
        (root / "selected_imbalance.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
        env = f"SEL_IMBALANCE={_bash_quote(str(chosen['imbalance_config']))}\nSEL_IMBALANCE_FLAGS={_bash_quote(str(chosen['flags']))}\n"
        (root / "selected_imbalance.env").write_text(env, encoding="utf-8", newline="\n")
        cands = ", ".join(f"{k} {v:.4f}" for k, v in sorted(chosen["candidates"].items(), key=lambda kv: -kv[1]))
        print(f"[SELECT] deep imbalance handling: {chosen['imbalance_config']} (val macro-F1: {cands})")
        return
    chosen_v = select_variants(summary, cap, deep_imbalance(root))
    missing = [m for m in SCREENED_MODELS if m not in chosen_v]
    if missing:
        raise SystemExit(f"[SELECT] No completed screening runs with a validation score for: {missing}")
    (root / "selected_variants.json").write_text(json.dumps(chosen_v, indent=2), encoding="utf-8")
    lines = [f"SEL_{m.upper()}={_bash_quote(str(v['variant']))}" for m, v in chosen_v.items()]
    (root / "selected_variants.env").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for m, v in chosen_v.items():
        print(f"[SELECT] {m}: {v['variant']} (val macro-F1 {v['val_macro_f1']:.4f}, {v['candidates']} candidates)")


if __name__ == "__main__":
    main()
