from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def top_k_substrings(sentences: list[str], k: int, ngram: int = 4) -> list[tuple[str, int]]:
    counter = Counter()
    for sentence in sentences:
        if len(sentence) < ngram:
            continue
        for i in range(len(sentence) - ngram + 1):
            counter[sentence[i : i + ngram]] += 1
    return counter.most_common(k)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze TP/FP/FN patterns from saved predictions.")
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--ngram", type=int, default=4)
    args = parser.parse_args()

    df = pd.read_csv(args.predictions_csv)
    required = {"sentence", "truth_label", "pred_label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    labels = sorted(df["truth_label"].unique().tolist())
    summary: dict[str, dict[str, object]] = defaultdict(dict)
    for label in labels:
        tp = df[(df["truth_label"] == label) & (df["pred_label"] == label)]
        fn = df[(df["truth_label"] == label) & (df["pred_label"] != label)]
        fp = df[(df["truth_label"] != label) & (df["pred_label"] == label)]
        summary[label] = {
            "tp_count": int(len(tp)),
            "fp_count": int(len(fp)),
            "fn_count": int(len(fn)),
            "tp_ngrams": top_k_substrings(tp["sentence"].astype(str).tolist(), args.top_k, ngram=args.ngram),
            "fp_ngrams": top_k_substrings(fp["sentence"].astype(str).tolist(), args.top_k, ngram=args.ngram),
            "fn_ngrams": top_k_substrings(fn["sentence"].astype(str).tolist(), args.top_k, ngram=args.ngram),
        }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote analysis to {output_path}")


if __name__ == "__main__":
    main()
