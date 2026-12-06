from __future__ import annotations

import argparse
import ast
import contextlib
import gc
import hashlib
import json
import os
import random
import re
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

from common import CIC_DAYS, PREPROCESSED_DIR, seed_everything

warnings.filterwarnings(
    "once",
    message=".*Deterministic behavior was enabled.*CuBLAS.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "once",
    message=".*cumsum_cuda_kernel does not have a deterministic implementation.*",
    category=UserWarning,
)


DEEP_MODELS = {"lstm", "transformer"}
TABULAR_MODELS = {"logreg", "lightgbm"}
# Structured tokens are built from the raw (size, gap, direction) triplets, so they do not depend
# on the flow2sentence transcription variant; a single pseudo-variant identifies them.
STRUCTURED_VARIANT = "structured-tokens"
TRIPLET_COLUMNS = ["Size", "Gap [ms]", "Directions"]
# Bump when a change alters results; runs recorded with an older protocol are treated as incomplete.
# v2: train-only vectoriser vocabulary; v3: shared train/validation/test split for all models and per-class training cap.
# 4: corrected Web Attack - Brute Force labels (victim 192.168.10.50); earlier runs are archived by the migration.
PROTOCOL_VERSION = 4
DEFAULT_SEED = 9


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-").lower()


def _stratified_sample_indices(y: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    """Class-balanced subsample (as balanced as class counts allow) used for explanation sets."""
    y = np.asarray(y)
    n_total = len(y)
    if n_total <= n_samples:
        return np.arange(n_total)
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per_class = max(1, n_samples // max(1, len(classes)))
    chosen: list[np.ndarray] = []
    for cls in classes:
        cls_idx = np.flatnonzero(y == cls)
        take = min(len(cls_idx), per_class)
        chosen.append(rng.choice(cls_idx, size=take, replace=False))
    picked = np.concatenate(chosen) if chosen else np.asarray([], dtype=np.int64)
    remaining = n_samples - len(picked)
    if remaining > 0:
        rest = np.setdiff1d(np.arange(n_total), picked, assume_unique=False)
        if len(rest):
            picked = np.concatenate([picked, rng.choice(rest, size=min(remaining, len(rest)), replace=False)])
    return np.sort(picked.astype(np.int64))


def robust_split(*arrays: Any, test_size: float, random_state: int, stratify: Any):
    try:
        return train_test_split(*arrays, test_size=test_size, random_state=random_state, stratify=stratify)
    except ValueError as exc:
        print(f"[WARN] Stratified split failed ({exc}). Falling back to non-stratified split.")
        return train_test_split(*arrays, test_size=test_size, random_state=random_state, stratify=None)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _chronological_group_split(
    *,
    y: np.ndarray,
    time_values: pd.Series,
    groups: pd.Series | None,
    test_size: float,
    val_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-ordered split within every (capture day, sub-label, class) group: the earliest flows of each group are used for
    training, the following ones for validation and the latest ones for testing. Every class (and attack session) is
    present in all partitions (groups with fewer than 3 flows go to training), and temporally adjacent near-duplicate flows cannot fall on both sides of a boundary
    except at the two cut points. (A single global cut by time would leave classes such as PortScan only in the
    validation/test part of CIC-IDS2017.)"""
    ts = pd.to_datetime(pd.Series(time_values).reset_index(drop=True), errors="coerce")
    if ts.isna().all():
        raise ValueError("Time-based split requested but all timestamps are invalid/missing.")
    ts_ns = ts.fillna(ts.min()).to_numpy().astype("datetime64[ns]").astype(np.int64)
    key = pd.Series(np.asarray(y).astype(str))
    if groups is not None:
        key = pd.Series(np.asarray(groups).astype(str)) + "|" + key
    tr, va, te = [], [], []
    for _, idx in sorted(key.groupby(key).indices.items()):
        idx = idx[np.argsort(ts_ns[idx], kind="stable")]
        n = len(idx)
        if n < 3:
            tr.append(idx)
            continue
        n_test = max(1, int(round(n * test_size)))
        n_val = max(1, int(round((n - n_test) * val_size)))
        tr.append(idx[: n - n_test - n_val])
        va.append(idx[n - n_test - n_val : n - n_test])
        te.append(idx[n - n_test :])
    cat = lambda parts: np.sort(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)  # noqa: E731
    return cat(tr), cat(va), cat(te)


def _subsample_train_indices(
    *,
    train_idx: np.ndarray,
    y_all: np.ndarray,
    train_fraction: float,
    seed: int,
    sample_mode: str,
    time_values: pd.Series | None,
) -> np.ndarray:
    if train_fraction >= 0.999:
        return train_idx
    keep = int(round(len(train_idx) * train_fraction))
    keep = max(2, min(len(train_idx), keep))
    if keep >= len(train_idx):
        return train_idx

    if sample_mode == "random":
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(train_idx, size=keep, replace=False))
        return chosen

    if sample_mode in {"temporal_head", "temporal_strided"}:
        if time_values is None:
            raise ValueError(f"{sample_mode} sampling requires Time column.")
        ts = pd.to_datetime(time_values.iloc[train_idx], errors="coerce")
        order = np.argsort(ts.fillna(ts.min()).to_numpy())
        ordered = train_idx[order]
        if sample_mode == "temporal_head":
            return ordered[:keep]
        step = max(1, int(np.floor(len(ordered) / keep)))
        chosen = ordered[::step][:keep]
        return np.sort(chosen)

    raise ValueError(f"Unsupported train sample mode: {sample_mode}")


def _cap_per_class(train_idx: np.ndarray, y_all: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Randomly keep at most `cap` training rows per class (rare classes are untouched)."""
    if not cap or cap <= 0:
        return train_idx
    rng = np.random.default_rng(seed + 101)
    y_tr = y_all[train_idx]
    kept: list[np.ndarray] = []
    for cls in np.unique(y_tr):
        cls_idx = train_idx[y_tr == cls]
        if len(cls_idx) > cap:
            cls_idx = rng.choice(cls_idx, size=cap, replace=False)
        kept.append(cls_idx)
    return np.sort(np.concatenate(kept))


def _session_groups(data: pd.DataFrame) -> pd.Series | None:
    """Group key of the time split: capture day and sub-label (one attack session / benign day per group)."""
    cols = [c for c in ["__day", "Sublabel"] if c in data.columns]
    if not cols:
        return None
    key = data[cols[0]].astype(str)
    for c in cols[1:]:
        key = key + "|" + data[c].astype(str)
    return key.reset_index(drop=True)


def split_indices(
    y: np.ndarray, time_values: pd.Series | None, args: argparse.Namespace, groups: pd.Series | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared protocol for every model family: test split, validation split from the training part, then the
    per-class training cap and the optional training fraction (validation and test are never capped).
    split_method "time": chronological split within each (day, sub-label, class) group (`groups` = day|sub-label)."""
    idx = np.arange(len(y))
    if args.split_method == "time":
        if time_values is None:
            raise ValueError("Time split requested but the Time column is unavailable.")
        train_idx, val_idx, test_idx = _chronological_group_split(
            y=y, time_values=time_values, groups=groups, test_size=args.test_size, val_size=args.val_size
        )
    else:
        train_idx, test_idx, _, _ = robust_split(idx, y, test_size=args.test_size, random_state=args.seed, stratify=y)
        train_idx, val_idx, _, _ = robust_split(train_idx, y[train_idx], test_size=args.val_size, random_state=args.seed, stratify=y[train_idx])
    train_idx = _cap_per_class(np.asarray(train_idx), y, int(getattr(args, "train_cap_per_class", 0) or 0), int(args.seed))
    train_idx = _subsample_train_indices(
        train_idx=train_idx,
        y_all=y,
        train_fraction=args.train_fraction,
        seed=args.seed,
        sample_mode=args.train_sample_mode,
        time_values=time_values,
    )
    return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)


def _n_jobs() -> int:
    """CPU workers for featurisation/LightGBM; IDS_N_JOBS lets the launcher split cores between concurrent lanes."""
    env = os.environ.get("IDS_N_JOBS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, (os.cpu_count() or 2) - 1)


def parallel_rows(func: Any, obj: pd.Series | pd.DataFrame, *extra: Any, min_rows: int = 20000) -> Any:
    """Apply a per-row featurizer to row chunks on all cores; results are concatenated in input order."""
    n = len(obj)
    if n < min_rows:
        return func(*extra, obj) if extra else func(obj)
    chunks = [c for c in np.array_split(np.arange(n), _n_jobs() * 4) if len(c)]
    parts = joblib.Parallel(n_jobs=_n_jobs(), backend="loky")(
        joblib.delayed(func)(*extra, obj.iloc[c]) if extra else joblib.delayed(func)(obj.iloc[c]) for c in chunks
    )
    if isinstance(parts[0], pd.DataFrame):
        return pd.concat(parts, ignore_index=True)
    out: list[Any] = []
    for part in parts:
        out.extend(part)
    return out


def _vectorize_chunk(vectorizer: Any, texts: pd.Series) -> pd.DataFrame:
    return vectorizer.transform(texts)


def _tokens_chunk(encoder: Any, frame: pd.DataFrame) -> list[list[str]]:
    return encoder.transform_to_tokens(frame)


def parse_list_like(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(np.float32)
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float32)
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
        return np.asarray(parsed, dtype=np.float32)
    raise TypeError(f"Unsupported sequence cell type: {type(value)}")


def load_sentence_data() -> tuple[pd.DataFrame, list[str]]:
    frames: list[pd.DataFrame] = []
    for day in CIC_DAYS:
        frame = pd.read_parquet(PREPROCESSED_DIR / "sentences" / Path(day).with_suffix(".parquet"))
        frame = frame.copy()
        frame["__day"] = day
        frames.append(frame)
    sentence_cols = sorted(set.intersection(*[set([c for c in x.columns if c.startswith("Sent [")]) for x in frames]))
    structural_cols = [c for c in ["Size", "Gap [ms]", "Directions"] if c in frames[0].columns]
    keep_cols = sentence_cols + structural_cols + ["Label", "Sublabel", "Time", "__day"]
    merged = pd.concat([x[[c for c in keep_cols if c in x.columns]].copy() for x in frames], ignore_index=True)
    merged = merged.dropna(subset=["Label"])
    return merged, sentence_cols


def load_timeseries_data() -> pd.DataFrame:
    paths = [PREPROCESSED_DIR / "timeseries" / Path(day).with_suffix(".parquet") for day in CIC_DAYS]
    missing = [str(p.name) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing timeseries files: {missing}. Run preprocess first.")
    frames: list[pd.DataFrame] = []
    for day, p in zip(CIC_DAYS, paths):
        frame = pd.read_parquet(p).copy()
        frame["__day"] = day
        frames.append(frame)
    merged = pd.concat(frames, ignore_index=True).dropna(subset=["Label"]).copy()
    return merged


def _safe_mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if len(x) else 0.0


def _safe_std(x: np.ndarray) -> float:
    return float(np.std(x)) if len(x) else 0.0


def _safe_min(x: np.ndarray) -> float:
    return float(np.min(x)) if len(x) else 0.0


def _safe_max(x: np.ndarray) -> float:
    return float(np.max(x)) if len(x) else 0.0


def _safe_percentile(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else 0.0


def _safe_median(x: np.ndarray) -> float:
    return float(np.median(x)) if len(x) else 0.0


def _safe_mad(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    med = np.median(x)
    return float(np.median(np.abs(x - med)))


def _safe_mode(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    values, counts = np.unique(x, return_counts=True)
    return float(values[np.argmax(counts)])


def _safe_skew(x: np.ndarray) -> float:
    if len(x) <= 2:
        return 0.0
    mu = np.mean(x)
    sigma = np.std(x)
    if sigma <= 1e-12:
        return 0.0
    return float(np.mean(((x - mu) / sigma) ** 3))


def _safe_cv(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    mu = np.mean(x)
    sigma = np.std(x)
    return float(sigma / (abs(mu) + 1e-12))


def _series_stats(prefix: str, values: np.ndarray) -> dict[str, float]:
    p25 = _safe_percentile(values, 25)
    p75 = _safe_percentile(values, 75)
    return {
        f"{prefix}_n": float(len(values)),
        f"{prefix}_mean": _safe_mean(values),
        f"{prefix}_std": _safe_std(values),
        f"{prefix}_min": _safe_min(values),
        f"{prefix}_max": _safe_max(values),
        f"{prefix}_median": _safe_median(values),
        f"{prefix}_mode": _safe_mode(values),
        f"{prefix}_p10": _safe_percentile(values, 10),
        f"{prefix}_p25": p25,
        f"{prefix}_p75": p75,
        f"{prefix}_p90": _safe_percentile(values, 90),
        f"{prefix}_p95": _safe_percentile(values, 95),
        f"{prefix}_p99": _safe_percentile(values, 99),
        f"{prefix}_iqr": float(p75 - p25),
        f"{prefix}_mad": _safe_mad(values),
        f"{prefix}_cv": _safe_cv(values),
        f"{prefix}_skew": _safe_skew(values),
    }


class SentenceStatsVectorizer:
    def __init__(self, top_k_symbols: int = 32, top_k_bigrams: int = 32) -> None:
        self.top_k_symbols = top_k_symbols
        self.top_k_bigrams = top_k_bigrams
        self.symbol_vocab_: list[str] = []
        self.bigram_vocab_: list[str] = []

    def fit(self, X: pd.Series) -> "SentenceStatsVectorizer":
        symbol_counter: Counter[str] = Counter()
        bigram_counter: Counter[str] = Counter()
        for sent in X:
            text = str(sent)
            symbol_counter.update(text)
            if len(text) > 1:
                bigram_counter.update(text[i : i + 2] for i in range(len(text) - 1))
        self.symbol_vocab_ = [s for s, _ in symbol_counter.most_common(self.top_k_symbols)]
        self.bigram_vocab_ = [b for b, _ in bigram_counter.most_common(self.top_k_bigrams)]
        return self

    def transform(self, X: pd.Series) -> pd.DataFrame:
        rows: list[dict[str, float]] = []
        for sent in X:
            text = str(sent)
            chars = list(text)
            n = len(chars)
            counts = Counter(chars)
            bigrams = [text[i : i + 2] for i in range(max(0, n - 1))]
            bigram_counts = Counter(bigrams)

            probs = np.asarray([c / n for c in counts.values()], dtype=np.float64) if n > 0 else np.asarray([], dtype=np.float64)
            entropy = float(-(probs * np.log2(probs + 1e-12)).sum()) if len(probs) else 0.0
            upper = sum(ch.isupper() for ch in chars)
            lower = sum(ch.islower() for ch in chars)
            digit = sum(ch.isdigit() for ch in chars)
            other = max(0, n - upper - lower - digit)

            transitions = max(0, n - 1)
            change_rate = (
                float(sum(chars[i] != chars[i - 1] for i in range(1, n)) / transitions) if transitions > 0 else 0.0
            )
            runs: list[int] = []
            if n > 0:
                run_len = 1
                for i in range(1, n):
                    if chars[i] == chars[i - 1]:
                        run_len += 1
                    else:
                        runs.append(run_len)
                        run_len = 1
                runs.append(run_len)
            run_arr = np.asarray(runs, dtype=np.float32) if runs else np.asarray([], dtype=np.float32)

            row: dict[str, float] = {
                "sent_len_chars": float(n),
                "sent_unique_symbols": float(len(counts)),
                "sent_unique_ratio": float(len(counts) / n) if n > 0 else 0.0,
                "sent_entropy": entropy,
                "sent_upper_ratio": float(upper / n) if n > 0 else 0.0,
                "sent_lower_ratio": float(lower / n) if n > 0 else 0.0,
                "sent_digit_ratio": float(digit / n) if n > 0 else 0.0,
                "sent_other_ratio": float(other / n) if n > 0 else 0.0,
                "sent_symbol_change_rate": change_rate,
                "sent_transition_count": float(transitions),
                "sent_run_count": float(len(runs)),
                "sent_run_mean": _safe_mean(run_arr),
                "sent_run_std": _safe_std(run_arr),
                "sent_run_max": _safe_max(run_arr),
            }

            for i, sym in enumerate(self.symbol_vocab_):
                key = f"sym_freq_{i:02d}_{slugify(sym) or 'sym'}"
                row[key] = float(counts.get(sym, 0) / n) if n > 0 else 0.0
            denom_bigram = max(1, transitions)
            for i, bg in enumerate(self.bigram_vocab_):
                key = f"bigram_freq_{i:02d}_{slugify(bg) or 'bg'}"
                row[key] = float(bigram_counts.get(bg, 0) / denom_bigram)

            rows.append(row)
        return pd.DataFrame(rows).fillna(0.0)

    def fit_transform(self, X: pd.Series) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def metadata(self) -> dict[str, Any]:
        return {
            "vectorizer": "sentence_stats",
            "top_k_symbols": self.top_k_symbols,
            "top_k_bigrams": self.top_k_bigrams,
            "symbol_vocab": self.symbol_vocab_,
            "bigram_vocab": self.bigram_vocab_,
        }


def _direction_run_stats(direc: np.ndarray) -> dict[str, float]:
    if len(direc) == 0:
        return {"dir_run_count": 0.0, "dir_run_mean": 0.0, "dir_run_max": 0.0}
    run_lengths: list[int] = []
    run_len = 1
    for i in range(1, len(direc)):
        if direc[i] == direc[i - 1]:
            run_len += 1
        else:
            run_lengths.append(run_len)
            run_len = 1
    run_lengths.append(run_len)
    run_arr = np.asarray(run_lengths, dtype=np.float32)
    return {
        "dir_run_count": float(len(run_lengths)),
        "dir_run_mean": _safe_mean(run_arr),
        "dir_run_max": _safe_max(run_arr),
    }


def timeseries_summary_features(df: pd.DataFrame, use_dir: bool = True) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for _, r in df.iterrows():
        gap = parse_list_like(r["ts_gap_ms"])
        size = parse_list_like(r["ts_size"])
        direc = parse_list_like(r["ts_dir"])
        if not (len(gap) == len(size) == len(direc)):
            m = min(len(gap), len(size), len(direc))
            gap, size, direc = gap[:m], size[:m], direc[:m]

        gap = np.clip(gap, 0.0, None)
        size = np.clip(size, 0.0, None)
        pos_mask = direc > 0
        neg_mask = direc < 0

        row: dict[str, float] = {"seq_len": float(len(gap))}
        row.update(_series_stats("gap", gap))
        row.update(_series_stats("size", size))

        if len(gap) > 1:
            row.update(_series_stats("gap_delta", np.diff(gap)))
            row.update(_series_stats("size_delta", np.diff(size)))
            row["gap_size_corr"] = float(np.corrcoef(gap, size)[0, 1]) if _safe_std(gap) > 1e-12 and _safe_std(size) > 1e-12 else 0.0
        else:
            row.update(_series_stats("gap_delta", np.asarray([], dtype=np.float32)))
            row.update(_series_stats("size_delta", np.asarray([], dtype=np.float32)))
            row["gap_size_corr"] = 0.0

        if use_dir:
            row["dir_mean"] = _safe_mean(direc)
            row["dir_abs_mean"] = _safe_mean(np.abs(direc))
            row["dir_flip_rate"] = float(np.mean(np.abs(np.diff(direc)) > 0)) if len(direc) > 1 else 0.0
            row["dir_pos_ratio"] = float(np.mean(pos_mask)) if len(direc) else 0.0
            row["dir_neg_ratio"] = float(np.mean(neg_mask)) if len(direc) else 0.0
            row.update(_direction_run_stats(direc))

            row.update(_series_stats("gap_dir_pos", gap[pos_mask]))
            row.update(_series_stats("gap_dir_neg", gap[neg_mask]))
            row.update(_series_stats("size_dir_pos", size[pos_mask]))
            row.update(_series_stats("size_dir_neg", size[neg_mask]))
            row["gap_dir_mean_ratio_pos_neg"] = _safe_mean(gap[pos_mask]) / (_safe_mean(gap[neg_mask]) + 1e-12)
            row["size_dir_mean_ratio_pos_neg"] = _safe_mean(size[pos_mask]) / (_safe_mean(size[neg_mask]) + 1e-12)

        rows.append(row)

    feat = pd.DataFrame(rows).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return feat


FEATURE_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "models" / "cache"


def _source_fingerprint(kind: str = "timeseries") -> str:
    h = hashlib.sha1()
    for day in CIC_DAYS:
        p = PREPROCESSED_DIR / kind / Path(day).with_suffix(".parquet")
        if p.exists():
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    return h.hexdigest()[:12]


def cached_timeseries_summary_features(data: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Per-flow summary features are label-free and identical across runs of a scope; cache them on disk."""
    if args.max_samples is not None:
        return timeseries_summary_features(data)
    key = f"{slugify(str(getattr(args, 'scope_name', 'union')))}-{slugify(str(getattr(args, 'scope_day', 'all')))}-n{len(data)}-{_source_fingerprint('timeseries')}"
    path = FEATURE_CACHE_DIR / f"timeseries_summary_{key}.parquet"
    if path.exists():
        try:
            feat = pd.read_parquet(path)
            if len(feat) == len(data):
                print(f"[CACHE] timeseries summary features loaded: {path.name}", flush=True)
                return feat
        except Exception as exc:
            print(f"[WARN] Ignoring unreadable feature cache {path} ({type(exc).__name__}: {exc})")
    t0 = time.perf_counter()
    feat = parallel_rows(timeseries_summary_features, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    feat.to_parquet(tmp, index=False)
    tmp.replace(path)
    print(f"[CACHE] timeseries summary features computed in {time.perf_counter() - t0:.0f}s -> {path.name}", flush=True)
    return feat


def _quantile_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    if len(values) == 0:
        return np.array([-np.inf, np.inf], dtype=np.float32)
    q = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(values, q)
    edges = np.unique(edges)
    if len(edges) < 2:
        edges = np.array([np.min(values), np.max(values)], dtype=np.float32)
    if len(edges) < 2 or edges[0] == edges[-1]:
        edges = np.array([float(values[0]) - 1e-6, float(values[0]) + 1e-6], dtype=np.float32)
    edges = edges.astype(np.float32)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _kmeans_edges(values: np.ndarray, n_bins: int, seed: int) -> np.ndarray:
    if len(values) == 0:
        return np.array([-np.inf, np.inf], dtype=np.float32)
    v = values.reshape(-1, 1).astype(np.float32)
    n_clusters = int(max(1, min(n_bins, len(v))))
    if n_clusters == 1:
        center = float(np.mean(values))
        return np.array([-np.inf, np.inf], dtype=np.float32) if np.isfinite(center) else np.array([-np.inf, np.inf], dtype=np.float32)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    km.fit(v)
    centers = np.sort(km.cluster_centers_.reshape(-1))
    mids = (centers[:-1] + centers[1:]) / 2.0
    edges = np.concatenate([[-np.inf], mids, [np.inf]]).astype(np.float32)
    return edges


def _digitize(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    bins = np.searchsorted(edges, values, side="right") - 1
    return np.clip(bins, 0, max(0, len(edges) - 2)).astype(np.int64)


def _normalize_flow_triplet(size_raw: Any, gap_raw: Any, dir_raw: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        size = parse_list_like(size_raw)
        gap = parse_list_like(gap_raw)
        direc = parse_list_like(dir_raw)
    except TypeError:
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32), np.asarray([], dtype=np.int64)
    m = min(len(size), len(gap), len(direc))
    if m <= 0:
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32), np.asarray([], dtype=np.int64)
    size = np.clip(size[:m].astype(np.float32), 0.0, None)
    gap = np.clip(gap[:m].astype(np.float32), 0.0, None)
    direc = np.where(direc[:m] >= 0, 1, -1).astype(np.int64)
    return size, gap, direc


class StructuredSentenceEncoder:
    def __init__(
        self,
        size_bins: int,
        gap_bins: int,
        delta_bins: int,
        per_dir_gap_bins: int,
        vocab_size: int,
        *,
        binning_mode: str = "quantile",
        use_relative_grammar: bool = False,
        use_dual_stream_tokens: bool = False,
        burst_len_bins: int = 8,
        seed: int = 9,
    ) -> None:
        self.size_bins = size_bins
        self.gap_bins = gap_bins
        self.delta_bins = delta_bins
        self.per_dir_gap_bins = per_dir_gap_bins
        self.vocab_size = vocab_size
        self.binning_mode = binning_mode
        self.use_relative_grammar = use_relative_grammar
        self.use_dual_stream_tokens = use_dual_stream_tokens
        self.burst_len_bins = burst_len_bins
        self.seed = seed
        self.size_edges_: np.ndarray | None = None
        self.gap_edges_: np.ndarray | None = None
        self.delta_edges_: np.ndarray | None = None
        self.gap_edges_pos_: np.ndarray | None = None
        self.gap_edges_neg_: np.ndarray | None = None
        self.burst_len_edges_: np.ndarray | None = None
        self.flip_edges_: np.ndarray | None = None
        self.burst_threshold_: float = 0.0
        self.token_to_id_: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self.id_to_token_: dict[int, str] = {0: "<PAD>", 1: "<UNK>"}

    def fit(self, df: pd.DataFrame) -> "StructuredSentenceEncoder":
        all_size_log: list[np.ndarray] = []
        all_gap_log: list[np.ndarray] = []
        all_delta: list[np.ndarray] = []
        all_gap_pos: list[np.ndarray] = []
        all_gap_neg: list[np.ndarray] = []
        all_burst_len: list[np.ndarray] = []
        all_flip_density: list[np.ndarray] = []
        for _, r in df.iterrows():
            size, gap, direc = _normalize_flow_triplet(r["Size"], r["Gap [ms]"], r["Directions"])
            if len(size) == 0:
                continue
            size_log = np.log2(size + 1.0)
            gap_log = np.log1p(gap)
            all_size_log.append(size_log)
            all_gap_log.append(gap_log)
            if len(gap_log) > 1:
                all_delta.append(np.diff(gap_log))
            pos = gap_log[direc > 0]
            neg = gap_log[direc < 0]
            if len(pos):
                all_gap_pos.append(pos)
            if len(neg):
                all_gap_neg.append(neg)
            burst_local = (gap_log <= np.quantile(gap_log, 0.25)).astype(np.int64)
            seg_lengths, seg_flips = self._segment_features(direc, burst_local)
            if len(seg_lengths):
                all_burst_len.append(np.asarray(seg_lengths, dtype=np.float32))
                all_flip_density.append(np.asarray(seg_flips, dtype=np.float32))

        size_vals = np.concatenate(all_size_log) if all_size_log else np.array([0.0], dtype=np.float32)
        gap_vals = np.concatenate(all_gap_log) if all_gap_log else np.array([0.0], dtype=np.float32)
        delta_vals = np.concatenate(all_delta) if all_delta else np.array([0.0], dtype=np.float32)
        pos_vals = np.concatenate(all_gap_pos) if all_gap_pos else gap_vals
        neg_vals = np.concatenate(all_gap_neg) if all_gap_neg else gap_vals
        burst_len_vals = np.concatenate(all_burst_len) if all_burst_len else np.array([1.0], dtype=np.float32)
        flip_vals = np.concatenate(all_flip_density) if all_flip_density else np.array([0.0], dtype=np.float32)

        edge_fn = _quantile_edges if self.binning_mode == "quantile" else lambda v, n: _kmeans_edges(v, n, self.seed)
        self.size_edges_ = edge_fn(size_vals, self.size_bins)
        self.gap_edges_ = edge_fn(gap_vals, self.gap_bins)
        self.delta_edges_ = edge_fn(delta_vals, self.delta_bins)
        self.gap_edges_pos_ = edge_fn(pos_vals, self.per_dir_gap_bins)
        self.gap_edges_neg_ = edge_fn(neg_vals, self.per_dir_gap_bins)
        self.burst_len_edges_ = edge_fn(burst_len_vals, self.burst_len_bins)
        self.flip_edges_ = edge_fn(flip_vals, self.burst_len_bins)
        self.burst_threshold_ = float(np.quantile(gap_vals, 0.25))
        return self

    def _segment_features(self, direc: np.ndarray, burst: np.ndarray) -> tuple[list[int], list[float]]:
        seg_lengths: list[int] = []
        seg_flip_density: list[float] = []
        if len(direc) == 0:
            return seg_lengths, seg_flip_density
        start = 0
        while start < len(direc):
            flag = int(burst[start])
            end = start + 1
            while end < len(direc) and int(burst[end]) == flag:
                end += 1
            seg_dir = direc[start:end]
            seg_len = int(end - start)
            flips = int(np.sum(np.abs(np.diff(seg_dir)) > 0)) if seg_len > 1 else 0
            seg_lengths.append(seg_len)
            seg_flip_density.append(float(flips / max(1, seg_len - 1)))
            start = end
        return seg_lengths, seg_flip_density

    def _relative_grammar(self, gap_log: np.ndarray, direc: np.ndarray, i: int) -> tuple[str, str]:
        if i == 0:
            return "R0", "TR0"
        dg = float(gap_log[i] - gap_log[i - 1])
        abs_dg = abs(dg)
        if abs_dg < 0.15:
            mag = "S"
        elif abs_dg < 0.6:
            mag = "M"
        else:
            mag = "L"
        sign = "U" if dg > 0 else ("D" if dg < 0 else "Z")
        trans = "PP" if direc[i - 1] > 0 and direc[i] > 0 else ("NN" if direc[i - 1] < 0 and direc[i] < 0 else "PN")
        return f"R{sign}{mag}", f"TR{trans}"

    def _encode_tokens(self, size: np.ndarray, gap: np.ndarray, direc: np.ndarray) -> list[str]:
        assert self.size_edges_ is not None
        assert self.gap_edges_ is not None
        assert self.delta_edges_ is not None
        assert self.gap_edges_pos_ is not None
        assert self.gap_edges_neg_ is not None
        assert self.burst_len_edges_ is not None
        assert self.flip_edges_ is not None

        if len(size) == 0:
            return []
        size_log = np.log2(size + 1.0)
        gap_log = np.log1p(gap)
        size_bin = _digitize(size_log, self.size_edges_)
        gap_bin = _digitize(gap_log, self.gap_edges_)
        delta = np.concatenate([[0.0], np.diff(gap_log)])
        delta_bin = _digitize(delta, self.delta_edges_)
        gap_dir_bin = np.empty(len(gap_bin), dtype=np.int64)
        pos_mask = direc > 0
        neg_mask = ~pos_mask
        if np.any(pos_mask):
            gap_dir_bin[pos_mask] = _digitize(gap_log[pos_mask], self.gap_edges_pos_)
        if np.any(neg_mask):
            gap_dir_bin[neg_mask] = _digitize(gap_log[neg_mask], self.gap_edges_neg_)
        burst = (gap_log <= self.burst_threshold_).astype(np.int64)
        tokens: list[str] = []
        for i in range(len(size)):
            d_tag = "P" if direc[i] > 0 else "N"
            tok = f"D{d_tag}|S{size_bin[i]}|G{gap_bin[i]}|GD{gap_dir_bin[i]}|DG{delta_bin[i]}|B{burst[i]}"
            if self.use_relative_grammar:
                rt, tr = self._relative_grammar(gap_log, direc, i)
                tok = f"{tok}|{rt}|{tr}"
            tokens.append(tok)

        if self.use_dual_stream_tokens:
            seg_lengths, seg_flips = self._segment_features(direc, burst)
            seg_tokens: list[str] = []
            for seg_idx, (seg_len, seg_flip) in enumerate(zip(seg_lengths, seg_flips)):
                len_bin = int(_digitize(np.asarray([float(seg_len)], dtype=np.float32), self.burst_len_edges_)[0])
                flip_bin = int(_digitize(np.asarray([float(seg_flip)], dtype=np.float32), self.flip_edges_)[0])
                seg_tokens.append(f"SEG|I{seg_idx}|L{len_bin}|F{flip_bin}")
            if seg_tokens:
                tokens.append("<STREAM_SEP>")
                tokens.extend(seg_tokens)
        return tokens

    def transform_to_tokens(self, df: pd.DataFrame) -> list[list[str]]:
        rows: list[list[str]] = []
        for _, r in df.iterrows():
            size, gap, direc = _normalize_flow_triplet(r["Size"], r["Gap [ms]"], r["Directions"])
            rows.append(self._encode_tokens(size, gap, direc))
        return rows

    def fit_vocab(self, token_sequences: list[list[str]]) -> None:
        counter: Counter[str] = Counter()
        for seq in token_sequences:
            counter.update(seq)
        for tok, _ in counter.most_common(max(0, self.vocab_size - 2)):
            idx = len(self.token_to_id_)
            self.token_to_id_[tok] = idx
            self.id_to_token_[idx] = tok

    def transform_to_ids(self, token_sequences: list[list[str]]) -> list[np.ndarray]:
        unk = self.token_to_id_["<UNK>"]
        out: list[np.ndarray] = []
        for seq in token_sequences:
            out.append(np.asarray([self.token_to_id_.get(tok, unk) for tok in seq], dtype=np.int64))
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "encoding": "structured_sentence_tokens",
            "binning_mode": self.binning_mode,
            "use_relative_grammar": self.use_relative_grammar,
            "use_dual_stream_tokens": self.use_dual_stream_tokens,
            "size_bins": self.size_bins,
            "gap_bins": self.gap_bins,
            "delta_bins": self.delta_bins,
            "per_dir_gap_bins": self.per_dir_gap_bins,
            "burst_len_bins": self.burst_len_bins,
            "vocab_size": len(self.token_to_id_),
            "burst_threshold_log1p_gap": self.burst_threshold_,
            "size_edges": self.size_edges_.tolist() if self.size_edges_ is not None else [],
            "gap_edges": self.gap_edges_.tolist() if self.gap_edges_ is not None else [],
            "delta_edges": self.delta_edges_.tolist() if self.delta_edges_ is not None else [],
            "gap_edges_pos": self.gap_edges_pos_.tolist() if self.gap_edges_pos_ is not None else [],
            "gap_edges_neg": self.gap_edges_neg_.tolist() if self.gap_edges_neg_ is not None else [],
            "burst_len_edges": self.burst_len_edges_.tolist() if self.burst_len_edges_ is not None else [],
            "flip_edges": self.flip_edges_.tolist() if self.flip_edges_ is not None else [],
        }


class StructuredTokenStatsVectorizer:
    """Fixed-length features of structured packet tokens for the tabular baselines (counterpart of
    SentenceStatsVectorizer): token-sequence statistics, the share of packets per value of every token field
    (direction, size/gap/delta bins, burst flag, relative-time grammar) and of segments per burst-length/flip bin, and
    the frequencies of the most common tokens and token bigrams. Bin edges and vocabularies are fitted on training
    rows only (same encoder and scheme as the deep models)."""

    def __init__(self, encoder_params: dict[str, Any], top_k_tokens: int = 32, top_k_bigrams: int = 32, fit_sample: int = 200000, seed: int = 9) -> None:
        self.encoder_params = dict(encoder_params)
        self.top_k_tokens = top_k_tokens
        self.top_k_bigrams = top_k_bigrams
        self.fit_sample = fit_sample
        self.seed = seed
        self.encoder_: StructuredSentenceEncoder | None = None
        self.field_vocab_: list[str] = []
        self.segment_vocab_: list[str] = []
        self.token_vocab_: list[str] = []
        self.bigram_vocab_: list[tuple[str, str]] = []

    @staticmethod
    def _split(tokens: list[str]) -> tuple[list[str], list[str]]:
        if "<STREAM_SEP>" in tokens:
            i = tokens.index("<STREAM_SEP>")
            return tokens[:i], tokens[i + 1 :]
        return tokens, []

    def fit(self, frame: pd.DataFrame) -> "StructuredTokenStatsVectorizer":
        self.encoder_ = StructuredSentenceEncoder(**self.encoder_params).fit(frame)
        sample = frame
        if len(frame) > self.fit_sample:
            pos = np.sort(np.random.default_rng(self.seed).choice(len(frame), self.fit_sample, replace=False))
            sample = frame.iloc[pos]
        token_rows = parallel_rows(_tokens_chunk, sample[TRIPLET_COLUMNS], self.encoder_)
        fields: Counter[str] = Counter()
        segs: Counter[str] = Counter()
        toks: Counter[str] = Counter()
        bigrams: Counter[tuple[str, str]] = Counter()
        for row in token_rows:
            pkts, seg = self._split(row)
            toks.update(pkts)
            bigrams.update(zip(pkts[:-1], pkts[1:]))
            for t in pkts:
                fields.update(t.split("|"))
            for t in seg:
                segs.update(t.split("|")[2:])  # L<bin>, F<bin> (the segment index I<k> is positional)
        self.field_vocab_ = sorted(fields)
        self.segment_vocab_ = sorted(segs)
        self.token_vocab_ = [t for t, _ in toks.most_common(self.top_k_tokens)]
        self.bigram_vocab_ = [b for b, _ in bigrams.most_common(self.top_k_bigrams)]
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        assert self.encoder_ is not None
        token_rows = self.encoder_.transform_to_tokens(frame)
        cols = (
            ["tok_n_packets", "tok_n_segments", "tok_unique_ratio", "tok_entropy", "tok_change_rate"]
            + [f"field_{slugify(v) or 'v'}" for v in self.field_vocab_]
            + [f"seg_{slugify(v) or 'v'}" for v in self.segment_vocab_]
            + [f"tok_{slugify(t.replace('|', '.'))}" for t in self.token_vocab_]
            + [f"tokbg{i:02d}_{slugify(a.replace('|', '.'))}_{slugify(b.replace('|', '.'))}" for i, (a, b) in enumerate(self.bigram_vocab_)]
        )
        field_idx = {v: i for i, v in enumerate(self.field_vocab_)}
        seg_idx = {v: i for i, v in enumerate(self.segment_vocab_)}
        tok_idx = {v: i for i, v in enumerate(self.token_vocab_)}
        bg_idx = {v: i for i, v in enumerate(self.bigram_vocab_)}
        nf, ns, nt = len(field_idx), len(seg_idx), len(tok_idx)
        out = np.zeros((len(token_rows), len(cols)), dtype=np.float32)
        for r, row in enumerate(token_rows):
            pkts, seg = self._split(row)
            n = len(pkts)
            out[r, 0] = n
            out[r, 1] = len(seg)
            if n:
                counts = Counter(pkts)
                p = np.fromiter(counts.values(), dtype=np.float64) / n
                out[r, 2] = len(counts) / n
                out[r, 3] = float(-(p * np.log2(p)).sum())
                out[r, 4] = sum(a != b for a, b in zip(pkts[:-1], pkts[1:])) / max(1, n - 1)
                for t in pkts:
                    for f in t.split("|"):
                        j = field_idx.get(f)
                        if j is not None:
                            out[r, 5 + j] += 1.0 / n
                for t, c in counts.items():
                    j = tok_idx.get(t)
                    if j is not None:
                        out[r, 5 + nf + ns + j] = c / n
                if n > 1:
                    for b in zip(pkts[:-1], pkts[1:]):
                        j = bg_idx.get(b)
                        if j is not None:
                            out[r, 5 + nf + ns + nt + j] += 1.0 / (n - 1)
            if seg:
                for t in seg:
                    for f in t.split("|")[2:]:
                        j = seg_idx.get(f)
                        if j is not None:
                            out[r, 5 + nf + j] += 1.0 / len(seg)
        return pd.DataFrame(out, columns=cols)

    def metadata(self) -> dict[str, Any]:
        return {
            "vectorizer": "structured_token_stats",
            "encoder": self.encoder_.metadata() if self.encoder_ is not None else {},
            "top_k_tokens": self.top_k_tokens,
            "top_k_bigrams": self.top_k_bigrams,
            "field_vocab": self.field_vocab_,
            "segment_vocab": self.segment_vocab_,
            "token_vocab": self.token_vocab_,
            "bigram_vocab": [" ".join(b) for b in self.bigram_vocab_],
        }


class SentenceByteSequenceDataset(Dataset):
    def __init__(self, features: pd.Series, labels: np.ndarray, input_len: int, truncation_strategy: str) -> None:
        self.features = features.reset_index(drop=True)
        self.labels = labels
        self.input_len = input_len
        self.truncation_strategy = truncation_strategy

    def __len__(self) -> int:
        return len(self.features)

    def _truncate(self, tokens: np.ndarray) -> np.ndarray:
        if len(tokens) <= self.input_len:
            return tokens
        if self.truncation_strategy == "head":
            return tokens[: self.input_len]
        if self.truncation_strategy == "middle":
            start = max(0, (len(tokens) - self.input_len) // 2)
            return tokens[start : start + self.input_len]
        return tokens[-self.input_len :]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        text = str(self.features.iloc[idx])
        tokens = np.frombuffer(text.encode("utf8"), dtype=np.uint8).astype(np.int64) + 1
        tokens = self._truncate(tokens)
        if len(tokens) < self.input_len:
            pad = np.zeros(self.input_len - len(tokens), dtype=np.int64)
            tokens = np.concatenate([pad, tokens], axis=0)
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class SentenceTokenSequenceDataset(Dataset):
    def __init__(self, sequences: list[np.ndarray], labels: np.ndarray, input_len: int, truncation_strategy: str, random_window: bool = False) -> None:
        self.sequences = sequences
        self.labels = labels
        self.input_len = input_len
        self.truncation_strategy = truncation_strategy
        self.random_window = random_window
        self.rng = np.random.default_rng(9)

    def __len__(self) -> int:
        return len(self.labels)

    def _truncate(self, seq: np.ndarray) -> np.ndarray:
        if len(seq) <= self.input_len:
            return seq
        if self.truncation_strategy == "head":
            return seq[: self.input_len]
        if self.truncation_strategy == "middle":
            start = max(0, (len(seq) - self.input_len) // 2)
            return seq[start : start + self.input_len]
        if self.truncation_strategy == "random_window":
            if self.random_window:
                start = int(self.rng.integers(0, len(seq) - self.input_len + 1))
            else:
                start = max(0, (len(seq) - self.input_len) // 2)
            return seq[start : start + self.input_len]
        return seq[-self.input_len :]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self._truncate(self.sequences[idx])
        if len(seq) < self.input_len:
            pad = np.zeros(self.input_len - len(seq), dtype=np.int64)
            seq = np.concatenate([pad, seq], axis=0)
        return torch.tensor(seq, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class TimeSeriesSequenceDataset(Dataset):
    def __init__(
        self,
        gap_list: list[np.ndarray],
        size_list: list[np.ndarray],
        dir_list: list[np.ndarray],
        labels: np.ndarray,
        input_len: int,
        norm_stats: dict[str, float],
    ) -> None:
        self.gap_list = gap_list
        self.size_list = size_list
        self.dir_list = dir_list
        self.labels = labels
        self.input_len = input_len
        self.norm_stats = norm_stats

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        gap = self.gap_list[idx].astype(np.float32)
        size = self.size_list[idx].astype(np.float32)
        direc = self.dir_list[idx].astype(np.float32)
        m = min(len(gap), len(size), len(direc))
        gap, size, direc = gap[:m], size[:m], direc[:m]

        gap = (np.log1p(np.clip(gap, 0, None)) - self.norm_stats["gap_mu"]) / self.norm_stats["gap_sigma"]
        size = (np.log1p(np.clip(size, 0, None)) - self.norm_stats["size_mu"]) / self.norm_stats["size_sigma"]
        seq = np.stack([gap, size, direc], axis=1)

        if seq.shape[0] > self.input_len:
            seq = seq[-self.input_len :, :]
        if seq.shape[0] < self.input_len:
            pad = np.zeros((self.input_len - seq.shape[0], 3), dtype=np.float32)
            seq = np.concatenate([pad, seq], axis=0)

        return torch.tensor(seq, dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)


class SentenceLSTM(nn.Module):
    def __init__(self, hidden_size: int, n_classes: int, emb_dim: int = 32, vocab_size: int = 257) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(input_size=emb_dim, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        return self.forward_from_embeddings(emb)

    def forward_from_embeddings(self, emb: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(emb)
        return self.classifier(out[:, -1, :])


class TimeSeriesLSTM(nn.Module):
    def __init__(self, hidden_size: int, n_classes: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=3, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])


class SentenceTransformer(nn.Module):
    def __init__(self, n_classes: int, input_len: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, vocab_size: int = 257) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.positional = nn.Parameter(torch.randn(1, input_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dim_feedforward=d_model * 4, dropout=0.1)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        key_padding_mask = x.eq(0)
        emb = self.embedding(x)
        return self.forward_from_embeddings(emb, key_padding_mask)

    def forward_from_embeddings(self, emb: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        all_pad = key_padding_mask.all(dim=1)
        if bool(all_pad.any()):
            # A fully padded row (e.g. after occlusion) would make attention undefined; expose one position.
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_pad, -1] = False
        emb = emb + self.positional[:, : emb.shape[1], :]
        enc = self.encoder(emb, src_key_padding_mask=key_padding_mask)
        valid = (~key_padding_mask).unsqueeze(-1).float()
        pooled = (enc * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)


def _sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TimeSeriesTransformer(nn.Module):
    def __init__(self, n_classes: int, input_len: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        self.proj = nn.Linear(3, d_model)
        self.time_proj = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.register_buffer("positional", _sinusoidal_positional_encoding(input_len, d_model).unsqueeze(0), persistent=False)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dim_feedforward=d_model * 4, dropout=0.1)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        key_padding_mask = x.abs().sum(dim=2).eq(0)
        valid = (~key_padding_mask).float()

        # explicit temporal features derived from per-packet gaps
        gap_steps = F.softplus(x[:, :, 0]) * valid
        elapsed = torch.cumsum(gap_steps, dim=1)
        elapsed_norm = elapsed / elapsed[:, -1:].clamp_min(1e-6)
        elapsed_log = torch.log1p(elapsed)
        time_features = torch.stack([elapsed_norm, elapsed_log], dim=2)

        emb = self.proj(x) + self.time_proj(time_features) + self.positional[:, : x.shape[1], :]
        enc = self.encoder(emb, src_key_padding_mask=key_padding_mask)
        valid_3d = valid.unsqueeze(-1)
        pooled = (enc * valid_3d).sum(dim=1) / valid_3d.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)


def build_sampler(y: np.ndarray) -> WeightedRandomSampler:
    class_counts = np.bincount(y)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[y]
    return WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights), num_samples=len(sample_weights), replacement=True)


def compute_norm_stats(gap_train: list[np.ndarray], size_train: list[np.ndarray]) -> dict[str, float]:
    gap_vals = np.concatenate([np.log1p(np.clip(x.astype(np.float32), 0, None)) for x in gap_train if len(x) > 0])
    size_vals = np.concatenate([np.log1p(np.clip(x.astype(np.float32), 0, None)) for x in size_train if len(x) > 0])
    return {
        "gap_mu": float(np.mean(gap_vals)),
        "gap_sigma": float(np.std(gap_vals) + 1e-8),
        "size_mu": float(np.mean(size_vals)),
        "size_sigma": float(np.std(size_vals) + 1e-8),
    }


@dataclass
class RunResult:
    model: str
    input_type: str
    variant: str
    data_scope: str
    data_day: str
    imbalance_config: str
    weighted_sampler: bool
    class_weighted_loss: bool
    split_method: str
    train_fraction: float
    train_sample_mode: str
    macro_f1: float
    accuracy: float
    output_dir: str
    shap_status: str = "not_run"
    explainability_status: str = "not_run"
    sentence_seq_encoding: str = ""
    truncation_strategy: str = ""
    structured_token_scheme: str = ""
    open_set_holdout_label: str = ""
    training_objective: str = "flat"
    val_macro_f1: float = float("nan")
    seed: int = DEFAULT_SEED
    train_cap_per_class: int = 0


def _write_skipped_run(out_dir: Path, reason: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"status": "skipped", "reason": reason}
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with (out_dir / "run_status.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _write_run_status(out_dir: Path, payload: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "run_status.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _write_preparing_status(out_dir: Path, args: argparse.Namespace, payload: dict[str, Any]) -> None:
    """Mark a run as in progress, except when only explanations are added to an already completed run."""
    if bool(getattr(args, "explain_only", False)):
        return
    _write_run_status(out_dir, payload)


def _run_meta(args: argparse.Namespace) -> dict[str, Any]:
    """Run configuration persisted with the completion status (source of truth for summary rebuilds)."""
    return {
        "data_scope": str(getattr(args, "scope_name", "union")),
        "data_day": str(getattr(args, "scope_day", "all_weekdays")),
        "imbalance_config": str(getattr(args, "imbalance_config", "default")),
        "weighted_sampler": bool(getattr(args, "weighted_sampler", False)),
        "class_weighted_loss": bool(getattr(args, "class_weighted_loss", False)),
        "split_method": str(getattr(args, "split_method", "random")),
        "train_fraction": float(getattr(args, "train_fraction", 1.0)),
        "train_sample_mode": str(getattr(args, "train_sample_mode", "random")),
        "sentence_seq_encoding": str(getattr(args, "sentence_seq_encoding", "")),
        "truncation_strategy": str(getattr(args, "truncation_strategy", "")),
        "structured_token_scheme": str(getattr(args, "structured_token_scheme", "")),
        "open_set_holdout_label": str(getattr(args, "open_set_holdout_label", "")),
        "seed": int(getattr(args, "seed", DEFAULT_SEED)),
        "train_cap_per_class": int(getattr(args, "train_cap_per_class", 0) or 0),
        "protocol_version": PROTOCOL_VERSION,
    }


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _manifest_status_ok(path: Path, allowed: set[str]) -> bool:
    payload = _load_json(path)
    return bool(payload and str(payload.get("status", "")).lower() in allowed)


def _run_dir_state(run_dir: Path, args: argparse.Namespace, model_name: str = "", input_type: str = "") -> str:
    """Return 'complete', 'needs_xai' (trained, only explanations missing) or 'incomplete'."""
    run_status = _load_json(run_dir / "run_status.json")
    if not run_status:
        return "incomplete"
    status = str(run_status.get("status", "")).lower()
    if status == "skipped":
        return "complete" if (run_dir / "metrics.json").exists() else "incomplete"
    if status != "completed":
        return "incomplete"
    for required in ("metrics.json", "predictions.csv", "score_metrics.json"):
        if not (run_dir / required).exists():
            return "incomplete"
    try:
        have = int(run_status.get("protocol_version", 1))
    except (TypeError, ValueError):
        have = 1
    if have < PROTOCOL_VERSION:
        return "incomplete"
    if int(run_status.get("train_cap_per_class", 0) or 0) != int(getattr(args, "train_cap_per_class", 0) or 0):
        return "incomplete"
    shap_missing = bool(getattr(args, "run_shap", False)) and not _manifest_status_ok(
        run_dir / "shap" / "manifest.json", {"success", "error", "not_applicable"}
    )
    xai_missing = bool(getattr(args, "run_explainability", False)) and not _manifest_status_ok(
        run_dir / "explainability" / "manifest.json", {"success", "partial", "error", "not_applicable"}
    )
    if shap_missing or xai_missing:
        has_model = (run_dir / "best.pt").exists() or (run_dir / "model.pkl").exists()
        return "needs_xai" if has_model else "incomplete"
    return "complete"


def _is_run_dir_complete(run_dir: Path, args: argparse.Namespace, model_name: str = "", input_type: str = "") -> bool:
    return _run_dir_state(run_dir, args, model_name, input_type) == "complete"


def _load_existing_run_result(
    *,
    run_dir: Path,
    model_name: str,
    input_type: str,
    variant: str,
    scope_name: str,
    scope_day: str,
    imbalance_config: str,
    weighted_sampler: bool,
    class_weighted_loss: bool,
    split_method: str,
    train_fraction: float,
    train_sample_mode: str,
    sentence_seq_encoding: str,
    truncation_strategy: str,
    structured_token_scheme: str,
    open_set_holdout_label: str,
    training_objective: str,
) -> RunResult | None:
    metrics = _load_json(run_dir / "metrics.json")
    if not metrics:
        return None
    report = metrics.get("report", {})
    macro_f1 = float(report.get("macro avg", {}).get("f1-score", float("nan"))) if isinstance(report, dict) else float("nan")
    accuracy = float(report.get("accuracy", float("nan"))) if isinstance(report, dict) else float("nan")
    status_payload = _load_json(run_dir / "run_status.json") or {}
    shap_status = str(status_payload.get("shap_status", "not_run"))
    xai_status = str(status_payload.get("explainability_status", "not_run"))
    val_f1 = status_payload.get("val_macro_f1", status_payload.get("best_val_macro_f1"))
    return RunResult(
        model=model_name,
        input_type=input_type,
        variant=variant,
        data_scope=scope_name,
        data_day=scope_day,
        imbalance_config=imbalance_config,
        weighted_sampler=weighted_sampler,
        class_weighted_loss=class_weighted_loss,
        split_method=split_method,
        train_fraction=float(train_fraction),
        train_sample_mode=train_sample_mode,
        macro_f1=macro_f1,
        accuracy=accuracy,
        output_dir=str(run_dir),
        shap_status=shap_status,
        explainability_status=xai_status,
        sentence_seq_encoding=sentence_seq_encoding,
        truncation_strategy=truncation_strategy,
        structured_token_scheme=structured_token_scheme,
        open_set_holdout_label=open_set_holdout_label,
        training_objective=training_objective,
        val_macro_f1=float(val_f1) if val_f1 is not None else float("nan"),
        seed=int(status_payload.get("seed", DEFAULT_SEED)),
        train_cap_per_class=int(status_payload.get("train_cap_per_class", 0) or 0),
    )


def _cuda_mem_snapshot_mb(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None
    alloc = float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)
    reserved = float(torch.cuda.memory_reserved(device)) / (1024.0 * 1024.0)
    return alloc, reserved


def _safe_multiclass_auc(y_true_idx: np.ndarray, probs: np.ndarray) -> tuple[float | None, float | None]:
    if probs.ndim != 2 or len(y_true_idx) == 0 or probs.shape[1] < 2:
        return None, None
    if len(np.unique(y_true_idx)) < 2:
        return None, None
    y_onehot = np.eye(probs.shape[1], dtype=np.float64)[y_true_idx]
    try:
        roc_macro = float(roc_auc_score(y_onehot, probs, average="macro", multi_class="ovr"))
    except ValueError:
        roc_macro = None
    try:
        pr_macro = float(average_precision_score(y_onehot, probs, average="macro"))
    except ValueError:
        pr_macro = None
    return roc_macro, pr_macro


def _multiclass_brier_score(y_true_idx: np.ndarray, probs: np.ndarray) -> float | None:
    if probs.ndim != 2 or len(y_true_idx) == 0:
        return None
    y_onehot = np.eye(probs.shape[1], dtype=np.float64)[y_true_idx]
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def _expected_calibration_error(y_true_idx: np.ndarray, probs: np.ndarray, bins: int = 10) -> float | None:
    if probs.ndim != 2 or len(y_true_idx) == 0:
        return None
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if i == bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        acc_bin = float(correct[mask].mean())
        conf_bin = float(conf[mask].mean())
        ece += (float(mask.mean()) * abs(acc_bin - conf_bin))
    return float(ece)


def _write_predictions_with_probabilities(
    *,
    out_dir: Path,
    truth_idx: np.ndarray,
    pred_idx: np.ndarray,
    truth_labels: np.ndarray,
    pred_labels: np.ndarray,
    class_labels: list[str],
    probs: np.ndarray,
    test_meta: pd.DataFrame | None = None,
) -> dict[str, float | None]:
    pred_df = pd.DataFrame(
        {
            "truth_idx": truth_idx.astype(int),
            "pred_idx": pred_idx.astype(int),
            "truth_label": truth_labels,
            "pred_label": pred_labels,
            "confidence": probs.max(axis=1).astype(np.float64),
        }
    )
    if test_meta is not None and len(test_meta) == len(pred_df):
        for c in ["__day", "Time"]:
            if c in test_meta.columns:
                mapped = "truth_day" if c == "__day" else "truth_time"
                pred_df[mapped] = test_meta[c].to_numpy()
        if "Sublabel" in test_meta.columns:
            pred_df["truth_sublabel"] = test_meta["Sublabel"].astype(str).to_numpy()
        if "__row" in test_meta.columns:
            # Positional row of the flow in the loaded dataset of this input (enables TP/FP/FN inspection).
            pred_df["row"] = test_meta["__row"].to_numpy().astype(np.int64)
    for idx, label in enumerate(class_labels):
        pred_df[f"proba::{label}"] = probs[:, idx].astype(np.float64)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    if "truth_sublabel" in pred_df.columns:
        sub = pred_df.dropna(subset=["truth_sublabel", "truth_label", "pred_label"]).copy()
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
        by_sub.to_csv(out_dir / "subclass_metrics.csv", index=False)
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
            out_dir / "subclass_metrics_report.csv",
            index=False,
        )
        report: dict[str, Any] = {}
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
        sub_summary = {
            "rows": int(len(sub)),
            "n_truth_sublabels": int(by_sub["truth_sublabel"].nunique()) if len(by_sub) else 0,
            "macro_subclass_accuracy": macro_acc,
            "weighted_subclass_accuracy": weighted_acc,
            "report": report,
            "note": "Subclass metrics evaluate coarse-label correctness conditioned on each true sublabel. True subclass precision/recall/F1 are undefined unless the model predicts sublabels directly.",
        }
        with (out_dir / "subclass_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(sub_summary, f, indent=2)

    valid_mask = (truth_idx >= 0) & (truth_idx < probs.shape[1])
    valid_truth = truth_idx[valid_mask]
    valid_probs = probs[valid_mask]
    roc_macro, pr_macro = _safe_multiclass_auc(valid_truth, valid_probs)
    brier = _multiclass_brier_score(valid_truth, valid_probs)
    ece = _expected_calibration_error(valid_truth, valid_probs)
    metrics = {
        "roc_auc_macro_ovr": roc_macro,
        "pr_auc_macro": pr_macro,
        "brier_multiclass": brier,
        "ece_10bin": ece,
        "mean_confidence": float(valid_probs.max(axis=1).mean()) if len(valid_probs) else None,
        "valid_probability_rows": int(valid_mask.sum()),
        "dropped_rows_unseen_truth_label": int((~valid_mask).sum()),
    }
    with (out_dir / "score_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def _run_tabular_robustness(
    *,
    clf: ClassifierMixin,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    out_dir: Path,
    seed: int,
) -> None:
    if len(X_test) == 0:
        return
    rng = np.random.default_rng(seed)
    X_np = X_test.to_numpy(dtype=np.float64)
    std = np.std(X_np, axis=0, keepdims=True) + 1e-8
    rows: list[dict[str, float | str]] = []
    scenarios = [
        ("gaussian_noise", [0.01, 0.03, 0.05]),
        ("feature_dropout", [0.05, 0.10, 0.20]),
    ]
    base_pred = clf.predict(X_test)
    base_rep = classification_report(y_test, base_pred, output_dict=True, zero_division=0)
    rows.append(
        {
            "scenario": "clean",
            "strength": 0.0,
            "macro_f1": float(base_rep["macro avg"]["f1-score"]),
            "accuracy": float(base_rep["accuracy"]),
        }
    )

    for scenario, strengths in scenarios:
        for strength in strengths:
            X_adv = X_np.copy()
            if scenario == "gaussian_noise":
                noise = rng.normal(0.0, strength, size=X_adv.shape) * std
                X_adv = X_adv + noise
            elif scenario == "feature_dropout":
                mask = rng.random(size=X_adv.shape) < strength
                X_adv[mask] = 0.0
            adv_pred = clf.predict(pd.DataFrame(X_adv, columns=X_test.columns, index=X_test.index))
            rep = classification_report(y_test, adv_pred, output_dict=True, zero_division=0)
            rows.append(
                {
                    "scenario": scenario,
                    "strength": float(strength),
                    "macro_f1": float(rep["macro avg"]["f1-score"]),
                    "accuracy": float(rep["accuracy"]),
                }
            )

    with (out_dir / "robustness.json").open("w", encoding="utf-8") as f:
        json.dump({"status": "success", "rows": rows}, f, indent=2)


def _write_open_set_metrics(
    *,
    out_dir: Path,
    y_test_labels: np.ndarray,
    pred_labels: np.ndarray,
    probs: np.ndarray,
    holdout_label: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    is_unknown = (y_test_labels.astype(str) == holdout_label).astype(int)
    unknown_score = 1.0 - probs.max(axis=1)
    auroc = None
    if np.unique(is_unknown).size > 1:
        try:
            auroc = float(roc_auc_score(is_unknown, unknown_score))
        except ValueError:
            auroc = None
    rows = []
    conf = probs.max(axis=1)
    pred_known_correct = pred_labels.astype(str) == y_test_labels.astype(str)
    known_mask = is_unknown == 0
    for coverage in [1.0, 0.95, 0.90, 0.80, 0.70]:
        keep = max(1, int(round(len(conf) * coverage)))
        idx = np.argsort(-conf)[:keep]
        cov_actual = float(len(idx) / len(conf))
        if np.any(known_mask[idx]):
            known_acc = float(pred_known_correct[idx][known_mask[idx]].mean())
        else:
            known_acc = float("nan")
        unknown_capture = float(is_unknown[idx].mean())
        rows.append(
            {
                "coverage_target": coverage,
                "coverage_actual": cov_actual,
                "known_accuracy": known_acc,
                "unknown_fraction_kept": unknown_capture,
            }
        )
    payload = {
        "status": "success",
        "holdout_label": holdout_label,
        "unknown_vs_known_auroc": auroc,
        "unknown_rate_test": float(is_unknown.mean()),
        "rows": rows,
    }
    with (out_dir / "open_set_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _run_tabular_cross_day_pairwise(
    *,
    clf: ClassifierMixin,
    model_name: str,
    input_type: str,
    variant: str,
    train_day: str,
    source_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    if "__day" not in source_df.columns or "Label" not in source_df.columns:
        return
    rows: list[dict[str, Any]] = []
    for day in CIC_DAYS:
        part = source_df[source_df["__day"] == day].copy()
        if len(part) == 0:
            continue
        if input_type == "sentence":
            text_col = variant
            if text_col not in part.columns:
                continue
            part = part.dropna(subset=[text_col, "Label"]).copy()
            if len(part) == 0:
                continue
            X = SentenceStatsVectorizer(top_k_symbols=32, top_k_bigrams=32)
            # use the fitted vectorizer from model pipeline metadata is unavailable here;
            # therefore we only run pairwise transfer for timeseries-tabular and sentence models with persisted vectorizer.
            vec_path = out_dir / "vectorizer.pkl"
            if not vec_path.exists():
                continue
            X = joblib.load(vec_path)
            X_part = X.transform(part[text_col])
        else:
            part = part.dropna(subset=["Label"]).copy()
            if len(part) == 0:
                continue
            X_part = timeseries_summary_features(part)
        y_part = part["Label"].astype(str).to_numpy()
        pred = clf.predict(X_part).astype(str)
        rep = classification_report(y_part, pred, output_dict=True, zero_division=0)
        rows.append(
            {
                "model": model_name,
                "input_type": input_type,
                "variant": variant,
                "train_day": train_day,
                "test_day": day,
                "accuracy": float(rep["accuracy"]),
                "macro_f1": float(rep["macro avg"]["f1-score"]),
                "n_samples": int(len(part)),
            }
        )
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "cross_day_pairwise.csv", index=False)


def _sample_logreg_params(rng: np.random.Generator) -> dict[str, Any]:
    c_values = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    solver_values = ["lbfgs", "saga"]
    return {
        "C": float(c_values[int(rng.integers(0, len(c_values)))]),
        "solver": solver_values[int(rng.integers(0, len(solver_values)))],
    }


def _sample_lightgbm_params(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "n_estimators": int(rng.choice([200, 300, 400, 600])),
        "learning_rate": float(rng.choice([0.02, 0.05, 0.08, 0.12])),
        "num_leaves": int(rng.choice([31, 63, 95, 127])),
        "max_depth": int(rng.choice([-1, 8, 12, 16])),
        "min_child_samples": int(rng.choice([10, 20, 40, 80])),
        "subsample": float(rng.choice([0.7, 0.85, 1.0])),
        "colsample_bytree": float(rng.choice([0.7, 0.85, 1.0])),
    }


def _build_tabular_estimator(model_name: str, args: argparse.Namespace, params: dict[str, Any] | None = None) -> ClassifierMixin:
    params = params or {}
    if model_name == "logreg":
        c_value = float(params.get("C", args.logreg_c))
        solver = str(params.get("solver", args.logreg_solver))
        if solver not in {"lbfgs", "saga"}:
            raise ValueError(f"Unsupported logistic solver: {solver}")
        clf = LogisticRegression(
            C=c_value,
            solver=solver,
            max_iter=args.logreg_max_iter,
            class_weight="balanced",
            random_state=args.seed,
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", clf),
            ]
        )

    if model_name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("lightgbm is required for model 'lightgbm'. Install it in the idps environment.") from exc
        return LGBMClassifier(
            n_estimators=int(params.get("n_estimators", args.lgbm_n_estimators)),
            learning_rate=float(params.get("learning_rate", args.lgbm_learning_rate)),
            num_leaves=int(params.get("num_leaves", args.lgbm_num_leaves)),
            max_depth=int(params.get("max_depth", args.lgbm_max_depth)),
            min_child_samples=int(params.get("min_child_samples", args.lgbm_min_child_samples)),
            subsample=float(params.get("subsample", args.lgbm_subsample)),
            colsample_bytree=float(params.get("colsample_bytree", args.lgbm_colsample_bytree)),
            class_weight="balanced",
            random_state=args.seed,
            n_jobs=_n_jobs(),
            verbose=-1,
        )
    raise ValueError(f"Unsupported tabular model: {model_name}")


def _fit_tabular_with_optional_search(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    args: argparse.Namespace,
    *,
    cv_path: Path,
) -> ClassifierMixin:
    use_search = args.random_search_trials > 1 or args.cv_folds > 1
    if not use_search:
        return _build_tabular_estimator(model_name, args).fit(X_train, y_train)

    cv_folds = max(2, int(args.cv_folds))
    n_trials = max(1, int(args.random_search_trials))
    rng = np.random.default_rng(args.seed)
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=args.seed)

    best_score = -1.0
    best_params: dict[str, Any] | None = None
    trial_logs: list[dict[str, Any]] = []
    tried: set[str] = set()

    for t in range(n_trials):
        if model_name == "logreg":
            params = _sample_logreg_params(rng)
        elif model_name == "lightgbm":
            params = _sample_lightgbm_params(rng)
        else:
            raise ValueError(f"Unsupported model for CV search: {model_name}")
        key = json.dumps(params, sort_keys=True)
        if key in tried:
            continue
        tried.add(key)

        fold_scores: list[float] = []
        for tr_idx, va_idx in kf.split(X_train, y_train):
            clf = _build_tabular_estimator(model_name, args, params)
            clf.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            pred = clf.predict(X_train.iloc[va_idx])
            rep = classification_report(y_train[va_idx], pred, output_dict=True, zero_division=0)
            fold_scores.append(float(rep["macro avg"]["f1-score"]))
        mean_score = float(np.mean(fold_scores))
        trial_logs.append({"trial": t + 1, "params": params, "fold_macro_f1": fold_scores, "mean_macro_f1": mean_score})
        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    if best_params is None:
        best_params = {}

    cv_path.parent.mkdir(parents=True, exist_ok=True)
    with cv_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "enabled": True,
                "model": model_name,
                "cv_folds": cv_folds,
                "random_search_trials": n_trials,
                "best_params": best_params,
                "best_mean_macro_f1": best_score,
                "trials": trial_logs,
            },
            f,
            indent=2,
        )

    final_clf = _build_tabular_estimator(model_name, args, best_params)
    final_clf.fit(X_train, y_train)
    return final_clf


def _is_benign_label(label: str) -> bool:
    # The preprocessing labels benign flows "Normal"; "BENIGN" is the CIC CSV convention.
    return str(label).strip().upper() in {"BENIGN", "NORMAL"}


def _fit_predict_hierarchical_tabular(
    *,
    model_name: str,
    X_train: pd.DataFrame,
    y_train_labels: np.ndarray,
    X_test: pd.DataFrame,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    y_train_str = y_train_labels.astype(str)
    benign_mask = np.array([_is_benign_label(x) for x in y_train_str], dtype=bool)
    attack_mask = ~benign_mask
    if attack_mask.sum() < 2:
        raise ValueError("Hierarchical objective requires at least two attack samples in training.")
    y_stage1 = attack_mask.astype(np.int64)
    clf_stage1 = _fit_tabular_with_optional_search(
        model_name,
        X_train,
        y_stage1,
        args,
        cv_path=out_dir / "cv_summary_stage1.json",
    )

    attack_labels = sorted(pd.Series(y_train_str[attack_mask]).unique().tolist())
    stage2_payload: dict[str, Any] = {"single_attack_label": None}
    if len(attack_labels) >= 2:
        clf_stage2 = _fit_tabular_with_optional_search(
            model_name,
            X_train.iloc[attack_mask],
            y_train_str[attack_mask],
            args,
            cv_path=out_dir / "cv_summary_stage2.json",
        )
        p2 = clf_stage2.predict_proba(X_test)
        stage2_classes = [str(x) for x in clf_stage2.classes_.tolist()]
        stage2_payload["model"] = clf_stage2
    else:
        only_label = attack_labels[0]
        p2 = np.ones((len(X_test), 1), dtype=np.float64)
        stage2_classes = [only_label]
        stage2_payload["single_attack_label"] = only_label
        stage2_payload["model"] = None

    stage1_classes = clf_stage1.classes_.tolist()
    attack_idx = int(stage1_classes.index(1))
    p_attack = clf_stage1.predict_proba(X_test)[:, attack_idx]

    benign_name = next((str(x) for x in y_train_str if _is_benign_label(x)), "Normal")
    class_labels = [benign_name] + [c for c in stage2_classes if not _is_benign_label(c)]
    probs = np.zeros((len(X_test), len(class_labels)), dtype=np.float64)
    probs[:, 0] = 1.0 - p_attack
    class_to_idx = {c: i for i, c in enumerate(class_labels)}
    for j, lbl in enumerate(stage2_classes):
        if _is_benign_label(lbl):
            continue
        probs[:, class_to_idx[lbl]] = p_attack * p2[:, j]
    row_sums = probs.sum(axis=1, keepdims=True)
    probs = np.divide(probs, np.where(row_sums <= 0, 1.0, row_sums))

    pred_idx = np.argmax(probs, axis=1)
    pred_labels = np.array([class_labels[i] for i in pred_idx], dtype=object)
    artifacts = {
        "stage1": clf_stage1,
        "stage2": stage2_payload.get("model"),
        "stage2_classes": stage2_classes,
        "class_labels": class_labels,
    }
    return pred_labels, probs, class_labels, artifacts


def _write_shap_manifest(out_dir: Path, payload: dict[str, Any]) -> None:
    shap_dir = out_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    with (shap_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _write_explainability_manifest(out_dir: Path, payload: dict[str, Any]) -> None:
    xai_dir = out_dir / "explainability"
    xai_dir.mkdir(parents=True, exist_ok=True)
    with (xai_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _reduce_tree_shap_mean_abs(shap_values: Any) -> np.ndarray:
    return _per_sample_abs_attribution(shap_values).mean(axis=0)


def _per_sample_abs_attribution(shap_values: Any) -> np.ndarray:
    """Collapse SHAP output to [samples, features] mean |attribution| over classes."""
    if isinstance(shap_values, list):
        stacked = np.stack([np.asarray(v) for v in shap_values], axis=-1)
        return np.mean(np.abs(stacked), axis=2)
    arr = np.asarray(shap_values)
    if arr.ndim == 2:
        return np.abs(arr)
    if arr.ndim == 3:
        return np.mean(np.abs(arr), axis=2)
    raise ValueError(f"Unsupported SHAP value shape: {arr.shape}")


def _save_sample_attributions(
    shap_dir: Path,
    scores: np.ndarray,
    feature_names: list[str],
    truth: np.ndarray,
    pred: np.ndarray,
    **extra: np.ndarray,
) -> None:
    """Persist per-sample attributions so TP/FP/FN groups can be compared in post-analysis."""
    shap_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        shap_dir / "sample_attributions.npz",
        scores=np.asarray(scores, dtype=np.float32),
        feature_names=np.asarray([str(x) for x in feature_names]),
        truth=np.asarray([str(x) for x in truth]),
        pred=np.asarray([str(x) for x in pred]),
        **{k: np.asarray(v) for k, v in extra.items()},
    )


def _idx_to_labels(idx: np.ndarray, class_labels: list[str] | None) -> np.ndarray:
    if not class_labels:
        return np.asarray([str(int(i)) for i in idx])
    return np.asarray([class_labels[int(i)] if 0 <= int(i) < len(class_labels) else str(int(i)) for i in idx])


def _run_tree_shap(
    *,
    clf: ClassifierMixin,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    out_dir: Path,
    top_k: int,
    max_samples: int,
    model_family: str,
) -> None:
    import shap

    if len(X_test) == 0:
        raise ValueError("Cannot run SHAP on empty test set.")

    eval_idx = _stratified_sample_indices(y_test, max_samples, seed=9)
    n_eval = len(eval_idx)
    X_eval = X_test.iloc[eval_idx].copy()
    y_eval = y_test[eval_idx]

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_eval)
    feature_importance = _reduce_tree_shap_mean_abs(shap_values)

    shap_dir = out_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    _save_sample_attributions(shap_dir, _per_sample_abs_attribution(shap_values), X_eval.columns.tolist(), y_eval, clf.predict(X_eval))
    fi_df = (
        pd.DataFrame({"feature": X_eval.columns.tolist(), "mean_abs_shap": feature_importance})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    fi_df.to_csv(shap_dir / "feature_importance.csv", index=False)
    fi_df.head(top_k).to_csv(shap_dir / "feature_importance_top.csv", index=False)

    pred = clf.predict(X_eval)
    eval_df = pd.DataFrame({"truth_label": y_eval, "pred_label": pred})
    eval_df.to_csv(shap_dir / "eval_predictions.csv", index=False)

    _write_shap_manifest(
        out_dir,
        {
            "status": "success",
            "applicable": True,
            "method": "TreeExplainer",
            "model_family": model_family,
            "samples_explained": int(n_eval),
            "top_k_features": int(top_k),
        },
    )


def _run_baseline_permutation_importance(
    *,
    clf: ClassifierMixin,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    out_dir: Path,
    max_samples: int,
) -> None:
    if len(X_test) == 0:
        raise ValueError("Cannot run permutation importance on empty test set.")
    eval_idx = _stratified_sample_indices(y_test, max_samples, seed=9)
    X_eval = X_test.iloc[eval_idx].copy()
    y_eval = y_test[eval_idx]

    perm = permutation_importance(
        clf,
        X_eval,
        y_eval,
        n_repeats=8,
        random_state=9,
        scoring="f1_macro",
        n_jobs=_n_jobs(),
    )
    perm_df = pd.DataFrame(
        {
            "feature": X_eval.columns.tolist(),
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    xai_dir = out_dir / "explainability"
    xai_dir.mkdir(parents=True, exist_ok=True)
    perm_df.to_csv(xai_dir / "permutation_importance.csv", index=False)


def _run_linear_shap(
    *,
    clf: ClassifierMixin,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    out_dir: Path,
    top_k: int,
    max_samples: int,
) -> None:
    import shap

    if len(X_test) == 0:
        raise ValueError("Cannot run SHAP on empty test set.")

    if not isinstance(clf, Pipeline) or "scaler" not in clf.named_steps or "clf" not in clf.named_steps:
        raise TypeError("Linear SHAP expects a Pipeline(scaler, clf).")

    scaler: StandardScaler = clf.named_steps["scaler"]
    linear_clf: LogisticRegression = clf.named_steps["clf"]

    eval_idx = _stratified_sample_indices(y_test, max_samples, seed=9)
    n_eval = len(eval_idx)
    X_eval = X_test.iloc[eval_idx].copy()
    y_eval = y_test[eval_idx]
    bg_n = min(len(X_train), max(256, n_eval))
    bg_idx = np.sort(np.random.default_rng(11).choice(len(X_train), size=bg_n, replace=False))
    X_bg = X_train.iloc[bg_idx].copy()

    X_bg_scaled = scaler.transform(X_bg)
    X_eval_scaled = scaler.transform(X_eval)

    explainer = shap.LinearExplainer(linear_clf, X_bg_scaled)
    shap_values = explainer.shap_values(X_eval_scaled)
    feature_importance = _reduce_tree_shap_mean_abs(shap_values)

    shap_dir = out_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    _save_sample_attributions(shap_dir, _per_sample_abs_attribution(shap_values), X_eval.columns.tolist(), y_eval, clf.predict(X_eval))
    fi_df = (
        pd.DataFrame({"feature": X_eval.columns.tolist(), "mean_abs_shap": feature_importance})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    fi_df.to_csv(shap_dir / "feature_importance.csv", index=False)
    fi_df.head(top_k).to_csv(shap_dir / "feature_importance_top.csv", index=False)

    pred = clf.predict(X_eval)
    eval_df = pd.DataFrame({"truth_label": y_eval, "pred_label": pred})
    eval_df.to_csv(shap_dir / "eval_predictions.csv", index=False)

    _write_shap_manifest(
        out_dir,
        {
            "status": "success",
            "applicable": True,
            "method": "LinearExplainer",
            "model_family": "logistic_regression",
            "samples_explained": int(n_eval),
            "top_k_features": int(top_k),
        },
    )


def _write_baseline_feature_profile(out_dir: Path, X_train: pd.DataFrame, metadata: dict[str, Any] | None = None) -> None:
    prep_dir = out_dir / "preprocessing"
    prep_dir.mkdir(parents=True, exist_ok=True)
    feature_names = X_train.columns.tolist()
    stats_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean": X_train.mean(axis=0).to_numpy(dtype=np.float64),
            "std": X_train.std(axis=0).to_numpy(dtype=np.float64),
            "min": X_train.min(axis=0).to_numpy(dtype=np.float64),
            "median": X_train.median(axis=0).to_numpy(dtype=np.float64),
            "p95": X_train.quantile(0.95, axis=0).to_numpy(dtype=np.float64),
            "max": X_train.max(axis=0).to_numpy(dtype=np.float64),
        }
    ).sort_values("std", ascending=False)
    stats_df.to_csv(prep_dir / "feature_summary.csv", index=False)
    profile = {
        "feature_count": int(len(feature_names)),
        "feature_names": feature_names,
    }
    if metadata:
        profile["metadata"] = metadata
    with (prep_dir / "feature_schema.json").open("w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)


def _stack_deep_shap_values(shap_values: Any) -> np.ndarray:
    if isinstance(shap_values, list):
        if len(shap_values) == 0:
            raise ValueError("Received empty SHAP value list.")
        arrays = [np.asarray(v) for v in shap_values]
        return np.stack(arrays, axis=-1)
    arr = np.asarray(shap_values)
    if arr.ndim < 3:
        raise ValueError(f"Unsupported deep SHAP tensor rank: {arr.ndim}")
    return arr


def _sample_dataset_tensors(
    dataset: Dataset,
    n_samples: int,
    *,
    stratified: bool = True,
    seed: int = 9,
) -> tuple[torch.Tensor, np.ndarray]:
    labels = getattr(dataset, "labels", None)
    if stratified and labels is not None:
        indices = _stratified_sample_indices(np.asarray(labels), n_samples, seed=seed)
    else:
        n = min(n_samples, len(dataset))
        indices = np.sort(np.random.default_rng(seed).choice(len(dataset), size=n, replace=False)) if n else np.asarray([], dtype=np.int64)
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    for i in indices:
        x, y = dataset[int(i)]
        xs.append(x)
        ys.append(int(y))
    if not xs:
        raise ValueError("Cannot sample zero elements from dataset.")
    return torch.stack(xs, dim=0), np.asarray(ys, dtype=np.int64)


def _rnn_grad_context(device: torch.device):
    """cuDNN RNN kernels refuse backward in eval mode; fall back to native kernels for attribution."""
    if device.type == "cuda":
        return torch.backends.cudnn.flags(enabled=False)
    return contextlib.nullcontext()


def _run_timeseries_deep_shap(
    *,
    model: nn.Module,
    train_ds: Dataset,
    test_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    max_background: int,
    max_samples: int,
    class_labels: list[str] | None = None,
) -> None:
    import shap

    model.eval()
    bg_x, _ = _sample_dataset_tensors(train_ds, max_background, stratified=False, seed=13)
    eval_x, eval_y = _sample_dataset_tensors(test_ds, max_samples)

    bg_x = bg_x.to(device)
    eval_x = eval_x.to(device)

    with _rnn_grad_context(device):
        explainer = shap.GradientExplainer(model, bg_x)
        shap_values = explainer.shap_values(eval_x)
    stacked = _stack_deep_shap_values(shap_values)
    # Expected shape: [samples, seq_len, channels, classes] (or similar after stacking)
    if stacked.ndim != 4:
        raise ValueError(f"Unexpected timeseries SHAP tensor shape: {stacked.shape}")
    channel_importance = np.mean(np.abs(stacked), axis=(0, 1, 3))
    timestep_importance = np.mean(np.abs(stacked), axis=(0, 2, 3))

    shap_dir = out_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    channel_df = pd.DataFrame(
        {
            "channel": ["gap_ms", "size", "dir"],
            "mean_abs_shap": channel_importance.tolist(),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    channel_df.to_csv(shap_dir / "channel_importance.csv", index=False)

    timestep_df = pd.DataFrame(
        {
            "timestep_from_left_pad": np.arange(len(timestep_importance), dtype=np.int64),
            "mean_abs_shap": timestep_importance.tolist(),
        }
    )
    timestep_df.to_csv(shap_dir / "timestep_importance.csv", index=False)

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
        logits = model(eval_x)
        pred = torch.argmax(logits, dim=1).detach().cpu().numpy()
    pd.DataFrame({"truth_idx": eval_y, "pred_idx": pred}).to_csv(shap_dir / "eval_predictions.csv", index=False)
    _save_sample_attributions(
        shap_dir,
        np.mean(np.abs(stacked), axis=(1, 3)),
        ["gap_ms", "size", "dir"],
        _idx_to_labels(eval_y, class_labels),
        _idx_to_labels(pred, class_labels),
    )

    _write_shap_manifest(
        out_dir,
        {
            "status": "success",
            "applicable": True,
            "method": "GradientExplainer",
            "model_family": "sequence_timeseries",
            "samples_explained": int(len(eval_y)),
            "background_samples": int(bg_x.shape[0]),
        },
    )


class _SentenceLSTMEmbeddingWrapper(nn.Module):
    def __init__(self, model: SentenceLSTM) -> None:
        super().__init__()
        self.model = model

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.model.forward_from_embeddings(emb)


class _SentenceTransformerEmbeddingWrapper(nn.Module):
    def __init__(self, model: SentenceTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        key_padding_mask = emb.abs().sum(dim=2).eq(0)
        return self.model.forward_from_embeddings(emb, key_padding_mask)


def _token_id_to_symbol(token_id: int) -> str:
    if token_id <= 0:
        return "<PAD>"
    byte_val = int(token_id - 1)
    if 32 <= byte_val <= 126:
        return chr(byte_val)
    return f"0x{byte_val:02x}"


def _run_sentence_deep_shap(
    *,
    model: nn.Module,
    model_name: str,
    train_ds: Dataset,
    test_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    max_background: int,
    max_samples: int,
    token_id_map: dict[int, str] | None = None,
    class_labels: list[str] | None = None,
) -> None:
    import shap

    if not hasattr(model, "embedding"):
        raise TypeError("Sentence SHAP requires model.embedding.")

    bg_tokens, _ = _sample_dataset_tensors(train_ds, max_background, stratified=False, seed=13)
    eval_tokens, eval_y = _sample_dataset_tensors(test_ds, max_samples)
    bg_tokens = bg_tokens.to(device)
    eval_tokens = eval_tokens.to(device)

    embedding_layer = getattr(model, "embedding")
    with torch.no_grad():
        bg_emb = embedding_layer(bg_tokens)
        eval_emb = embedding_layer(eval_tokens)

    if isinstance(model, SentenceLSTM):
        expl_model: nn.Module = _SentenceLSTMEmbeddingWrapper(model)
        expl_model.train()
    elif isinstance(model, SentenceTransformer):
        expl_model = _SentenceTransformerEmbeddingWrapper(model)
        expl_model.eval()
    else:
        raise TypeError(f"Unsupported sentence model for SHAP: {type(model).__name__}")

    expl_model = expl_model.to(device)
    if isinstance(model, SentenceLSTM) and device.type == "cuda":
        with torch.backends.cudnn.flags(enabled=False):
            explainer = shap.GradientExplainer(expl_model, bg_emb)
            shap_values = explainer.shap_values(eval_emb)
    else:
        explainer = shap.GradientExplainer(expl_model, bg_emb)
        shap_values = explainer.shap_values(eval_emb)
    stacked = _stack_deep_shap_values(shap_values)
    if stacked.ndim != 4:
        raise ValueError(f"Unexpected sentence SHAP tensor shape: {stacked.shape}")

    timestep_importance = np.mean(np.abs(stacked), axis=(0, 2, 3))
    token_position_scores = np.mean(np.abs(stacked), axis=(2, 3))  # [N, T]

    eval_tokens_np = eval_tokens.detach().cpu().numpy()
    token_rows: list[dict[str, Any]] = []
    for token_id in np.unique(eval_tokens_np):
        token_id_int = int(token_id)
        if token_id_int <= 0:
            continue
        mask = eval_tokens_np == token_id_int
        token_count = int(mask.sum())
        if token_count <= 0:
            continue
        mean_score = float(token_position_scores[mask].mean())
        token_rows.append(
            {
                "token_id": token_id_int,
                "symbol": token_id_map.get(token_id_int, _token_id_to_symbol(token_id_int))
                if token_id_map is not None
                else _token_id_to_symbol(token_id_int),
                "occurrences": token_count,
                "mean_abs_shap": mean_score,
            }
        )
    token_df = pd.DataFrame(token_rows)
    if not token_df.empty:
        token_df = token_df.sort_values("mean_abs_shap", ascending=False)
    else:
        token_df = pd.DataFrame(columns=["token_id", "symbol", "occurrences", "mean_abs_shap"])

    shap_dir = out_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "timestep_from_left_pad": np.arange(len(timestep_importance), dtype=np.int64),
            "mean_abs_shap": timestep_importance.tolist(),
        }
    ).to_csv(shap_dir / "timestep_importance.csv", index=False)
    token_df.to_csv(shap_dir / "token_importance.csv", index=False)

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
        logits = model(eval_tokens)
        pred = torch.argmax(logits, dim=1).detach().cpu().numpy()
    pd.DataFrame({"truth_idx": eval_y, "pred_idx": pred}).to_csv(shap_dir / "eval_predictions.csv", index=False)
    vocab_ids = np.unique(eval_tokens_np)
    symbol_lookup = {
        int(t): (token_id_map.get(int(t), _token_id_to_symbol(int(t))) if token_id_map is not None else _token_id_to_symbol(int(t)))
        for t in vocab_ids
    }
    _save_sample_attributions(
        shap_dir,
        token_position_scores,
        [f"pos_{i}" for i in range(token_position_scores.shape[1])],
        _idx_to_labels(eval_y, class_labels),
        _idx_to_labels(pred, class_labels),
        tokens=eval_tokens_np.astype(np.int32),
        vocab_ids=vocab_ids.astype(np.int32),
        vocab_symbols=np.asarray([symbol_lookup[int(t)] for t in vocab_ids]),
    )

    _write_shap_manifest(
        out_dir,
        {
            "status": "success",
            "applicable": True,
            "method": "GradientExplainer",
            "model_family": f"{model_name}_sentence_embedding",
            "samples_explained": int(len(eval_y)),
            "background_samples": int(bg_emb.shape[0]),
            "input_level": "embedding",
            "limitations": [
                "Attribution is computed on embedding dimensions and aggregated to token/timestep summaries.",
                "Token-level importance is tied to the learned embedding space and background sampling.",
            ],
        },
    )


def _run_sentence_counterfactual_edits(
    *,
    model: nn.Module,
    test_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    max_samples: int,
) -> None:
    labels = getattr(test_ds, "labels", None)
    if labels is not None:
        sample_indices = _stratified_sample_indices(np.asarray(labels), max_samples, seed=9)
    else:
        sample_indices = np.arange(min(len(test_ds), max_samples))
    if len(sample_indices) <= 0:
        return
    rng = np.random.default_rng(9)
    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for i in (int(v) for v in sample_indices):
            xb, yb = test_ds[i]
            x = xb.unsqueeze(0).to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
            base_idx = int(np.argmax(prob))
            base_conf = float(prob[base_idx])
            seq = xb.clone().numpy().astype(np.int64)
            nz = np.where(seq != 0)[0]
            if len(nz) == 0:
                rows.append(
                    {
                        "sample_idx": i,
                        "truth_idx": int(yb.item()),
                        "base_pred_idx": base_idx,
                        "flipped": False,
                        "min_tokens_edited": np.nan,
                        "base_confidence": base_conf,
                        "counterfactual_confidence": np.nan,
                    }
                )
                continue
            start_min, start_max = int(nz.min()), int(nz.max())
            budgets = [1, 2, 4, 8]
            flipped = False
            min_budget = np.nan
            cf_conf = np.nan
            for b in budgets:
                if b > (start_max - start_min + 1) or b >= len(nz):
                    continue  # never erase the whole flow; a counterfactual must keep some evidence
                max_trials = min(24, max(1, (start_max - start_min + 1) - b + 1))
                starts = list(range(start_min, start_max - b + 2))
                if len(starts) > max_trials:
                    starts = rng.choice(starts, size=max_trials, replace=False).tolist()
                for s in starts:
                    x_cf = seq.copy()
                    x_cf[s : s + b] = 0
                    x_cf_t = torch.tensor(x_cf, dtype=torch.long, device=device).unsqueeze(0)
                    logits_cf = model(x_cf_t)
                    prob_cf = torch.softmax(logits_cf, dim=1).detach().cpu().numpy()[0]
                    pred_cf = int(np.argmax(prob_cf))
                    if pred_cf != base_idx:
                        flipped = True
                        min_budget = float(b)
                        cf_conf = float(prob_cf[pred_cf])
                        break
                if flipped:
                    break
            rows.append(
                {
                    "sample_idx": i,
                    "truth_idx": int(yb.item()),
                    "base_pred_idx": base_idx,
                    "flipped": flipped,
                    "min_tokens_edited": min_budget,
                    "base_confidence": base_conf,
                    "counterfactual_confidence": cf_conf,
                }
            )
    xai_dir = out_dir / "explainability"
    xai_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(xai_dir / "counterfactual_samples.csv", index=False)
    flipped_df = df[df["flipped"] == True]
    payload = {
        "status": "success",
        "samples_evaluated": int(len(df)),
        "flip_rate": float(df["flipped"].mean()) if len(df) else 0.0,
        "median_min_tokens_edited": float(flipped_df["min_tokens_edited"].median()) if len(flipped_df) else None,
    }
    with (xai_dir / "counterfactual_summary.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _run_timeseries_gradient_importance(
    *,
    model: nn.Module,
    test_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    max_samples: int,
) -> None:
    eval_x, _ = _sample_dataset_tensors(test_ds, max_samples)
    eval_x = eval_x.to(device)
    eval_x.requires_grad_(True)
    model.eval()

    with _rnn_grad_context(device):
        logits = model(eval_x)
        pred_idx = torch.argmax(logits, dim=1)
        selected = logits.gather(1, pred_idx.unsqueeze(1)).sum()
        model.zero_grad(set_to_none=True)
        selected.backward()

    grads = eval_x.grad.detach().abs().cpu().numpy()  # [N, T, C]
    channel_importance = grads.mean(axis=(0, 1))
    timestep_importance = grads.mean(axis=(0, 2))

    xai_dir = out_dir / "explainability"
    xai_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"channel": ["gap_ms", "size", "dir"], "importance": channel_importance}).sort_values(
        "importance", ascending=False
    ).to_csv(xai_dir / "gradient_channel_importance.csv", index=False)
    pd.DataFrame(
        {"timestep_from_left_pad": np.arange(len(timestep_importance), dtype=np.int64), "importance": timestep_importance}
    ).to_csv(xai_dir / "gradient_timestep_importance.csv", index=False)


def _run_timeseries_occlusion_importance(
    *,
    model: nn.Module,
    test_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    max_samples: int,
) -> None:
    eval_x, _ = _sample_dataset_tensors(test_ds, max_samples)
    eval_x = eval_x.to(device)
    model.eval()

    with torch.no_grad():
        base_logits = model(eval_x)
        pred_idx = torch.argmax(base_logits, dim=1)
        base_selected = base_logits.gather(1, pred_idx.unsqueeze(1)).squeeze(1)

        channel_drop: list[float] = []
        for c in range(eval_x.shape[2]):
            occluded = eval_x.clone()
            occluded[:, :, c] = 0.0
            occ_logits = model(occluded)
            occ_selected = occ_logits.gather(1, pred_idx.unsqueeze(1)).squeeze(1)
            drop = (base_selected - occ_selected).mean().item()
            channel_drop.append(float(drop))

        timestep_drop: list[float] = []
        for t in range(eval_x.shape[1]):
            occluded = eval_x.clone()
            occluded[:, t, :] = 0.0
            occ_logits = model(occluded)
            occ_selected = occ_logits.gather(1, pred_idx.unsqueeze(1)).squeeze(1)
            drop = (base_selected - occ_selected).mean().item()
            timestep_drop.append(float(drop))

    xai_dir = out_dir / "explainability"
    xai_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"channel": ["gap_ms", "size", "dir"], "importance": channel_drop}).sort_values(
        "importance", ascending=False
    ).to_csv(xai_dir / "occlusion_channel_importance.csv", index=False)
    pd.DataFrame(
        {"timestep_from_left_pad": np.arange(len(timestep_drop), dtype=np.int64), "importance": timestep_drop}
    ).to_csv(xai_dir / "occlusion_timestep_importance.csv", index=False)


def _run_token_occlusion_importance(
    *,
    model: nn.Module,
    test_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    max_samples: int,
    token_id_map: dict[int, str] | None = None,
    window: int = 8,
) -> None:
    """Mask token windows (set to <PAD>) and measure the drop in the predicted-class probability."""
    eval_x, _ = _sample_dataset_tensors(test_ds, max_samples)
    eval_x = eval_x.to(device)
    model.eval()
    seq_len = int(eval_x.shape[1])
    with torch.no_grad():
        base_prob = torch.softmax(model(eval_x).float(), dim=1)
        pred_idx = torch.argmax(base_prob, dim=1)
        base_sel = base_prob.gather(1, pred_idx.unsqueeze(1)).squeeze(1)
        n = int(eval_x.shape[0])
        per_sample_window_drop = np.zeros((n, (seq_len + window - 1) // window), dtype=np.float32)
        for w, start in enumerate(range(0, seq_len, window)):
            occluded = eval_x.clone()
            occluded[:, start : start + window] = 0
            occ_prob = torch.softmax(model(occluded).float(), dim=1)
            occ_sel = occ_prob.gather(1, pred_idx.unsqueeze(1)).squeeze(1)
            per_sample_window_drop[:, w] = (base_sel - occ_sel).detach().cpu().numpy()

    tokens = eval_x.detach().cpu().numpy()
    position_drop = np.repeat(per_sample_window_drop, window, axis=1)[:, :seq_len]
    token_rows: list[dict[str, Any]] = []
    for token_id in np.unique(tokens):
        tid = int(token_id)
        if tid <= 0:
            continue
        mask = tokens == tid
        token_rows.append(
            {
                "feature": token_id_map.get(tid, _token_id_to_symbol(tid)) if token_id_map is not None else _token_id_to_symbol(tid),
                "token_id": tid,
                "occurrences": int(mask.sum()),
                "importance": float(position_drop[mask].mean()),
            }
        )
    xai_dir = out_dir / "explainability"
    xai_dir.mkdir(parents=True, exist_ok=True)
    token_df = pd.DataFrame(token_rows, columns=["feature", "token_id", "occurrences", "importance"])
    token_df.sort_values("importance", ascending=False).to_csv(xai_dir / "occlusion_token_importance.csv", index=False)
    pd.DataFrame(
        {
            "window_start_from_left_pad": np.arange(0, seq_len, window, dtype=np.int64),
            "importance": per_sample_window_drop.mean(axis=0),
        }
    ).to_csv(xai_dir / "occlusion_window_importance.csv", index=False)


def _merge_run_status(out_dir: Path, updates: dict[str, Any]) -> None:
    payload = _load_json(out_dir / "run_status.json") or {}
    payload.update(updates)
    _write_run_status(out_dir, payload)


def _result_from_existing(run_dir: Path, args: argparse.Namespace, model_name: str, input_type: str, variant: str) -> RunResult:
    loaded = _load_existing_run_result(
        run_dir=run_dir,
        model_name=model_name,
        input_type=input_type,
        variant=variant,
        scope_name=str(getattr(args, "scope_name", "union")),
        scope_day=str(getattr(args, "scope_day", "all_weekdays")),
        imbalance_config=str(getattr(args, "imbalance_config", "default")),
        weighted_sampler=bool(getattr(args, "weighted_sampler", False)),
        class_weighted_loss=bool(getattr(args, "class_weighted_loss", False)),
        split_method=str(getattr(args, "split_method", "random")),
        train_fraction=float(getattr(args, "train_fraction", 1.0)),
        train_sample_mode=str(getattr(args, "train_sample_mode", "random")),
        sentence_seq_encoding=str(getattr(args, "sentence_seq_encoding", "")),
        truncation_strategy=str(getattr(args, "truncation_strategy", "")),
        structured_token_scheme=str(getattr(args, "structured_token_scheme", "")),
        open_set_holdout_label=str(getattr(args, "open_set_holdout_label", "")),
        training_objective=str(getattr(args, "training_objective", "flat")),
    )
    if loaded is None:
        raise RuntimeError(f"Cannot load existing run result from {run_dir}")
    return loaded


def _run_tabular_xai(
    *,
    model_name: str,
    clf: ClassifierMixin | None,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[str, str]:
    shap_status = "not_run"
    if args.run_shap:
        if clf is None:
            _write_shap_manifest(
                out_dir,
                {"status": "not_applicable", "applicable": False, "reason": "Hierarchical two-stage model has no single estimator to explain."},
            )
            shap_status = "not_applicable"
        else:
            try:
                if model_name == "lightgbm":
                    _run_tree_shap(
                        clf=clf,
                        X_train=X_train,
                        X_test=X_test,
                        y_test=y_test,
                        out_dir=out_dir,
                        top_k=args.shap_top_k,
                        max_samples=args.shap_samples,
                        model_family="lightgbm",
                    )
                elif model_name == "logreg":
                    _run_linear_shap(
                        clf=clf,
                        X_train=X_train,
                        X_test=X_test,
                        y_test=y_test,
                        out_dir=out_dir,
                        top_k=args.shap_top_k,
                        max_samples=args.shap_samples,
                    )
                else:
                    raise ValueError(f"Unsupported tabular SHAP model: {model_name}")
                shap_status = "success"
            except Exception as exc:
                _write_shap_manifest(
                    out_dir,
                    {
                        "status": "error",
                        "applicable": True,
                        "method": "model_specific",
                        "model_family": model_name,
                        "reason": f"{type(exc).__name__}: {exc}",
                    },
                )
                shap_status = "error"
    xai_status = "not_run"
    if args.run_explainability:
        if clf is None:
            _write_explainability_manifest(
                out_dir,
                {"status": "not_applicable", "applicable": False, "reason": "Hierarchical two-stage model has no single estimator to explain."},
            )
            xai_status = "not_applicable"
        else:
            try:
                _run_baseline_permutation_importance(
                    clf=clf,
                    X_test=X_test,
                    y_test=y_test,
                    out_dir=out_dir,
                    max_samples=args.explainability_samples,
                )
                _write_explainability_manifest(
                    out_dir,
                    {
                        "status": "success",
                        "applicable": True,
                        "methods": ["permutation_importance"],
                        "model_family": model_name,
                        "samples_explained": int(min(args.explainability_samples, len(X_test))),
                        "sampling": "class_stratified",
                    },
                )
                xai_status = "success"
            except Exception as exc:
                _write_explainability_manifest(
                    out_dir,
                    {"status": "error", "applicable": True, "methods": ["permutation_importance"], "reason": f"{type(exc).__name__}: {exc}"},
                )
                xai_status = "error"
    return shap_status, xai_status


def _explain_only_tabular(
    *,
    model_name: str,
    input_type: str,
    variant: str,
    featurize: Any,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    args: argparse.Namespace,
    out_dir: Path,
) -> RunResult:
    """Add SHAP/XAI artifacts to a completed run using the persisted model (no retraining)."""
    print(f"[XAI-BACKFILL] {model_name}/{input_type}/{slugify(variant)} -> {out_dir}", flush=True)
    clf = joblib.load(out_dir / "model.pkl")
    y_test_all = y[test_idx]
    n_eval = max(int(args.shap_samples), int(args.explainability_samples))
    eval_pos = _stratified_sample_indices(y_test_all, n_eval, seed=9)
    bg_n = min(len(train_idx), max(256, int(args.shap_background_samples)))
    bg_pos = np.sort(np.random.default_rng(11).choice(len(train_idx), size=bg_n, replace=False))
    X_test_s = featurize(test_idx[eval_pos]).reset_index(drop=True)
    X_train_s = featurize(train_idx[bg_pos]).reset_index(drop=True)
    shap_status, xai_status = _run_tabular_xai(
        model_name=model_name,
        clf=clf,
        X_train=X_train_s,
        X_test=X_test_s,
        y_test=y_test_all[eval_pos],
        args=args,
        out_dir=out_dir,
    )
    updates: dict[str, Any] = {}
    if args.run_shap:
        updates["shap_status"] = shap_status
    if args.run_explainability:
        updates["explainability_status"] = xai_status
    _merge_run_status(out_dir, updates)
    return _result_from_existing(out_dir, args, model_name, input_type, variant)


def _tabular_val_macro_f1(clf: ClassifierMixin | None, X_val: pd.DataFrame, y_val: np.ndarray) -> float:
    if clf is None or len(X_val) == 0:
        return float("nan")
    rep = classification_report(y_val, clf.predict(X_val), output_dict=True, zero_division=0)
    return float(rep["macro avg"]["f1-score"])


def _structured_encoder_params(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "size_bins": args.sentence_token_size_bins,
        "gap_bins": args.sentence_token_gap_bins,
        "delta_bins": args.sentence_token_delta_bins,
        "per_dir_gap_bins": args.sentence_token_per_dir_bins,
        "vocab_size": args.sentence_token_vocab_size,
        "burst_len_bins": args.sentence_token_burst_len_bins,
        "binning_mode": str(getattr(args, "structured_token_binning_mode", "quantile")),
        "use_relative_grammar": bool(getattr(args, "structured_token_use_relative_grammar", False)),
        "use_dual_stream_tokens": bool(getattr(args, "structured_token_use_dual_stream", False)),
        "seed": int(args.seed),
    }


def _structured_tabular_features(
    data: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray, args: argparse.Namespace
) -> tuple["StructuredTokenStatsVectorizer", pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Structured-token statistics for the tabular baselines, cached per encoder setting and split (LogReg and LightGBM
    share one featurisation)."""
    params = _structured_encoder_params(args)
    top_k = (int(args.sent_top_k_symbols), int(args.sent_top_k_bigrams))
    key_hash = hashlib.sha1(json.dumps({"params": params, "top_k": top_k, "v": 1}, sort_keys=True).encode("utf-8"))
    for part in (train_idx, val_idx, test_idx):
        key_hash.update(np.ascontiguousarray(part, dtype=np.int64).tobytes())
    key_hash.update(f"{len(data)}-{_source_fingerprint('sentences')}".encode("utf-8"))
    cache_path = FEATURE_CACHE_DIR / f"structured_tabular_{key_hash.hexdigest()[:16]}.joblib"
    use_cache = args.max_samples is None
    if use_cache and cache_path.exists():
        try:
            c = joblib.load(cache_path)
            print(f"[CACHE] structured token features loaded: {cache_path.name}", flush=True)
            return c["vectorizer"], c["X_train"], c["X_val"], c["X_test"]
        except Exception as exc:
            print(f"[WARN] Ignoring unreadable feature cache {cache_path.name} ({type(exc).__name__}: {exc})")
    t0 = time.perf_counter()
    frame = data[TRIPLET_COLUMNS]
    vectorizer = StructuredTokenStatsVectorizer(params, top_k_tokens=top_k[0], top_k_bigrams=top_k[1], seed=int(args.seed))
    vectorizer.fit(frame.iloc[train_idx])
    X_train = parallel_rows(_vectorize_chunk, frame.iloc[train_idx], vectorizer)
    X_val = parallel_rows(_vectorize_chunk, frame.iloc[val_idx], vectorizer)
    X_test = parallel_rows(_vectorize_chunk, frame.iloc[test_idx], vectorizer)
    print(f"[CACHE] structured token features computed in {time.perf_counter() - t0:.0f}s ({X_train.shape[1]} features)", flush=True)
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(f".tmp{os.getpid()}")
        joblib.dump({"vectorizer": vectorizer, "X_train": X_train, "X_val": X_val, "X_test": X_test}, tmp, compress=3)
        tmp.replace(cache_path)
    return vectorizer, X_train, X_val, X_test


def train_baseline_sentence(model_name: str, df: pd.DataFrame, column: str, args: argparse.Namespace, out_dir: Path) -> RunResult:
    t0_run = time.perf_counter()
    # The same tabular pipeline serves the transcription (text statistics) and structured packet tokens (token statistics).
    input_type = "structured" if column == STRUCTURED_VARIANT else "sentence"
    _write_preparing_status(
        out_dir,
        args,
        {
            "status": "running",
            "stage": "preparing_data",
            "model": model_name,
            "input_type": input_type,
            "variant": column,
            "split_method": str(getattr(args, "split_method", "random")),
            "train_fraction": float(getattr(args, "train_fraction", 1.0)),
        },
    )
    data = df.dropna(subset=[column, "Label"] if input_type == "sentence" else ["Label"]).copy()
    if args.max_samples is not None and args.max_samples < len(data):
        data, _ = robust_split(data, test_size=(len(data) - args.max_samples) / len(data), random_state=args.seed, stratify=data["Label"])
    if data["Label"].nunique() < 2:
        reason = "Skipped: fewer than 2 classes available for this scope."
        _write_skipped_run(out_dir, reason)
        return RunResult(
            model_name,
            input_type,
            column,
            str(getattr(args, "scope_name", "union")),
            str(getattr(args, "scope_day", "all_weekdays")),
            str(getattr(args, "imbalance_config", "default")),
            bool(getattr(args, "weighted_sampler", False)),
            bool(getattr(args, "class_weighted_loss", False)),
            str(getattr(args, "split_method", "random")),
            float(getattr(args, "train_fraction", 1.0)),
            str(getattr(args, "train_sample_mode", "random")),
            float("nan"),
            float("nan"),
            str(out_dir),
            "skipped",
            "skipped",
        )
    y = data["Label"].to_numpy()
    train_idx, val_idx, test_idx = split_indices(y, data["Time"] if "Time" in data.columns else None, args, groups=_session_groups(data))
    holdout_label = str(getattr(args, "open_set_holdout_label", "")).strip()
    if holdout_label:
        train_lbl = data.iloc[train_idx]["Label"].astype(str).to_numpy()
        train_idx = train_idx[train_lbl != holdout_label]
        val_lbl = data.iloc[val_idx]["Label"].astype(str).to_numpy()
        val_idx = val_idx[val_lbl != holdout_label]
    raw = data[column] if input_type == "sentence" else data[TRIPLET_COLUMNS]
    if bool(getattr(args, "explain_only", False)):
        saved_vectorizer = joblib.load(out_dir / "vectorizer.pkl")
        return _explain_only_tabular(
            model_name=model_name,
            input_type=input_type,
            variant=column,
            featurize=lambda pos: saved_vectorizer.transform(raw.iloc[pos]),
            y=y,
            train_idx=train_idx,
            test_idx=test_idx,
            args=args,
            out_dir=out_dir,
        )
    if input_type == "structured":
        vectorizer, X_train, X_val, X_test = _structured_tabular_features(data, train_idx, val_idx, test_idx, args)
    else:
        # The symbol/bigram vocabulary is learned from training rows only (no test-set leakage).
        vectorizer = SentenceStatsVectorizer(top_k_symbols=args.sent_top_k_symbols, top_k_bigrams=args.sent_top_k_bigrams)
        vectorizer.fit(raw.iloc[train_idx])
        X_train = parallel_rows(_vectorize_chunk, raw.iloc[train_idx], vectorizer)
        X_val = parallel_rows(_vectorize_chunk, raw.iloc[val_idx], vectorizer)
        X_test = parallel_rows(_vectorize_chunk, raw.iloc[test_idx], vectorizer)
    y_train, y_test = y[train_idx], y[test_idx]
    y_test_label = data.iloc[test_idx]["Label"].astype(str).to_numpy()
    if len(np.unique(y_train)) < 2:
        reason = "Skipped: training split contains fewer than 2 classes for this scope."
        _write_skipped_run(out_dir, reason)
        return RunResult(
            model_name,
            input_type,
            column,
            str(getattr(args, "scope_name", "union")),
            str(getattr(args, "scope_day", "all_weekdays")),
            str(getattr(args, "imbalance_config", "default")),
            bool(getattr(args, "weighted_sampler", False)),
            bool(getattr(args, "class_weighted_loss", False)),
            str(getattr(args, "split_method", "random")),
            float(getattr(args, "train_fraction", 1.0)),
            str(getattr(args, "train_sample_mode", "random")),
            float("nan"),
            float("nan"),
            str(out_dir),
            "skipped",
            "skipped",
        )

    training_objective = str(getattr(args, "training_objective", "flat"))
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_run_status(
        out_dir,
        {
            "status": "running",
            "stage": "training",
            "model": model_name,
            "input_type": input_type,
            "variant": column,
            "training_objective": training_objective,
            "n_total": int(len(data)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "split_method": str(getattr(args, "split_method", "random")),
            "train_fraction": float(getattr(args, "train_fraction", 1.0)),
        },
    )
    t0_pred = time.perf_counter()
    if training_objective == "hierarchical":
        try:
            pred, probs, class_labels, hier_artifacts = _fit_predict_hierarchical_tabular(
                model_name=model_name,
                X_train=X_train,
                y_train_labels=y_train.astype(str),
                X_test=X_test,
                args=args,
                out_dir=out_dir,
            )
            clf = None
            report = classification_report(y_test.astype(str), pred.astype(str), output_dict=True, zero_division=0)
        except Exception as exc:
            print(f"[WARN] Hierarchical objective fallback to flat ({type(exc).__name__}: {exc})")
            training_objective = "hierarchical_fallback_flat"
            clf = _fit_tabular_with_optional_search(model_name, X_train, y_train, args, cv_path=out_dir / "cv_summary.json")
            pred = clf.predict(X_test)
            probs = clf.predict_proba(X_test)
            class_labels = [str(x) for x in clf.classes_.tolist()]
            report = classification_report(y_test, pred, output_dict=True, zero_division=0)
            hier_artifacts = {}
    else:
        clf = _fit_tabular_with_optional_search(model_name, X_train, y_train, args, cv_path=out_dir / "cv_summary.json")
        pred = clf.predict(X_test)
        probs = clf.predict_proba(X_test)
        class_labels = [str(x) for x in clf.classes_.tolist()]
        report = classification_report(y_test, pred, output_dict=True, zero_division=0)
        hier_artifacts = {}
    infer_ms_per_sample = float((time.perf_counter() - t0_pred) * 1000.0 / max(1, len(X_test)))
    val_macro_f1 = _tabular_val_macro_f1(clf, X_val, y[val_idx])
    class_to_idx = {lbl: i for i, lbl in enumerate(class_labels)}
    y_test_idx = np.array([class_to_idx.get(str(v), -1) for v in y_test], dtype=np.int64)
    pred_idx = np.array([class_to_idx.get(str(v), -1) for v in np.asarray(pred).astype(str)], dtype=np.int64)
    if holdout_label:
        known_mask = y_test_label != holdout_label
        if np.any(known_mask):
            report = classification_report(y_test[known_mask], pred[known_mask], output_dict=True, zero_division=0)
        _write_open_set_metrics(
            out_dir=out_dir,
            y_test_labels=y_test_label,
            pred_labels=np.asarray(pred).astype(str),
            probs=np.asarray(probs, dtype=np.float64),
            holdout_label=holdout_label,
        )

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"report": report, "training_objective": training_objective, "inference_ms_per_sample": infer_ms_per_sample}, f, indent=2)
    pd.DataFrame(report).to_csv(out_dir / "classification_report.csv")
    score_metrics = _write_predictions_with_probabilities(
        out_dir=out_dir,
        truth_idx=y_test_idx,
        pred_idx=pred_idx,
        truth_labels=y_test.astype(str),
        pred_labels=np.asarray(pred).astype(str),
        class_labels=class_labels,
        probs=np.asarray(probs, dtype=np.float64),
        test_meta=data.iloc[test_idx][[c for c in ["__day", "Time", "Sublabel"] if c in data.columns]].assign(__row=np.asarray(test_idx)),
    )
    score_metrics["inference_ms_per_sample"] = infer_ms_per_sample
    with (out_dir / "score_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(score_metrics, f, indent=2)
    if not args.skip_robustness and clf is not None:
        _run_tabular_robustness(clf=clf, X_test=X_test, y_test=y_test, out_dir=out_dir, seed=args.seed)
    joblib.dump(vectorizer, out_dir / "vectorizer.pkl", compress=5)
    if bool(getattr(args, "run_cross_day_pairwise", False)) and str(getattr(args, "scope_name", "")) == "per_day" and clf is not None:
        _run_tabular_cross_day_pairwise(
            clf=clf,
            model_name=model_name,
            input_type=input_type,
            variant=column,
            train_day=str(getattr(args, "scope_day", "unknown")),
            source_df=getattr(args, "full_sentence_df", data),
            out_dir=out_dir,
        )
    if clf is not None:
        joblib.dump(clf, out_dir / "model.pkl", compress=5)
    else:
        joblib.dump(hier_artifacts.get("stage1"), out_dir / "model_stage1.pkl", compress=5)
        if hier_artifacts.get("stage2") is not None:
            joblib.dump(hier_artifacts.get("stage2"), out_dir / "model_stage2.pkl", compress=5)
    _write_baseline_feature_profile(out_dir, X_train, metadata=vectorizer.metadata())
    shap_status, xai_status = _run_tabular_xai(
        model_name=model_name,
        clf=clf,
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
        args=args,
        out_dir=out_dir,
    )
    _write_run_status(
        out_dir,
        {
            "status": "completed",
            "model": model_name,
            "input_type": input_type,
            "variant": column,
            **_run_meta(args),
            "val_macro_f1": val_macro_f1,
            "n_train": int(len(X_train)),
            "runtime_seconds": float(time.perf_counter() - t0_run),
            "shap_status": shap_status,
            "explainability_status": xai_status,
            "training_objective": training_objective,
            "test_macro_f1": float(report["macro avg"]["f1-score"]),
            "test_accuracy": float(report["accuracy"]),
        },
    )
    return RunResult(
        model_name,
        input_type,
        column,
        str(getattr(args, "scope_name", "union")),
        str(getattr(args, "scope_day", "all_weekdays")),
        str(getattr(args, "imbalance_config", "default")),
        bool(getattr(args, "weighted_sampler", False)),
        bool(getattr(args, "class_weighted_loss", False)),
        str(getattr(args, "split_method", "random")),
        float(getattr(args, "train_fraction", 1.0)),
        str(getattr(args, "train_sample_mode", "random")),
        report["macro avg"]["f1-score"],
        report["accuracy"],
        str(out_dir),
        shap_status,
        xai_status,
        str(getattr(args, "sentence_seq_encoding", "")),
        str(getattr(args, "truncation_strategy", "")),
        str(getattr(args, "structured_token_scheme", "")),
        holdout_label,
        training_objective,
    )


def train_baseline_timeseries(model_name: str, df: pd.DataFrame, variant: str, args: argparse.Namespace, out_dir: Path) -> RunResult:
    t0_run = time.perf_counter()
    _write_preparing_status(
        out_dir,
        args,
        {
            "status": "running",
            "stage": "preparing_data",
            "model": model_name,
            "input_type": "timeseries",
            "variant": variant,
            "split_method": str(getattr(args, "split_method", "random")),
            "train_fraction": float(getattr(args, "train_fraction", 1.0)),
        },
    )
    data = df.copy()
    if args.max_samples is not None and args.max_samples < len(data):
        data, _ = robust_split(data, test_size=(len(data) - args.max_samples) / len(data), random_state=args.seed, stratify=data["Label"])
    if data["Label"].nunique() < 2:
        reason = "Skipped: fewer than 2 classes available for this scope."
        _write_skipped_run(out_dir, reason)
        return RunResult(
            model_name,
            "timeseries",
            variant,
            str(getattr(args, "scope_name", "union")),
            str(getattr(args, "scope_day", "all_weekdays")),
            str(getattr(args, "imbalance_config", "default")),
            bool(getattr(args, "weighted_sampler", False)),
            bool(getattr(args, "class_weighted_loss", False)),
            str(getattr(args, "split_method", "random")),
            float(getattr(args, "train_fraction", 1.0)),
            str(getattr(args, "train_sample_mode", "random")),
            float("nan"),
            float("nan"),
            str(out_dir),
            "skipped",
            "skipped",
        )
    y = data["Label"].to_numpy()
    train_idx, val_idx, test_idx = split_indices(y, data["Time"] if "Time" in data.columns else None, args, groups=_session_groups(data))
    holdout_label = str(getattr(args, "open_set_holdout_label", "")).strip()
    if holdout_label:
        train_lbl = data.iloc[train_idx]["Label"].astype(str).to_numpy()
        train_idx = train_idx[train_lbl != holdout_label]
        val_lbl = data.iloc[val_idx]["Label"].astype(str).to_numpy()
        val_idx = val_idx[val_lbl != holdout_label]
    if bool(getattr(args, "explain_only", False)):
        return _explain_only_tabular(
            model_name=model_name,
            input_type="timeseries",
            variant=variant,
            featurize=lambda pos: timeseries_summary_features(data.iloc[pos]),
            y=y,
            train_idx=train_idx,
            test_idx=test_idx,
            args=args,
            out_dir=out_dir,
        )
    X = cached_timeseries_summary_features(data, args)
    X_train, X_val, X_test = X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    y_test_label = data.iloc[test_idx]["Label"].astype(str).to_numpy()
    if len(np.unique(y_train)) < 2:
        reason = "Skipped: training split contains fewer than 2 classes for this scope."
        _write_skipped_run(out_dir, reason)
        return RunResult(
            model_name,
            "timeseries",
            variant,
            str(getattr(args, "scope_name", "union")),
            str(getattr(args, "scope_day", "all_weekdays")),
            str(getattr(args, "imbalance_config", "default")),
            bool(getattr(args, "weighted_sampler", False)),
            bool(getattr(args, "class_weighted_loss", False)),
            str(getattr(args, "split_method", "random")),
            float(getattr(args, "train_fraction", 1.0)),
            str(getattr(args, "train_sample_mode", "random")),
            float("nan"),
            float("nan"),
            str(out_dir),
            "skipped",
            "skipped",
        )

    training_objective = str(getattr(args, "training_objective", "flat"))
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_run_status(
        out_dir,
        {
            "status": "running",
            "stage": "training",
            "model": model_name,
            "input_type": "timeseries",
            "variant": variant,
            "training_objective": training_objective,
            "n_total": int(len(data)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "split_method": str(getattr(args, "split_method", "random")),
            "train_fraction": float(getattr(args, "train_fraction", 1.0)),
        },
    )
    t0_pred = time.perf_counter()
    if training_objective == "hierarchical":
        try:
            pred, probs, class_labels, hier_artifacts = _fit_predict_hierarchical_tabular(
                model_name=model_name,
                X_train=X_train,
                y_train_labels=y_train.astype(str),
                X_test=X_test,
                args=args,
                out_dir=out_dir,
            )
            clf = None
            report = classification_report(y_test.astype(str), pred.astype(str), output_dict=True, zero_division=0)
        except Exception as exc:
            print(f"[WARN] Hierarchical objective fallback to flat ({type(exc).__name__}: {exc})")
            training_objective = "hierarchical_fallback_flat"
            clf = _fit_tabular_with_optional_search(model_name, X_train, y_train, args, cv_path=out_dir / "cv_summary.json")
            pred = clf.predict(X_test)
            probs = clf.predict_proba(X_test)
            class_labels = [str(x) for x in clf.classes_.tolist()]
            report = classification_report(y_test, pred, output_dict=True, zero_division=0)
            hier_artifacts = {}
    else:
        clf = _fit_tabular_with_optional_search(model_name, X_train, y_train, args, cv_path=out_dir / "cv_summary.json")
        pred = clf.predict(X_test)
        probs = clf.predict_proba(X_test)
        class_labels = [str(x) for x in clf.classes_.tolist()]
        report = classification_report(y_test, pred, output_dict=True, zero_division=0)
        hier_artifacts = {}
    infer_ms_per_sample = float((time.perf_counter() - t0_pred) * 1000.0 / max(1, len(X_test)))
    val_macro_f1 = _tabular_val_macro_f1(clf, X_val, y[val_idx])
    class_to_idx = {lbl: i for i, lbl in enumerate(class_labels)}
    y_test_str = y_test.astype(str)
    pred_str = np.asarray(pred).astype(str)
    y_test_idx = np.array([class_to_idx.get(v, -1) for v in y_test_str], dtype=np.int64)
    pred_idx = np.array([class_to_idx[v] for v in pred_str], dtype=np.int64)
    if holdout_label:
        known_mask = y_test_label != holdout_label
        if np.any(known_mask):
            report = classification_report(y_test[known_mask], pred[known_mask], output_dict=True, zero_division=0)
        _write_open_set_metrics(
            out_dir=out_dir,
            y_test_labels=y_test_label,
            pred_labels=pred_str,
            probs=np.asarray(probs, dtype=np.float64),
            holdout_label=holdout_label,
        )

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"report": report, "training_objective": training_objective, "inference_ms_per_sample": infer_ms_per_sample}, f, indent=2)
    pd.DataFrame(report).to_csv(out_dir / "classification_report.csv")
    score_metrics = _write_predictions_with_probabilities(
        out_dir=out_dir,
        truth_idx=y_test_idx,
        pred_idx=pred_idx,
        truth_labels=y_test_str,
        pred_labels=pred_str,
        class_labels=class_labels,
        probs=np.asarray(probs, dtype=np.float64),
        test_meta=data.iloc[test_idx][[c for c in ["__day", "Time", "Sublabel"] if c in data.columns]].assign(__row=np.asarray(test_idx)),
    )
    score_metrics["inference_ms_per_sample"] = infer_ms_per_sample
    with (out_dir / "score_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(score_metrics, f, indent=2)
    if not args.skip_robustness and clf is not None:
        _run_tabular_robustness(clf=clf, X_test=X_test, y_test=y_test, out_dir=out_dir, seed=args.seed)
    if bool(getattr(args, "run_cross_day_pairwise", False)) and str(getattr(args, "scope_name", "")) == "per_day" and clf is not None:
        _run_tabular_cross_day_pairwise(
            clf=clf,
            model_name=model_name,
            input_type="timeseries",
            variant=variant,
            train_day=str(getattr(args, "scope_day", "unknown")),
            source_df=getattr(args, "full_timeseries_df", data),
            out_dir=out_dir,
        )
    if clf is not None:
        joblib.dump(clf, out_dir / "model.pkl", compress=5)
    else:
        joblib.dump(hier_artifacts.get("stage1"), out_dir / "model_stage1.pkl", compress=5)
        if hier_artifacts.get("stage2") is not None:
            joblib.dump(hier_artifacts.get("stage2"), out_dir / "model_stage2.pkl", compress=5)
    _write_baseline_feature_profile(out_dir, X_train, metadata={"vectorizer": "timeseries_summary_stats"})
    shap_status, xai_status = _run_tabular_xai(
        model_name=model_name,
        clf=clf,
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
        args=args,
        out_dir=out_dir,
    )
    _write_run_status(
        out_dir,
        {
            "status": "completed",
            "model": model_name,
            "input_type": "timeseries",
            "variant": variant,
            **_run_meta(args),
            "val_macro_f1": val_macro_f1,
            "n_train": int(len(X_train)),
            "runtime_seconds": float(time.perf_counter() - t0_run),
            "shap_status": shap_status,
            "explainability_status": xai_status,
            "training_objective": training_objective,
            "test_macro_f1": float(report["macro avg"]["f1-score"]),
            "test_accuracy": float(report["accuracy"]),
        },
    )
    return RunResult(
        model_name,
        "timeseries",
        variant,
        str(getattr(args, "scope_name", "union")),
        str(getattr(args, "scope_day", "all_weekdays")),
        str(getattr(args, "imbalance_config", "default")),
        bool(getattr(args, "weighted_sampler", False)),
        bool(getattr(args, "class_weighted_loss", False)),
        str(getattr(args, "split_method", "random")),
        float(getattr(args, "train_fraction", 1.0)),
        str(getattr(args, "train_sample_mode", "random")),
        report["macro avg"]["f1-score"],
        report["accuracy"],
        str(out_dir),
        shap_status,
        xai_status,
        str(getattr(args, "sentence_seq_encoding", "")),
        str(getattr(args, "truncation_strategy", "")),
        str(getattr(args, "structured_token_scheme", "")),
        holdout_label,
        training_objective,
    )


def train_sequence_sentence(model_name: str, df: pd.DataFrame, column: str, args: argparse.Namespace, out_dir: Path) -> RunResult:
    # 'structured' tokens are derived from raw packet triplets; 'sentence' uses the transcription text as byte tokens.
    input_type = "structured" if args.sentence_seq_encoding == "structured" else "sentence"
    _write_preparing_status(
        out_dir,
        args,
        {
            "status": "running",
            "stage": "preparing_data",
            "model": model_name,
            "input_type": input_type,
            "variant": column,
            "split_method": str(getattr(args, "split_method", "random")),
            "train_fraction": float(getattr(args, "train_fraction", 1.0)),
        },
    )
    data = df.dropna(subset=[column, "Label"] if input_type == "sentence" else ["Label"]).copy()
    if args.max_samples is not None and args.max_samples < len(data):
        data, _ = robust_split(data, test_size=(len(data) - args.max_samples) / len(data), random_state=args.seed, stratify=data["Label"])
    if data["Label"].nunique() < 2:
        reason = "Skipped: fewer than 2 classes available for this scope."
        _write_skipped_run(out_dir, reason)
        return RunResult(
            model_name,
            input_type,
            column,
            str(getattr(args, "scope_name", "union")),
            str(getattr(args, "scope_day", "all_weekdays")),
            str(getattr(args, "imbalance_config", "default")),
            bool(getattr(args, "weighted_sampler", False)),
            bool(getattr(args, "class_weighted_loss", False)),
            str(getattr(args, "split_method", "random")),
            float(getattr(args, "train_fraction", 1.0)),
            str(getattr(args, "train_sample_mode", "random")),
            float("nan"),
            float("nan"),
            str(out_dir),
            "skipped",
            "skipped",
        )

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(data["Label"].to_numpy())
    idx_train, idx_val, idx_test = split_indices(y, data["Time"] if "Time" in data.columns else None, args, groups=_session_groups(data))
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    if len(np.unique(y_train)) < 2:
        reason = "Skipped: sequence train split contains fewer than 2 classes for this scope."
        _write_skipped_run(out_dir, reason)
        return RunResult(
            model_name,
            input_type,
            column,
            str(getattr(args, "scope_name", "union")),
            str(getattr(args, "scope_day", "all_weekdays")),
            str(getattr(args, "imbalance_config", "default")),
            bool(getattr(args, "weighted_sampler", False)),
            bool(getattr(args, "class_weighted_loss", False)),
            str(getattr(args, "split_method", "random")),
            float(getattr(args, "train_fraction", 1.0)),
            str(getattr(args, "train_sample_mode", "random")),
            float("nan"),
            float("nan"),
            str(out_dir),
            "skipped",
            "skipped",
        )
    if args.sentence_seq_encoding == "structured":
        required_cols = {"Size", "Gap [ms]", "Directions"}
        missing = sorted(required_cols.difference(set(data.columns)))
        if missing:
            raise ValueError(
                f"Structured sentence encoding requires columns {required_cols}, missing: {missing}. "
                "Re-run preprocessing to regenerate sentence parquet files."
            )
        encoder_params = {
            "size_bins": args.sentence_token_size_bins,
            "gap_bins": args.sentence_token_gap_bins,
            "delta_bins": args.sentence_token_delta_bins,
            "per_dir_gap_bins": args.sentence_token_per_dir_bins,
            "vocab_size": args.sentence_token_vocab_size,
            "burst_len_bins": args.sentence_token_burst_len_bins,
            "binning_mode": str(getattr(args, "structured_token_binning_mode", "quantile")),
            "use_relative_grammar": bool(getattr(args, "structured_token_use_relative_grammar", False)),
            "use_dual_stream_tokens": bool(getattr(args, "structured_token_use_dual_stream", False)),
            "seed": int(args.seed),
        }
        # Token ids depend only on the encoder settings and the exact split rows, so runs that differ only in the
        # model, imbalance handling or truncation (e.g. LSTM vs Transformer, imbalance ablation) reuse them.
        key_hash = hashlib.sha1(json.dumps(encoder_params, sort_keys=True).encode("utf-8"))
        for part in (idx_train, idx_val, idx_test):
            key_hash.update(np.ascontiguousarray(part, dtype=np.int64).tobytes())
        key_hash.update(f"{len(data)}-{_source_fingerprint('sentences')}".encode("utf-8"))
        cache_path = FEATURE_CACHE_DIR / f"structured_tokens_{key_hash.hexdigest()[:16]}.joblib"
        cached = None
        if args.max_samples is None and cache_path.exists():
            try:
                cached = joblib.load(cache_path)
                print(f"[CACHE] structured tokens loaded: {cache_path.name}", flush=True)
            except Exception as exc:
                print(f"[WARN] Ignoring unreadable token cache {cache_path.name} ({type(exc).__name__}: {exc})")
        if cached is not None:
            encoder = cached["encoder"]
            train_ids, val_ids, test_ids = cached["train_ids"], cached["val_ids"], cached["test_ids"]
        else:
            t_tok = time.perf_counter()
            encoder = StructuredSentenceEncoder(**encoder_params).fit(data.iloc[idx_train])
            train_tokens = parallel_rows(_tokens_chunk, data.iloc[idx_train][TRIPLET_COLUMNS], encoder)
            val_tokens = parallel_rows(_tokens_chunk, data.iloc[idx_val][TRIPLET_COLUMNS], encoder)
            test_tokens = parallel_rows(_tokens_chunk, data.iloc[idx_test][TRIPLET_COLUMNS], encoder)
            encoder.fit_vocab(train_tokens)
            train_ids = encoder.transform_to_ids(train_tokens)
            val_ids = encoder.transform_to_ids(val_tokens)
            test_ids = encoder.transform_to_ids(test_tokens)
            del train_tokens, val_tokens, test_tokens
            if args.max_samples is None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(f".tmp{os.getpid()}")
                joblib.dump({"encoder": encoder, "train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids}, tmp, compress=3)
                tmp.replace(cache_path)
            print(f"[CACHE] structured tokens computed in {time.perf_counter() - t_tok:.0f}s", flush=True)

        preproc_dir = out_dir / "preprocessing"
        preproc_dir.mkdir(parents=True, exist_ok=True)
        with (preproc_dir / "structured_sentence_encoder.json").open("w", encoding="utf-8") as f:
            json.dump(encoder.metadata(), f, indent=2)

        random_window_train = args.truncation_strategy == "random_window"
        train_ds = SentenceTokenSequenceDataset(train_ids, y_train, args.input_len, args.truncation_strategy, random_window=random_window_train)
        val_ds = SentenceTokenSequenceDataset(val_ids, y_val, args.input_len, args.truncation_strategy, random_window=False)
        test_ds = SentenceTokenSequenceDataset(test_ids, y_test, args.input_len, args.truncation_strategy, random_window=False)
        args.vocab_size = len(encoder.token_to_id_)
        args.token_id_to_symbol_map = dict(encoder.id_to_token_)
    else:
        X = data[column].reset_index(drop=True)
        train_ds = SentenceByteSequenceDataset(X.iloc[idx_train], y_train, args.input_len, args.truncation_strategy)
        val_ds = SentenceByteSequenceDataset(X.iloc[idx_val], y_val, args.input_len, args.truncation_strategy)
        test_ds = SentenceByteSequenceDataset(X.iloc[idx_test], y_test, args.input_len, args.truncation_strategy)
        args.vocab_size = 257
        args.token_id_to_symbol_map = None

    test_meta = data.iloc[idx_test][[c for c in ["__day", "Time", "Sublabel"] if c in data.columns]].reset_index(drop=True).assign(__row=np.asarray(idx_test))
    return _train_sequence_common(model_name, input_type, column, label_encoder, train_ds, val_ds, test_ds, args, out_dir, test_meta=test_meta)


def train_sequence_timeseries(model_name: str, df: pd.DataFrame, variant: str, args: argparse.Namespace, out_dir: Path) -> RunResult:
    _write_preparing_status(
        out_dir,
        args,
        {
            "status": "running",
            "stage": "preparing_data",
            "model": model_name,
            "input_type": "timeseries",
            "variant": variant,
            "split_method": str(getattr(args, "split_method", "random")),
            "train_fraction": float(getattr(args, "train_fraction", 1.0)),
        },
    )
    data = df.copy()
    if args.max_samples is not None and args.max_samples < len(data):
        data, _ = robust_split(data, test_size=(len(data) - args.max_samples) / len(data), random_state=args.seed, stratify=data["Label"])
    if data["Label"].nunique() < 2:
        reason = "Skipped: fewer than 2 classes available for this scope."
        _write_skipped_run(out_dir, reason)
        return RunResult(
            model_name,
            "timeseries",
            variant,
            str(getattr(args, "scope_name", "union")),
            str(getattr(args, "scope_day", "all_weekdays")),
            str(getattr(args, "imbalance_config", "default")),
            bool(getattr(args, "weighted_sampler", False)),
            bool(getattr(args, "class_weighted_loss", False)),
            str(getattr(args, "split_method", "random")),
            float(getattr(args, "train_fraction", 1.0)),
            str(getattr(args, "train_sample_mode", "random")),
            float("nan"),
            float("nan"),
            str(out_dir),
            "skipped",
            "skipped",
        )

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(data["Label"].to_numpy())
    gap_col = data["ts_gap_ms"].to_numpy()
    size_col = data["ts_size"].to_numpy()
    dir_col = data["ts_dir"].to_numpy()

    def _lists(rows: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        # Parse only the rows a split uses (the capped training set is much smaller than the data).
        return (
            [parse_list_like(gap_col[i]) for i in rows],
            [parse_list_like(size_col[i]) for i in rows],
            [parse_list_like(dir_col[i]) for i in rows],
        )

    idx_train, idx_val, idx_test = split_indices(y, data["Time"] if "Time" in data.columns else None, args, groups=_session_groups(data))
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    if len(np.unique(y_train)) < 2:
        reason = "Skipped: sequence train split contains fewer than 2 classes for this scope."
        _write_skipped_run(out_dir, reason)
        return RunResult(
            model_name,
            "timeseries",
            variant,
            str(getattr(args, "scope_name", "union")),
            str(getattr(args, "scope_day", "all_weekdays")),
            str(getattr(args, "imbalance_config", "default")),
            bool(getattr(args, "weighted_sampler", False)),
            bool(getattr(args, "class_weighted_loss", False)),
            str(getattr(args, "split_method", "random")),
            float(getattr(args, "train_fraction", 1.0)),
            str(getattr(args, "train_sample_mode", "random")),
            float("nan"),
            float("nan"),
            str(out_dir),
            "skipped",
            "skipped",
        )

    tr_gap, tr_size, tr_dir = _lists(idx_train)
    norm_stats = compute_norm_stats(tr_gap, tr_size)
    train_ds = TimeSeriesSequenceDataset(tr_gap, tr_size, tr_dir, y_train, args.input_len, norm_stats)
    val_ds = TimeSeriesSequenceDataset(*_lists(idx_val), y_val, args.input_len, norm_stats)
    test_ds = TimeSeriesSequenceDataset(*_lists(idx_test), y_test, args.input_len, norm_stats)
    test_meta = data.iloc[idx_test][[c for c in ["__day", "Time", "Sublabel"] if c in data.columns]].reset_index(drop=True).assign(__row=np.asarray(idx_test))
    return _train_sequence_common(model_name, "timeseries", variant, label_encoder, train_ds, val_ds, test_ds, args, out_dir, test_meta=test_meta)


def _build_model(model_name: str, input_type: str, n_classes: int, args: argparse.Namespace) -> nn.Module:
    if model_name == "lstm" and input_type in {"sentence", "structured"}:
        return SentenceLSTM(hidden_size=args.hidden_size, n_classes=n_classes, emb_dim=args.embedding_dim, vocab_size=int(getattr(args, "vocab_size", 257)))
    if model_name == "lstm" and input_type == "timeseries":
        return TimeSeriesLSTM(hidden_size=args.hidden_size, n_classes=n_classes)
    if model_name == "transformer" and input_type in {"sentence", "structured"}:
        return SentenceTransformer(
            n_classes=n_classes,
            input_len=args.input_len,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.transformer_layers,
            vocab_size=int(getattr(args, "vocab_size", 257)),
        )
    if model_name == "transformer" and input_type == "timeseries":
        return TimeSeriesTransformer(n_classes=n_classes, input_len=args.input_len, d_model=args.d_model, nhead=args.nhead, num_layers=args.transformer_layers)
    raise ValueError(f"Unsupported model/input combo: {model_name}/{input_type}")


def _run_sequence_xai(
    *,
    model: nn.Module,
    model_name: str,
    input_type: str,
    train_ds: Dataset,
    test_ds: Dataset,
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    class_labels: list[str],
) -> tuple[str, str]:
    token_map = getattr(args, "token_id_to_symbol_map", None)
    shap_status = "not_run"
    if args.run_shap:
        try:
            if input_type == "timeseries":
                _run_timeseries_deep_shap(
                    model=model,
                    train_ds=train_ds,
                    test_ds=test_ds,
                    out_dir=out_dir,
                    device=device,
                    max_background=args.shap_background_samples,
                    max_samples=args.shap_samples,
                    class_labels=class_labels,
                )
            else:
                _run_sentence_deep_shap(
                    model=model,
                    model_name=model_name,
                    train_ds=train_ds,
                    test_ds=test_ds,
                    out_dir=out_dir,
                    device=device,
                    max_background=args.shap_background_samples,
                    max_samples=args.shap_samples,
                    token_id_map=token_map,
                    class_labels=class_labels,
                )
            shap_status = "success"
        except Exception as exc:
            _write_shap_manifest(
                out_dir,
                {
                    "status": "error",
                    "applicable": True,
                    "method": "GradientExplainer",
                    "model_family": f"{model_name}_{input_type}",
                    "reason": f"{type(exc).__name__}: {exc}",
                },
            )
            shap_status = "error"

    xai_status = "not_run"
    if args.run_explainability:
        methods: list[str] = []
        errors: list[str] = []
        if input_type == "timeseries":
            steps = [
                ("gradient_channel_importance", lambda: _run_timeseries_gradient_importance(
                    model=model, test_ds=test_ds, out_dir=out_dir, device=device, max_samples=args.explainability_samples)),
                ("occlusion_channel_importance", lambda: _run_timeseries_occlusion_importance(
                    model=model, test_ds=test_ds, out_dir=out_dir, device=device, max_samples=args.explainability_samples)),
            ]
        else:
            steps = [
                ("occlusion_token_importance", lambda: _run_token_occlusion_importance(
                    model=model, test_ds=test_ds, out_dir=out_dir, device=device,
                    max_samples=args.explainability_samples, token_id_map=token_map)),
            ]
            if bool(getattr(args, "run_counterfactual", False)):
                steps.append(("counterfactual_token_editing", lambda: _run_sentence_counterfactual_edits(
                    model=model, test_ds=test_ds, out_dir=out_dir, device=device,
                    max_samples=int(getattr(args, "counterfactual_samples", 64)))))
        for name, fn in steps:
            try:
                fn()
                methods.append(name)
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        xai_status = "success" if methods and not errors else ("partial" if methods else "error")
        _write_explainability_manifest(
            out_dir,
            {
                "status": xai_status,
                "applicable": True,
                "methods": methods,
                "errors": errors,
                "model_family": f"{model_name}_{input_type}",
                "samples_explained": int(min(args.explainability_samples, len(test_ds))),
                "sampling": "class_stratified",
            },
        )
    return shap_status, xai_status


def _train_sequence_common(
    model_name: str,
    input_type: str,
    variant: str,
    label_encoder: LabelEncoder,
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    args: argparse.Namespace,
    out_dir: Path,
    test_meta: pd.DataFrame | None = None,
) -> RunResult:
    run_t0 = time.perf_counter()
    if args.force_cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.gpu_id}")
    model = _build_model(model_name, input_type, n_classes=len(label_encoder.classes_), args=args).to(device)

    if bool(getattr(args, "explain_only", False)):
        print(f"[XAI-BACKFILL] {model_name}/{input_type}/{slugify(variant)} -> {out_dir}", flush=True)
        try:
            ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
        except TypeError:
            ckpt = torch.load(out_dir / "best.pt", map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        shap_status, xai_status = _run_sequence_xai(
            model=model,
            model_name=model_name,
            input_type=input_type,
            train_ds=train_ds,
            test_ds=test_ds,
            args=args,
            out_dir=out_dir,
            device=device,
            class_labels=[str(x) for x in label_encoder.classes_.tolist()],
        )
        updates: dict[str, Any] = {}
        if args.run_shap:
            updates["shap_status"] = shap_status
        if args.run_explainability:
            updates["explainability_status"] = xai_status
        _merge_run_status(out_dir, updates)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return _result_from_existing(out_dir, args, model_name, input_type, variant)

    y_train = np.array([int(train_ds[i][1]) for i in range(len(train_ds))], dtype=np.int64)
    sampler = build_sampler(y_train) if args.weighted_sampler else None
    pin_memory = device.type == "cuda"
    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    train_gen = torch.Generator()
    train_gen.manual_seed(int(args.seed) + 11)
    eval_gen = torch.Generator()
    eval_gen.manual_seed(int(args.seed) + 23)
    train_loader = DataLoader(
        train_ds,
        shuffle=sampler is None,
        sampler=sampler,
        worker_init_fn=_seed_worker,
        generator=train_gen,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        worker_init_fn=_seed_worker,
        generator=eval_gen,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        shuffle=False,
        worker_init_fn=_seed_worker,
        generator=eval_gen,
        **loader_kwargs,
    )

    class_weights = torch.tensor(1.0 / np.maximum(np.bincount(y_train), 1), dtype=torch.float32, device=device) if args.class_weighted_loss else None
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best_f1 = -1.0
    best_epoch = 0
    wait = 0
    history: list[dict[str, float]] = []

    _write_run_status(
        out_dir,
        {
            "status": "running",
            "stage": "initializing",
            "model": model_name,
            "input_type": input_type,
            "variant": variant,
            "device": str(device),
            "batch_size": int(args.batch_size),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "learning_rate": float(args.learning_rate),
            "weight_decay": float(args.weight_decay),
            "amp": bool(args.amp and device.type == "cuda"),
            "num_workers": int(args.num_workers),
            "prefetch_factor": int(args.prefetch_factor),
            "n_train": int(len(train_ds)),
            "n_val": int(len(val_ds)),
            "n_test": int(len(test_ds)),
        },
    )
    print(
        f"[RUN] {model_name}/{input_type}/{slugify(variant)} device={device} "
        f"bs={args.batch_size} epochs={args.epochs} patience={args.patience} "
        f"lr={args.learning_rate} wd={args.weight_decay} amp={bool(args.amp and device.type == 'cuda')} "
        f"workers={args.num_workers} prefetch={args.prefetch_factor} "
        f"samples(train/val/test)={len(train_ds)}/{len(val_ds)}/{len(test_ds)}"
    )

    for epoch in range(args.epochs):
        epoch_t0 = time.perf_counter()
        model.train()
        losses: list[float] = []
        for xb, yb in tqdm(train_loader, desc=f"{model_name}-{slugify(variant)} e{epoch+1}/{args.epochs}", leave=False):
            xb = xb.to(device, non_blocking=pin_memory)
            yb = yb.to(device, non_blocking=pin_memory)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", enabled=(args.amp and device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))

        val_truth, val_pred = _evaluate(model, val_loader, device)
        val_rep = classification_report(val_truth, val_pred, output_dict=True, zero_division=0)
        val_f1 = float(val_rep["macro avg"]["f1-score"])
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_macro_f1": val_f1})
        epoch_sec = float(time.perf_counter() - epoch_t0)
        train_loss = float(np.mean(losses))
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = int(epoch + 1)
            wait = 0
            torch.save({"model_state_dict": model.state_dict(), "labels": label_encoder.classes_.tolist()}, best_path)
        else:
            wait += 1
        gpu_alloc_mb, gpu_reserved_mb = _cuda_mem_snapshot_mb(device)
        print(
            f"[EPOCH] {model_name}/{input_type}/{slugify(variant)} "
            f"{epoch+1}/{args.epochs} train_loss={train_loss:.4f} val_macro_f1={val_f1:.4f} "
            f"best={best_f1:.4f}@{best_epoch} wait={wait}/{args.patience} "
            f"epoch_s={epoch_sec:.1f}"
            + (
                f" gpu_alloc_mb={gpu_alloc_mb:.0f} gpu_reserved_mb={gpu_reserved_mb:.0f}"
                if gpu_alloc_mb is not None and gpu_reserved_mb is not None
                else ""
            )
        )
        _write_run_status(
            out_dir,
            {
                "status": "running",
                "stage": "training",
                "model": model_name,
                "input_type": input_type,
                "variant": variant,
                "device": str(device),
                "epoch": int(epoch + 1),
                "epochs": int(args.epochs),
                "patience": int(args.patience),
                "wait": int(wait),
                "best_epoch": int(best_epoch),
                "best_val_macro_f1": float(best_f1),
                "last_train_loss": train_loss,
                "last_val_macro_f1": val_f1,
                "epoch_seconds": epoch_sec,
                "gpu_alloc_mb": gpu_alloc_mb,
                "gpu_reserved_mb": gpu_reserved_mb,
            },
        )
        if wait >= args.patience:
            print(
                f"[EARLY-STOP] {model_name}/{input_type}/{slugify(variant)} "
                f"at epoch={epoch+1} best_epoch={best_epoch} best_val_macro_f1={best_f1:.4f}"
            )
            break

    try:
        ckpt = torch.load(best_path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_truth, test_pred, test_probs, infer_ms_per_sample = _evaluate_with_probs(model, test_loader, device)
    all_labels = np.arange(len(label_encoder.classes_))
    report = classification_report(
        test_truth,
        test_pred,
        labels=all_labels,
        target_names=label_encoder.classes_.tolist(),
        output_dict=True,
        zero_division=0,
    )

    metrics_payload = {
        "history": history,
        "report": report,
        "labels": label_encoder.classes_.tolist(),
        "input_len": int(args.input_len),
        "vocab_size": int(getattr(args, "vocab_size", 257)),
        "inference_ms_per_sample": float(infer_ms_per_sample),
        "training_objective": str(getattr(args, "training_objective", "flat")),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    class_labels = [str(x) for x in label_encoder.classes_.tolist()]
    truth_labels = label_encoder.inverse_transform(test_truth)
    pred_labels = label_encoder.inverse_transform(test_pred)
    score_metrics = _write_predictions_with_probabilities(
        out_dir=out_dir,
        truth_idx=test_truth,
        pred_idx=test_pred,
        truth_labels=truth_labels.astype(str),
        pred_labels=pred_labels.astype(str),
        class_labels=class_labels,
        probs=test_probs,
        test_meta=test_meta,
    )
    score_metrics["inference_ms_per_sample"] = float(infer_ms_per_sample)
    score_metrics["input_len"] = int(args.input_len)
    score_metrics["vocab_size"] = int(getattr(args, "vocab_size", 257))
    with (out_dir / "score_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(score_metrics, f, indent=2)
    if not args.skip_robustness:
        _run_sequence_robustness(
            model=model,
            input_type=input_type,
            test_loader=test_loader,
            device=device,
            out_dir=out_dir,
            seed=args.seed,
        )
    shap_status, xai_status = _run_sequence_xai(
        model=model,
        model_name=model_name,
        input_type=input_type,
        train_ds=train_ds,
        test_ds=test_ds,
        args=args,
        out_dir=out_dir,
        device=device,
        class_labels=[str(x) for x in label_encoder.classes_.tolist()],
    )

    total_sec = float(time.perf_counter() - run_t0)
    _write_run_status(
        out_dir,
        {
            "status": "completed",
            "model": model_name,
            "input_type": input_type,
            "variant": variant,
            **_run_meta(args),
            "device": str(device),
            "epochs_configured": int(args.epochs),
            "epochs_ran": int(len(history)),
            "best_epoch": int(best_epoch),
            "best_val_macro_f1": float(best_f1),
            "val_macro_f1": float(best_f1),
            "n_train": int(len(train_ds)),
            "test_macro_f1": float(report["macro avg"]["f1-score"]),
            "test_accuracy": float(report["accuracy"]),
            "inference_ms_per_sample": float(infer_ms_per_sample),
            "runtime_seconds": total_sec,
            "shap_status": shap_status,
            "explainability_status": xai_status,
        },
    )

    result = RunResult(
        model_name,
        input_type,
        variant,
        str(getattr(args, "scope_name", "union")),
        str(getattr(args, "scope_day", "all_weekdays")),
        str(getattr(args, "imbalance_config", "default")),
        bool(getattr(args, "weighted_sampler", False)),
        bool(getattr(args, "class_weighted_loss", False)),
        str(getattr(args, "split_method", "random")),
        float(getattr(args, "train_fraction", 1.0)),
        str(getattr(args, "train_sample_mode", "random")),
        float(report["macro avg"]["f1-score"]),
        float(report["accuracy"]),
        str(out_dir),
        shap_status,
        xai_status,
        str(getattr(args, "sentence_seq_encoding", "")),
        str(getattr(args, "truncation_strategy", "")),
        str(getattr(args, "structured_token_scheme", "")),
        str(getattr(args, "open_set_holdout_label", "")),
        str(getattr(args, "training_objective", "flat")),
    )
    del model, train_loader, val_loader, test_loader, optimizer, scaler, criterion, class_weights
    del y_train, test_truth, test_pred, test_probs, truth_labels, pred_labels
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _evaluate_with_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    truth, pred, probs = [], [], []
    t0 = time.perf_counter()
    pin_memory = device.type == "cuda"
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=pin_memory)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(xb)
                p = torch.argmax(logits, dim=1)
                prob = torch.softmax(logits, dim=1)
            pred.extend(p.cpu().numpy().tolist())
            probs.append(prob.cpu().numpy())
            truth.extend(yb.numpy().tolist())
    probs_arr = np.concatenate(probs, axis=0) if probs else np.zeros((0, 0), dtype=np.float64)
    elapsed = max(0.0, time.perf_counter() - t0)
    ms_per_sample = (elapsed * 1000.0 / len(truth)) if truth else 0.0
    return np.array(truth, dtype=np.int64), np.array(pred, dtype=np.int64), probs_arr, float(ms_per_sample)


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    truth, pred, _, _ = _evaluate_with_probs(model, loader, device)
    return truth, pred


def _run_sequence_robustness(
    *,
    model: nn.Module,
    input_type: str,
    test_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    model.eval()
    pin_memory = device.type == "cuda"
    rows: list[dict[str, float | str]] = []

    scenarios: list[tuple[str, list[float]]] = []
    if input_type == "timeseries":
        scenarios = [("time_jitter", [0.02, 0.05, 0.10]), ("size_quantization", [0.02, 0.05, 0.10]), ("dir_flip", [0.02, 0.05, 0.10])]
    elif input_type == "sentence":
        scenarios = [("token_drop", [0.02, 0.05, 0.10]), ("token_swap", [0.02, 0.05, 0.10])]

    def _predict_for_scenario(scenario: str | None, strength: float) -> tuple[np.ndarray, np.ndarray]:
        truth_local: list[int] = []
        pred_local: list[int] = []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device, non_blocking=pin_memory)
                xb_mod = xb.clone()
                if scenario is not None:
                    if input_type == "timeseries":
                        if scenario == "time_jitter":
                            noise = torch.normal(mean=0.0, std=float(strength), size=xb_mod[:, :, 0].shape, device=xb_mod.device)
                            xb_mod[:, :, 0] = xb_mod[:, :, 0] + noise
                        elif scenario == "size_quantization":
                            step = max(1e-3, float(strength) * 0.5)
                            xb_mod[:, :, 1] = torch.round(xb_mod[:, :, 1] / step) * step
                        elif scenario == "dir_flip":
                            flip_mask_np = rng.random(size=xb_mod[:, :, 2].shape) < float(strength)
                            flip_mask = torch.from_numpy(flip_mask_np).to(xb_mod.device)
                            xb_mod[:, :, 2] = torch.where(flip_mask, -xb_mod[:, :, 2], xb_mod[:, :, 2])
                    else:
                        pad_mask = xb_mod.ne(0)
                        if scenario == "token_drop":
                            drop_np = rng.random(size=xb_mod.shape) < float(strength)
                            drop_mask = torch.from_numpy(drop_np).to(xb_mod.device) & pad_mask
                            xb_mod = torch.where(drop_mask, torch.zeros_like(xb_mod), xb_mod)
                        elif scenario == "token_swap":
                            swap_np = rng.random(size=xb_mod.shape) < float(strength)
                            swap_mask = torch.from_numpy(swap_np).to(xb_mod.device) & pad_mask
                            rolled = torch.roll(xb_mod, shifts=1, dims=1)
                            xb_mod = torch.where(swap_mask, rolled, xb_mod)
                with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                    logits = model(xb_mod)
                p = torch.argmax(logits, dim=1).cpu().numpy().tolist()
                pred_local.extend(p)
                truth_local.extend(yb.numpy().tolist())
        return np.asarray(truth_local, dtype=np.int64), np.asarray(pred_local, dtype=np.int64)

    clean_truth, clean_pred = _predict_for_scenario(None, 0.0)
    clean_rep = classification_report(clean_truth, clean_pred, output_dict=True, zero_division=0)
    rows.append(
        {
            "scenario": "clean",
            "strength": 0.0,
            "macro_f1": float(clean_rep["macro avg"]["f1-score"]),
            "accuracy": float(clean_rep["accuracy"]),
        }
    )

    for scenario, strengths in scenarios:
        for strength in strengths:
            adv_truth, adv_pred = _predict_for_scenario(scenario, strength)
            rep = classification_report(adv_truth, adv_pred, output_dict=True, zero_division=0)
            rows.append(
                {
                    "scenario": scenario,
                    "strength": float(strength),
                    "macro_f1": float(rep["macro avg"]["f1-score"]),
                    "accuracy": float(rep["accuracy"]),
                }
            )
    with (out_dir / "robustness.json").open("w", encoding="utf-8") as f:
        json.dump({"status": "success", "rows": rows}, f, indent=2)


def _expand_requested_models(raw_models: list[str]) -> list[str]:
    expanded: list[str] = []
    for model_name in raw_models:
        if model_name == "baseline":
            expanded.extend(["logreg", "lightgbm"])
        else:
            expanded.append(model_name)
    seen: set[str] = set()
    ordered: list[str] = []
    for model_name in expanded:
        if model_name not in seen:
            ordered.append(model_name)
            seen.add(model_name)
    return ordered


def _expand_data_scopes(mode: str) -> list[str]:
    normalized = mode.strip().lower()
    if normalized == "both":
        print("[WARN] --data-scopes=both is deprecated in this pipeline profile; using union only.")
        return ["union"]
    if normalized in {"union", "per_day"}:
        return [normalized]
    raise ValueError(f"Unsupported data scope mode: {mode}")


def _iter_scope_frames(df: pd.DataFrame, scopes: list[str]) -> list[tuple[str, str, pd.DataFrame]]:
    out: list[tuple[str, str, pd.DataFrame]] = []
    if "union" in scopes:
        out.append(("union", "all_weekdays", df.copy()))
    if "per_day" in scopes:
        if "__day" not in df.columns:
            raise KeyError("Expected __day column for per_day scope.")
        for day in CIC_DAYS:
            part = df[df["__day"] == day].copy()
            if len(part) == 0:
                continue
            out.append(("per_day", day, part))
    return out


# Imbalance settings of the deep models, named by their flags (weighted_sampler, class_weighted_loss). The class-weighted
# loss keeps the historical name "default" (run directories without an imbalance segment).
IMBALANCE_NAMES: dict[tuple[bool, bool], str] = {
    (False, True): "default",
    (False, False): "imbal_none",
    (True, False): "imbal_sampler_only",
    (True, True): "imbal_both",
}


def _imbalance_configs(model_name: str, args: argparse.Namespace) -> list[tuple[str, bool, bool]]:
    if model_name in TABULAR_MODELS:
        # Tabular estimators always use class_weight="balanced"; there is no sampler.
        return [("default", False, True)]
    flags = (bool(args.weighted_sampler), bool(args.class_weighted_loss))
    base = [(IMBALANCE_NAMES[flags], flags[0], flags[1])]
    if model_name != "lstm" or not args.run_imbalance_ablation:
        return base
    return base + [(name, f[0], f[1]) for f, name in IMBALANCE_NAMES.items() if f != flags]


def _split_configs(args: argparse.Namespace) -> list[tuple[str, float]]:
    methods = [m.strip() for m in args.split_methods.split(",") if m.strip()]
    valid_methods = {"random", "time"}
    for method in methods:
        if method not in valid_methods:
            raise ValueError(f"Unsupported split method: {method}. Supported: {sorted(valid_methods)}")
    fractions = [float(x.strip()) for x in args.train_fractions.split(",") if x.strip()]
    for frac in fractions:
        if frac <= 0.0 or frac > 1.0:
            raise ValueError(f"Invalid train fraction {frac}; expected 0 < fraction <= 1.")
    pairs: list[tuple[str, float]] = []
    seen: set[tuple[str, float]] = set()
    for method in methods:
        for frac in fractions:
            key = (method, float(frac))
            if key not in seen:
                pairs.append(key)
                seen.add(key)
    return pairs


def _sentence_truncation_strategies(args: argparse.Namespace, model_name: str, input_type: str) -> list[str]:
    if input_type not in {"sentence", "structured"} or model_name not in DEEP_MODELS:
        return [""]
    if not getattr(args, "run_truncation_ablation", False):
        return [str(getattr(args, "truncation_strategy", "tail"))]
    raw = [x.strip() for x in str(args.sentence_truncation_strategies).split(",") if x.strip()]
    valid = {"tail", "head", "middle", "random_window"}
    out: list[str] = []
    for name in raw:
        if name not in valid:
            raise ValueError(f"Unsupported truncation strategy: {name}. Supported: {sorted(valid)}")
        if name not in out:
            out.append(name)
    if not out:
        out = ["tail"]
    return out


def _structured_token_scheme_configs(args: argparse.Namespace, model_name: str, input_type: str) -> list[tuple[str, dict[str, Any]]]:
    if input_type != "structured":
        return [("", {})]
    if model_name not in DEEP_MODELS:
        names = ["full"]  # tabular baselines: reference scheme only
    elif not getattr(args, "run_structured_token_ablation", False):
        name = str(getattr(args, "structured_token_scheme", "full"))
        names = [name]
    else:
        names = [x.strip() for x in str(getattr(args, "structured_token_schemes", "base,relative,dual,relative_dual,full")).split(",") if x.strip()]

    valid: dict[str, dict[str, Any]] = {
        "base": {"binning_mode": "quantile", "use_relative_grammar": False, "use_dual_stream_tokens": False},
        "relative": {"binning_mode": "quantile", "use_relative_grammar": True, "use_dual_stream_tokens": False},
        "dual": {"binning_mode": "quantile", "use_relative_grammar": False, "use_dual_stream_tokens": True},
        "relative_dual": {"binning_mode": "quantile", "use_relative_grammar": True, "use_dual_stream_tokens": True},
        "full": {"binning_mode": "kmeans", "use_relative_grammar": True, "use_dual_stream_tokens": True},
    }
    out: list[tuple[str, dict[str, Any]]] = []
    for n in names:
        if n not in valid:
            raise ValueError(f"Unsupported structured token scheme: {n}. Supported: {sorted(valid)}")
        if n not in [x[0] for x in out]:
            out.append((n, valid[n]))
    if not out:
        out.append(("full", valid["full"]))
    return out


def _training_objective_configs(model_name: str, args: argparse.Namespace) -> list[str]:
    if model_name not in {"logreg", "lightgbm"}:
        return ["flat"]
    if bool(getattr(args, "run_hierarchical_ablation", False)):
        return ["flat", "hierarchical"]
    return [str(getattr(args, "training_objective", "flat"))]


def build_run_dir(
    out_root: Path,
    *,
    model_name: str,
    input_type: str,
    scope_name: str,
    scope_day: str,
    variant: str,
    scheme_name: str,
    truncation_strategy: str,
    imbalance_config: str,
    training_objective: str,
    split_method: str,
    train_fraction: float,
    train_sample_mode: str,
    open_set_holdout_label: str | None,
    train_cap_per_class: int = 0,
    seed: int = DEFAULT_SEED,
) -> Path | None:
    """Canonical run directory layout (shared with the budget estimator and migration tooling)."""
    trunc_slug_map = {"tail": "tail", "head": "head", "middle": "mid", "random_window": "randwin"}
    is_deep = model_name in DEEP_MODELS
    run_dir = out_root / model_name / input_type / slugify(scope_name) / slugify(scope_day) / slugify(variant)
    if input_type == "structured":
        run_dir = run_dir / slugify(f"sch-{scheme_name}")
    if truncation_strategy:
        run_dir = run_dir / slugify(f"trunc-{trunc_slug_map.get(truncation_strategy, truncation_strategy)}")
    if imbalance_config != "default":
        run_dir = run_dir / slugify(imbalance_config)
    if not is_deep:
        run_dir = run_dir / slugify(f"obj-{training_objective}")
    sample_slug = {"random": "r", "temporal_head": "h", "temporal_strided": "s"}.get(train_sample_mode, "r")
    cap_slug = f"-cap{int(train_cap_per_class)}" if train_cap_per_class else ""
    # "sp-tc": chronological split per (day, sub-label); "sp-t" was the former single global time cut (archived).
    run_dir = run_dir / {"random": "sp-r", "time": "sp-tc"}[split_method] / slugify(f"tf-{train_fraction:.3f}-{sample_slug}{cap_slug}")
    if open_set_holdout_label:
        if is_deep:
            return None  # open-set holdout is only implemented for tabular models
        run_dir = run_dir / slugify(f"os-{open_set_holdout_label}")
    if int(seed) != DEFAULT_SEED:
        run_dir = run_dir / f"seed-{int(seed)}"
    return run_dir


def _clone_args_with_overrides(args: argparse.Namespace, **overrides: Any) -> argparse.Namespace:
    payload = vars(args).copy()
    payload.update(overrides)
    return argparse.Namespace(**payload)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and export artifacts for tabular baselines + LSTM/Transformer over selected input variants."
    )
    parser.add_argument(
        "--models",
        default="logreg,lightgbm,lstm,transformer",
        help="Comma-separated: baseline(alias for logreg+lightgbm),logreg,lightgbm,lstm,transformer",
    )
    parser.add_argument(
        "--inputs",
        default="sentence,structured,timeseries",
        help=(
            "Comma-separated input representations: sentence (flow2sentence transcription text; tabular n-gram/statistics "
            "features or byte tokens for deep models), structured (structured packet tokens; deep models only), "
            "timeseries (raw gap/size/direction sequences)."
        ),
    )
    parser.add_argument(
        "--data-scopes",
        default="union",
        help="union (default) or per_day. 'both' is deprecated and currently resolves to union only.",
    )
    parser.add_argument("--sentence-variants", default="all", help="Comma-separated sentence columns or 'all'.")
    parser.add_argument("--output-root", default=str(Path(__file__).resolve().parents[1] / "data" / "models" / "experiments" / "fast"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--split-methods", default="random", help="Comma-separated split methods: random,time.")
    parser.add_argument("--train-fractions", default="1.0", help="Comma-separated train fractions (0,1], e.g. 1.0,0.5,0.25.")
    parser.add_argument(
        "--train-cap-per-class",
        type=int,
        default=0,
        help="Keep at most N training flows per class (0 = no cap). Validation and test splits are never capped.",
    )
    parser.add_argument(
        "--train-sample-mode",
        default="random",
        help="Train subsampling mode for fractions <1.0: random,temporal_head,temporal_strided.",
    )
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        help="Enable deterministic execution where possible for reproducibility.",
    )
    parser.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        help="Disable deterministic execution (potentially faster, less reproducible).",
    )
    parser.set_defaults(deterministic=True)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--no-xai-backfill",
        action="store_true",
        help=(
            "With --skip-existing, retrain completed runs that only lack requested SHAP/XAI artifacts instead of "
            "adding the explanations from the persisted model."
        ),
    )
    parser.add_argument(
        "--summary-from-existing",
        action="store_true",
        help="When --skip-existing is enabled, include completed skipped runs in summary.csv by loading existing artifacts.",
    )
    parser.add_argument(
        "--open-set-holdout-label",
        default="",
        help="Optional label to hold out from training (tabular open-set protocol). Held-out label is treated as unknown during test.",
    )
    parser.add_argument(
        "--run-cross-day-pairwise",
        action="store_true",
        help="Deprecated: per-day pairwise transfer evaluation. The default pipeline profile uses class/subclass transfer diagnostics on union scope.",
    )
    parser.add_argument(
        "--training-objective",
        default="flat",
        help="Tabular training objective: flat or hierarchical.",
    )
    parser.add_argument(
        "--run-hierarchical-ablation",
        action="store_true",
        help="For tabular models, run both flat and hierarchical objectives.",
    )
    parser.add_argument("--run-shap", action="store_true", help="Run SHAP explainability for applicable runs.")
    parser.add_argument("--shap-samples", type=int, default=512, help="Max number of test samples used for SHAP.")
    parser.add_argument("--shap-background-samples", type=int, default=256, help="Max background samples for deep SHAP.")
    parser.add_argument("--shap-top-k", type=int, default=20, help="Top features to keep in SHAP summary outputs.")
    parser.add_argument("--run-explainability", action="store_true", help="Run additional explainability methods (permutation, gradients, occlusion).")
    parser.add_argument("--explainability-samples", type=int, default=256, help="Max test samples for additional explainability methods.")
    parser.add_argument("--run-counterfactual", action="store_true", help="Run counterfactual token-edit analysis for sentence sequence models.")
    parser.add_argument("--counterfactual-samples", type=int, default=64, help="Max sentence test samples for counterfactual token edits.")
    parser.add_argument("--skip-robustness", action="store_true", help="Skip bounded perturbation robustness checks.")
    parser.add_argument("--cv-folds", type=int, default=1, help="Optional CV folds for tabular baseline model selection (>=2 enables CV).")
    parser.add_argument(
        "--random-search-trials",
        type=int,
        default=1,
        help="Optional random-search trials for tabular baseline hyperparameters (>1 enables search).",
    )

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument(
        "--sentence-seq-encoding",
        default=None,
        help="Deprecated: the deep encoding is now implied by the input (sentence=byte tokens, structured=structured tokens).",
    )
    parser.add_argument("--truncation-strategy", default="tail", help="Sequence truncation: tail,head,middle,random_window.")
    parser.add_argument(
        "--run-truncation-ablation",
        action="store_true",
        help="For deep sentence models, execute all truncation strategies from --sentence-truncation-strategies.",
    )
    parser.add_argument(
        "--sentence-truncation-strategies",
        default="tail,head,middle,random_window",
        help="Comma-separated truncation strategies for ablation.",
    )
    parser.add_argument("--sentence-token-size-bins", type=int, default=24)
    parser.add_argument("--sentence-token-gap-bins", type=int, default=24)
    parser.add_argument("--sentence-token-delta-bins", type=int, default=16)
    parser.add_argument("--sentence-token-per-dir-bins", type=int, default=16)
    parser.add_argument("--sentence-token-burst-len-bins", type=int, default=8)
    parser.add_argument("--sentence-token-vocab-size", type=int, default=4096)
    parser.add_argument(
        "--structured-token-scheme",
        default="full",
        help="Structured token scheme: base,relative,dual,relative_dual,full.",
    )
    parser.add_argument(
        "--run-structured-token-ablation",
        action="store_true",
        help="For structured sentence encoding, run all schemes from --structured-token-schemes.",
    )
    parser.add_argument(
        "--structured-token-schemes",
        default="base,relative,dual,relative_dual,full",
        help="Comma-separated structured token schemes for ablation.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument(
        "--run-imbalance-ablation",
        action="store_true",
        help="For LSTM runs, execute imbalance ablations (none/sampler/loss/both) in addition to default settings.",
    )
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA device index to use when GPU is available.")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision (AMP) for sequence models on GPU.")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers for sequence models.")
    parser.add_argument("--prefetch-factor", type=int, default=4, help="DataLoader prefetch factor (workers > 0).")

    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)

    parser.add_argument("--sent-top-k-symbols", type=int, default=32, help="Top per-symbol frequency features for sentence tabular baselines.")
    parser.add_argument("--sent-top-k-bigrams", type=int, default=32, help="Top per-bigram frequency features for sentence tabular baselines.")
    parser.add_argument("--logreg-c", type=float, default=1.0)
    parser.add_argument("--logreg-solver", default="lbfgs", help="Logistic regression solver (lbfgs or saga).")
    parser.add_argument("--logreg-max-iter", type=int, default=2000)
    parser.add_argument("--lgbm-n-estimators", type=int, default=300)
    parser.add_argument("--lgbm-learning-rate", type=float, default=0.05)
    parser.add_argument("--lgbm-num-leaves", type=int, default=63)
    parser.add_argument("--lgbm-max-depth", type=int, default=-1)
    parser.add_argument("--lgbm-min-child-samples", type=int, default=20)
    parser.add_argument("--lgbm-subsample", type=float, default=0.9)
    parser.add_argument("--lgbm-colsample-bytree", type=float, default=0.9)
    args = parser.parse_args()
    if str(args.training_objective) not in {"flat", "hierarchical"}:
        raise ValueError("--training-objective must be 'flat' or 'hierarchical'.")
    if args.run_explainability:
        args.run_shap = True
    if args.cv_folds > 1 or args.random_search_trials > 1:
        print("[INFO] Tabular baseline CV/random-search enabled. Sequence models still use holdout + early stopping.")
    if args.run_imbalance_ablation:
        print("[INFO] LSTM imbalance ablation enabled: none/sampler-only/loss-only/both will be executed.")
    if args.run_truncation_ablation:
        print("[INFO] Deep sentence truncation ablation enabled.")
    if args.run_structured_token_ablation:
        print("[INFO] Structured token ablation enabled.")
    if args.open_set_holdout_label:
        print(f"[INFO] Open-set protocol enabled with holdout label: {args.open_set_holdout_label}")
        print("[INFO] Open-set holdout is currently applied to tabular models (logreg/lightgbm). Sequence models keep standard training.")
    if args.run_hierarchical_ablation:
        print("[INFO] Hierarchical objective ablation enabled for tabular models.")
    if args.run_explainability:
        args.run_counterfactual = True
    if args.sentence_seq_encoding:
        print(
            "[WARN] --sentence-seq-encoding is deprecated and ignored: deep 'sentence' runs use byte tokens of the "
            "transcription, 'structured' runs use structured packet tokens. Select them with --inputs."
        )
    args.vocab_size = 257

    seed_everything(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available() and not args.force_cpu:
        torch.cuda.set_device(args.gpu_id)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = bool(args.deterministic)
        torch.backends.cudnn.benchmark = not bool(args.deterministic)
        try:
            torch.use_deterministic_algorithms(bool(args.deterministic), warn_only=True)
        except Exception:
            pass
        torch.set_float32_matmul_precision("high")
        print(f"[INFO] CUDA available. Using gpu-id={args.gpu_id}. deterministic={bool(args.deterministic)}")
    else:
        print(f"[INFO] Using CPU execution for deep models. deterministic={bool(args.deterministic)}")

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    raw_models = [x.strip() for x in args.models.split(",") if x.strip()]
    requested_models = _expand_requested_models(raw_models)
    requested_inputs = [x.strip() for x in args.inputs.split(",") if x.strip()]
    summary: list[RunResult] = []

    t_load = time.perf_counter()
    print("[INFO] Loading sentence dataset...", flush=True)
    sentence_df, all_sentence_variants = load_sentence_data()
    print(f"[INFO] Loaded sentence dataset in {time.perf_counter() - t_load:.2f}s (rows={len(sentence_df)}).", flush=True)
    if args.sentence_variants == "all":
        sentence_variants = all_sentence_variants
    else:
        sentence_variants = [x.strip() for x in args.sentence_variants.split(",") if x.strip()]
    timeseries_df = None
    if "timeseries" in requested_inputs:
        t_ts = time.perf_counter()
        print("[INFO] Loading timeseries dataset...", flush=True)
        timeseries_df = load_timeseries_data()
        print(f"[INFO] Loaded timeseries dataset in {time.perf_counter() - t_ts:.2f}s (rows={len(timeseries_df)}).", flush=True)
    scope_modes = _expand_data_scopes(args.data_scopes)
    sentence_scopes = _iter_scope_frames(sentence_df, scope_modes)
    timeseries_scopes = _iter_scope_frames(timeseries_df, scope_modes) if timeseries_df is not None else []
    split_fraction_cfgs = _split_configs(args)

    xai_backfill = not bool(getattr(args, "no_xai_backfill", False))

    def _dispatch(run_dir: Path, run_args: argparse.Namespace, model_name: str, input_type: str, variant: str, train_fn: Any) -> None:
        state = _run_dir_state(run_dir, run_args, model_name, input_type) if args.skip_existing else "incomplete"
        if state == "complete":
            if bool(getattr(args, "summary_from_existing", False)):
                try:
                    summary.append(_result_from_existing(run_dir, run_args, model_name, input_type, variant))
                except RuntimeError:
                    pass
            return
        explain_only = state == "needs_xai" and xai_backfill
        run_args = _clone_args_with_overrides(run_args, explain_only=explain_only)
        res = train_fn(run_args, run_dir)
        try:
            res = _result_from_existing(run_dir, run_args, model_name, input_type, variant)
        except RuntimeError:
            pass
        summary.append(res)

    for model_name in requested_models:
        is_deep = model_name in DEEP_MODELS
        model_imbalance_cfgs = _imbalance_configs(model_name, args)
        for input_type in requested_inputs:
            if input_type not in {"sentence", "structured", "timeseries"}:
                raise ValueError(f"Unsupported input type: {input_type}")
            if input_type == "timeseries" and timeseries_df is None:
                continue
            scopes = timeseries_scopes if input_type == "timeseries" else sentence_scopes
            if input_type == "sentence":
                variants_for_input = sentence_variants
            elif input_type == "structured":
                variants_for_input = [STRUCTURED_VARIANT]
            else:
                variants_for_input = ["timeseries-gap_size_dir"]
            seq_encoding = {"sentence": "byte", "structured": "structured"}.get(input_type, "") if is_deep else ""
            for scope_name, scope_day, scope_df in scopes:
                for imb_name, weighted_sampler_flag, class_weighted_loss_flag in model_imbalance_cfgs:
                    for split_method, train_fraction in split_fraction_cfgs:
                        for training_objective in _training_objective_configs(model_name, args):
                            for variant in variants_for_input:
                                for truncation_strategy in _sentence_truncation_strategies(args, model_name, input_type):
                                    for scheme_name, scheme_cfg in _structured_token_scheme_configs(args, model_name, input_type):
                                        run_args = _clone_args_with_overrides(
                                            args,
                                            weighted_sampler=weighted_sampler_flag,
                                            class_weighted_loss=class_weighted_loss_flag,
                                            scope_name=scope_name,
                                            scope_day=scope_day,
                                            imbalance_config=imb_name,
                                            split_method=split_method,
                                            train_fraction=train_fraction,
                                            full_sentence_df=sentence_df,
                                            full_timeseries_df=timeseries_df,
                                            training_objective=training_objective,
                                            truncation_strategy=truncation_strategy,
                                            sentence_seq_encoding=seq_encoding,
                                            structured_token_scheme=scheme_name,
                                            structured_token_binning_mode=scheme_cfg.get("binning_mode", "quantile"),
                                            structured_token_use_relative_grammar=scheme_cfg.get("use_relative_grammar", False),
                                            structured_token_use_dual_stream=scheme_cfg.get("use_dual_stream_tokens", False),
                                        )
                                        run_dir = build_run_dir(
                                            out_root,
                                            model_name=model_name,
                                            input_type=input_type,
                                            scope_name=scope_name,
                                            scope_day=scope_day,
                                            variant=variant,
                                            scheme_name=scheme_name,
                                            truncation_strategy=truncation_strategy,
                                            imbalance_config=imb_name,
                                            training_objective=training_objective,
                                            split_method=split_method,
                                            train_fraction=train_fraction,
                                            train_sample_mode=args.train_sample_mode,
                                            open_set_holdout_label=args.open_set_holdout_label,
                                            train_cap_per_class=int(args.train_cap_per_class or 0),
                                            seed=int(args.seed),
                                        )
                                        if run_dir is None:
                                            continue
                                        print(
                                            f"=== {model_name} :: {input_type} :: {scope_name}/{scope_day} :: {imb_name} :: obj={training_objective} "
                                            f":: split={split_method} :: train_fraction={train_fraction:.3f} :: {variant}"
                                            + (f" :: scheme={scheme_name}" if scheme_name else "")
                                            + (f" :: trunc={truncation_strategy}" if truncation_strategy else "")
                                            + " ==="
                                        )
                                        if input_type == "timeseries":
                                            fn = train_baseline_timeseries if not is_deep else train_sequence_timeseries
                                        elif not is_deep:
                                            fn = train_baseline_sentence
                                        else:
                                            fn = train_sequence_sentence
                                        _dispatch(
                                            run_dir,
                                            run_args,
                                            model_name,
                                            input_type,
                                            variant,
                                            lambda ra, rd, _fn=fn, _df=scope_df, _v=variant: _fn(model_name, _df, _v, ra, rd),
                                        )

    summary_cols = [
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
    if summary:
        new_df = pd.DataFrame([{c: getattr(s, c) for c in summary_cols} for s in summary])
        summary_path = out_root / "summary.csv"
        # Several suite invocations share one output root; merge rows by run directory instead of overwriting.
        if summary_path.exists():
            try:
                old_df = pd.read_csv(summary_path, keep_default_na=False)
                old_df = old_df[~old_df["output_dir"].astype(str).isin(set(new_df["output_dir"].astype(str)))]
                old_df = old_df[old_df["output_dir"].astype(str).map(lambda d: Path(d).exists())]
                new_df = pd.concat([old_df, new_df], ignore_index=True)
            except Exception as exc:
                print(f"[WARN] Could not merge existing summary.csv ({type(exc).__name__}: {exc}); rewriting it.")
        summary_df = new_df.reindex(columns=summary_cols).sort_values(
            ["model", "input_type", "data_scope", "data_day", "imbalance_config", "split_method", "train_fraction", "structured_token_scheme", "training_objective", "truncation_strategy", "macro_f1"],
            ascending=[True, True, True, True, True, True, True, True, True, True, False],
        )
        tmp_summary = summary_path.with_suffix(f".tmp{os.getpid()}")
        summary_df.to_csv(tmp_summary, index=False)
        # Atomic replace so concurrent suite processes never see a half-written file; on Windows the target can be
        # briefly locked by a reader, hence the retry. (The launcher rebuilds summary.csv from artifacts anyway.)
        for attempt in range(10):
            try:
                tmp_summary.replace(summary_path)
                break
            except PermissionError:
                time.sleep(0.5 * (attempt + 1))
        else:
            print(f"[WARN] Could not replace {summary_path}; merged summary left at {tmp_summary}")
        print(summary_df.drop(columns=["output_dir"]).to_string(index=False))
        print(f"\nWrote: {summary_path} (rows={len(summary_df)})")
    else:
        print("No runs executed.")


if __name__ == "__main__":
    main()
