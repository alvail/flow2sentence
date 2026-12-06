"""Whole-ML runtime budget for the pipeline profiles (fast, full).

The planned run grid mirrors the suite invocations in ``run_full_pipeline.sh`` and uses the same run-directory
helper as ``run_model_suite.py``, so runs shared between invocations are counted once. Existing artifacts in the
profile's experiments root are inspected to report remaining work (train vs. explanation-only backfill).

Per-run times are calibrated from ``runtime_seconds`` of completed runs of the same model/input family (scaled by
training-set size). Families without measurements fall back to micro-benchmarks (deep: step time x steps at the full
epoch budget; tabular: sampled pilot run scaled by training size).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

import run_model_suite as rms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMES = "base,relative,dual,relative_dual,full"
DEFAULT_TRUNCATIONS = "tail,head,middle,random_window"
DEFAULT_SEED = 9


def _parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


# Deep imbalance handling selected in stage A (set from selected_imbalance.json in main; class-weighted loss before).
DEEP_IMBALANCE = "default"


def pipeline_invocations(profile: str, sel: dict[str, str], cap: int, extra_seeds: list[int]) -> list[dict[str, object]]:
    """Suite invocations of run_full_pipeline.sh (keep in sync with the launcher)."""
    if profile not in {"fast", "full"}:
        raise ValueError(f"Unsupported profile '{profile}'. Expected fast or full.")
    ref = {"split_methods": "random", "train_fractions": "1.0", "seed": DEFAULT_SEED, "cap": cap}

    def primaries(tag: str, **over: object) -> list[dict[str, object]]:
        base = dict(ref, **over)
        return [
            dict(base, name=f"{tag}_logreg_sentence", models="logreg", inputs="sentence", variants=[sel["logreg"]]),
            dict(base, name=f"{tag}_lightgbm_sentence", models="lightgbm", inputs="sentence", variants=[sel["lightgbm"]]),
            dict(base, name=f"{tag}_tabular_structured_timeseries", models="logreg,lightgbm", inputs="structured,timeseries"),
            dict(base, name=f"{tag}_lstm_sentence", models="lstm", inputs="sentence", variants=[sel["lstm"]]),
            dict(base, name=f"{tag}_transformer_sentence", models="transformer", inputs="sentence", variants=[sel["transformer"]]),
            dict(base, name=f"{tag}_deep_structured_timeseries", models="lstm,transformer", inputs="structured,timeseries"),
        ]

    inv: list[dict[str, object]] = [
        dict(ref, name="A_tabular_sentence", models="logreg,lightgbm", inputs="sentence", variants="all"),
        # imbalance ablation runs with the class-weighted loss as base config and covers all four settings
        dict(ref, name="A_imbalance", models="lstm", inputs="structured", run_imbalance_ablation=True, imbalance="default"),
        dict(ref, name="A_lstm_sentence", models="lstm", inputs="sentence", variants="all"),
    ]
    inv += primaries("B", xai=True)  # explanations are computed for the stage-B primary runs only
    inv.append(dict(ref, name="C_token_schemes", models="lstm", inputs="structured", run_structured_token_ablation=True))
    if profile == "full":
        inv.append(dict(ref, name="C_truncation", models="lstm", inputs="structured", run_truncation_ablation=True))
    for seed in extra_seeds:
        if profile == "full":
            inv += primaries(f"D_seed{seed}", seed=seed)
        else:
            inv.append(dict(ref, seed=seed, name=f"D_seed{seed}_lightgbm_sentence", models="lightgbm", inputs="sentence", variants=[sel["lightgbm"]]))
            inv.append(dict(ref, seed=seed, name=f"D_seed{seed}_lstm_structured", models="lstm", inputs="structured"))
    if profile == "full":
        inv += primaries("E_time", split_methods="time")
        inv += primaries("E_frac25", train_fractions="0.25")
        inv.append(dict(ref, cap=0, name="E_uncapped_lightgbm_sentence", models="lightgbm", inputs="sentence", variants=[sel["lightgbm"]]))
        inv.append(dict(ref, cap=0, name="E_uncapped_lstm_structured", models="lstm", inputs="structured"))
        inv.append(dict(ref, name="E_open_set", models="lightgbm", inputs="sentence,timeseries", variants=[sel["lightgbm"]], open_set_holdout_label="Web Attack"))
        inv.append(dict(ref, name="E_hierarchical", models="lightgbm", inputs="sentence,timeseries", variants=[sel["lightgbm"]], run_hierarchical_ablation=True))
    return inv


def _helper_args(inv: dict[str, object], args: argparse.Namespace) -> SimpleNamespace:
    imb = str(inv.get("imbalance", DEEP_IMBALANCE))
    ws, cwl = next(f for f, name in rms.IMBALANCE_NAMES.items() if name == imb)
    return SimpleNamespace(
        weighted_sampler=ws,
        class_weighted_loss=cwl,
        run_imbalance_ablation=bool(inv.get("run_imbalance_ablation", False)),
        split_methods=str(inv["split_methods"]),
        train_fractions=str(inv["train_fractions"]),
        run_truncation_ablation=bool(inv.get("run_truncation_ablation", False)),
        sentence_truncation_strategies=DEFAULT_TRUNCATIONS,
        truncation_strategy="tail",
        run_structured_token_ablation=bool(inv.get("run_structured_token_ablation", False)),
        structured_token_schemes=DEFAULT_SCHEMES,
        structured_token_scheme="full",
        run_hierarchical_ablation=bool(inv.get("run_hierarchical_ablation", False)),
        training_objective="flat",
        run_shap=bool(args.explainability) and bool(inv.get("xai", False)),
        run_explainability=bool(args.explainability) and bool(inv.get("xai", False)),
        train_cap_per_class=int(inv["cap"]),
    )


def train_size(class_counts: pd.Series, cap: int, fraction: float, test_size: float, val_size: float) -> int:
    per_class = class_counts * (1.0 - test_size) * (1.0 - val_size)
    if cap:
        per_class = per_class.clip(upper=cap)
    return max(1, int(round(per_class.sum() * fraction)))


def enumerate_runs(
    profile: str,
    root: Path,
    class_counts: pd.Series,
    sentence_variants: list[str],
    sel: dict[str, str],
    args: argparse.Namespace,
) -> dict[str, dict[str, object]]:
    runs: dict[str, dict[str, object]] = {}
    for inv in pipeline_invocations(profile, sel, int(args.train_cap), [int(x) for x in _parse_csv(args.extra_seeds)]):
        helper = _helper_args(inv, args)
        for model_name in rms._expand_requested_models(_parse_csv(str(inv["models"]))):
            for input_type in _parse_csv(str(inv["inputs"])):
                if input_type == "sentence":
                    variants = sentence_variants if inv.get("variants", "all") == "all" else list(inv["variants"])  # type: ignore[arg-type]
                elif input_type == "structured":
                    variants = [rms.STRUCTURED_VARIANT]
                else:
                    variants = ["timeseries-gap_size_dir"]
                for imb_name, _ws, _cwl in rms._imbalance_configs(model_name, helper):
                    for split_method, train_fraction in rms._split_configs(helper):
                        for objective in rms._training_objective_configs(model_name, helper):
                            for variant in variants:
                                for trunc in rms._sentence_truncation_strategies(helper, model_name, input_type):
                                    for scheme, _cfg in rms._structured_token_scheme_configs(helper, model_name, input_type):
                                        run_dir = rms.build_run_dir(
                                            root,
                                            model_name=model_name,
                                            input_type=input_type,
                                            scope_name="union",
                                            scope_day="all_weekdays",
                                            variant=variant,
                                            scheme_name=scheme,
                                            truncation_strategy=trunc,
                                            imbalance_config=imb_name,
                                            training_objective=objective,
                                            split_method=split_method,
                                            train_fraction=float(train_fraction),
                                            train_sample_mode="random",
                                            open_set_holdout_label=str(inv.get("open_set_holdout_label", "")),
                                            train_cap_per_class=int(inv["cap"]),
                                            seed=int(inv["seed"]),
                                        )
                                        if run_dir is None:
                                            continue
                                        if str(run_dir) in runs:
                                            # e.g. a stage-A run that is also a stage-B primary: B adds explanations.
                                            if helper.run_explainability:
                                                prev = runs[str(run_dir)]
                                                prev["xai"] = True
                                                prev["state"] = rms._run_dir_state(run_dir, helper, model_name, input_type)
                                            continue
                                        runs[str(run_dir)] = {
                                            "invocation": inv["name"],
                                            "model": model_name,
                                            "input_type": input_type,
                                            "n_train": train_size(class_counts, int(inv["cap"]), float(train_fraction), args.test_size, args.val_size),
                                            "state": rms._run_dir_state(run_dir, helper, model_name, input_type),
                                            "xai": bool(helper.run_explainability),
                                        }
    return runs


def _family_of(root_parent: Path, run_dir: Path) -> tuple[str, str] | None:
    try:
        parts = run_dir.relative_to(root_parent).parts
    except ValueError:
        return None
    if len(parts) < 3:
        return None
    parts = parts[1:]  # drop the profile directory name
    if parts and parts[0] == "_archive":
        if len(parts) >= 3 and parts[1] == "structured_replicates":
            return parts[2], "structured"
        if len(parts) >= 4:
            return parts[2], parts[3]
        return None
    if len(parts) >= 2:
        return parts[0], parts[1]
    return None


def measured_seconds_per_sample(experiments_parent: Path, n_rows: int, test_size: float, epochs: int) -> dict[tuple[str, str], float]:
    """Median runtime per training sample of completed runs, by (model, input_type), over all profile roots."""
    samples: dict[tuple[str, str], list[float]] = {}
    if not experiments_parent.exists():
        return {}
    n_base_train = max(1, int(round(n_rows * (1.0 - test_size))))
    for status_path in experiments_parent.rglob("run_status.json"):
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(status.get("status", "")).lower() != "completed" or not status.get("runtime_seconds"):
            continue
        fam = _family_of(experiments_parent, status_path.parent)
        if fam is None:
            continue
        # Deep runs: normalise per epoch and scale to the configured epoch budget (worst case, no early stop).
        epoch_scale = (epochs / max(1, int(status["epochs_ran"]))) if status.get("epochs_ran") else 1.0
        if status.get("n_train"):
            samples.setdefault(fam, []).append(float(status["runtime_seconds"]) * epoch_scale / max(1.0, float(status["n_train"])))
            continue
        frac = float(status.get("train_fraction", 1.0) or 1.0)
        for seg in status_path.parent.parts:
            if seg.startswith("tf-"):
                try:
                    frac = float(seg[3:].split("-")[0])
                except ValueError:
                    pass
        samples.setdefault(fam, []).append(float(status["runtime_seconds"]) * epoch_scale / max(1.0, n_base_train * frac))
    return {k: statistics.median(v) for k, v in samples.items() if v}


def _benchmark_deep_step_seconds(*, model_name: str, input_type: str, batch_size: int, device: torch.device, args: argparse.Namespace) -> float:
    vocab = args.structured_vocab_size if input_type == "structured" else 257
    bench_args = SimpleNamespace(
        hidden_size=args.hidden_size,
        embedding_dim=args.embedding_dim,
        d_model=args.d_model,
        nhead=args.nhead,
        transformer_layers=args.transformer_layers,
        input_len=args.input_len,
        vocab_size=vocab,
    )
    model = rms._build_model(model_name, input_type, n_classes=args.n_classes, args=bench_args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler(enabled=amp_enabled)
    if input_type in {"sentence", "structured"}:
        xb = torch.randint(1, vocab, (batch_size, args.input_len), dtype=torch.long, device=device)
    else:
        xb = torch.randn(batch_size, args.input_len, 3, dtype=torch.float32, device=device)
    yb = torch.randint(0, args.n_classes, (batch_size,), dtype=torch.long, device=device)

    def _step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            loss = criterion(model(xb), yb)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(max(0, int(args.warmup_steps))):
        _step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(max(1, int(args.benchmark_steps))):
        _step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    sec = max(1e-9, time.perf_counter() - t0) / max(1, int(args.benchmark_steps))
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return float(sec)


def _benchmark_tabular_run_seconds(*, model_name: str, input_type: str, sentence_variant: str, args: argparse.Namespace) -> float:
    runner = ROOT / "scripts" / "run_model_suite.py"
    with tempfile.TemporaryDirectory(prefix="ml-budget-") as td:
        cmd = [
            sys.executable, str(runner),
            "--models", model_name, "--inputs", input_type, "--data-scopes", "union",
            "--split-methods", "random", "--train-fractions", "1.0", "--train-sample-mode", "random",
            "--max-samples", str(args.tabular_benchmark_samples), "--skip-robustness", "--output-root", td,
        ]
        if input_type == "sentence":
            cmd += ["--sentence-variants", sentence_variant]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=int(args.tabular_timeout_sec))
        if proc.returncode != 0:
            raise RuntimeError(f"Tabular benchmark failed for {model_name}:{input_type} with code {proc.returncode}")
        return float(max(1e-6, time.perf_counter() - t0))


def estimate_profile(
    *,
    profile: str,
    args: argparse.Namespace,
    class_counts: pd.Series,
    sentence_variants: list[str],
    sel: dict[str, str],
    measured: dict[tuple[str, str], float],
    device: torch.device,
    bench_cache: dict[tuple[str, str], float],
) -> dict[str, object]:
    root = ROOT / "data" / "models" / "experiments" / profile
    runs = enumerate_runs(profile, root, class_counts, sentence_variants, sel, args)
    families: dict[tuple[str, str], dict[str, object]] = {}
    for info in runs.values():
        fam = (str(info["model"]), str(info["input_type"]))
        row = families.setdefault(
            fam,
            {"family": f"{fam[0]}:{fam[1]}", "planned_runs": 0, "complete": 0, "xai_only": 0, "to_train": 0, "train_samples_to_train": 0, "train_samples_all": 0,
             "xai_planned": 0, "xai_pending": 0},
        )
        row["planned_runs"] += 1
        row["train_samples_all"] += int(info["n_train"])
        if info.get("xai"):
            row["xai_planned"] += 1
            if info["state"] != "complete":
                row["xai_pending"] += 1
        if info["state"] == "complete":
            row["complete"] += 1
        elif info["state"] == "needs_xai":
            row["xai_only"] += 1
        else:
            row["to_train"] += 1
            row["train_samples_to_train"] += int(info["n_train"])

    total_s = 0.0
    remaining_s = 0.0
    lane_total = {"cpu": 0.0, "gpu": 0.0}
    lane_remaining = {"cpu": 0.0, "gpu": 0.0}
    for fam, row in families.items():
        model_name, input_type = fam
        is_deep = model_name in rms.DEEP_MODELS
        if fam in measured:
            sec_per_sample = measured[fam]
            source = "measured_runtime"
        elif args.skip_runtime_benchmarks:
            sec_per_sample = (args.epochs * 0.01 / args.batch_size) if is_deep else 1e-4
            source = "default_constant"
        else:
            if fam not in bench_cache:
                if is_deep:
                    step = _benchmark_deep_step_seconds(model_name=model_name, input_type=input_type, batch_size=args.batch_size, device=device, args=args)
                    bench_cache[fam] = step * args.epochs / args.batch_size
                else:
                    pilot = _benchmark_tabular_run_seconds(model_name=model_name, input_type=input_type, sentence_variant=sentence_variants[0], args=args)
                    bench_cache[fam] = pilot / max(1.0, float(args.tabular_benchmark_samples))
            sec_per_sample = bench_cache[fam]
            source = "micro_benchmark"
        xai_s = args.deep_xai_seconds if is_deep else args.tabular_xai_seconds
        fam_total = (sec_per_sample * float(row["train_samples_all"]) + xai_s * int(row["xai_planned"])) * args.safety_factor
        fam_remaining = (sec_per_sample * float(row["train_samples_to_train"]) + xai_s * int(row["xai_pending"])) * args.safety_factor
        row.update(
            {
                "seconds_per_train_sample": sec_per_sample,
                "estimate_source": source,
                "estimated_hours_from_scratch": fam_total / 3600.0,
                "estimated_hours_remaining": fam_remaining / 3600.0,
            }
        )
        total_s += fam_total
        remaining_s += fam_remaining
        lane = "gpu" if is_deep else "cpu"
        lane_total[lane] += fam_total
        lane_remaining[lane] += fam_remaining

    return {
        "profile": profile,
        "experiments_root": str(root),
        "total_planned_runs": len(runs),
        "complete_runs": sum(int(r["complete"]) for r in families.values()),
        "xai_only_runs": sum(int(r["xai_only"]) for r in families.values()),
        "runs_to_train": sum(int(r["to_train"]) for r in families.values()),
        "estimated_total_hours": total_s / 3600.0,
        "estimated_remaining_hours": remaining_s / 3600.0,
        # With PARALLEL_LANES=1 the CPU (tabular) and GPU (deep) lanes overlap; wall time ~ the longer lane.
        "lane_hours_from_scratch": {k: v / 3600.0 for k, v in lane_total.items()},
        "estimated_wall_hours_parallel_lanes": max(lane_total.values()) / 3600.0,
        "estimated_remaining_wall_hours_parallel_lanes": max(lane_remaining.values()) / 3600.0,
        "runs_by_invocation": {
            name: sum(1 for r in runs.values() if r["invocation"] == name) for name in sorted({str(r["invocation"]) for r in runs.values()})
        },
        "families": sorted(families.values(), key=lambda r: str(r["family"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", default="fast,full", help="Comma-separated budget profiles: fast,full.")
    parser.add_argument("--no-explainability", dest="explainability", action="store_false", help="Assume RUN_EXPLAINABILITY=0.")
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--train-cap", type=int, default=250000, help="TRAIN_CAP of the launcher (0 = no cap).")
    parser.add_argument("--extra-seeds", default="10,11", help="EXTRA_SEEDS of the launcher.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--benchmark-steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--tabular-benchmark-samples", type=int, default=8000)
    parser.add_argument("--tabular-timeout-sec", type=int, default=900)
    parser.add_argument("--deep-xai-seconds", type=float, default=600.0, help="Assumed cost of an explanation-only backfill (deep run, incl. data prep).")
    parser.add_argument("--tabular-xai-seconds", type=float, default=300.0, help="Assumed cost of an explanation-only backfill (tabular run).")
    parser.add_argument("--safety-factor", type=float, default=1.15)
    parser.add_argument("--skip-runtime-benchmarks", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--n-classes", type=int, default=7)
    parser.add_argument("--structured-vocab-size", type=int, default=4096)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--output-json", default=str(ROOT / "data" / "models" / "logs" / "ml_budget_estimate.json"))
    args = parser.parse_args()

    profiles: list[str] = []
    for raw in _parse_csv(args.profiles):
        name = "fast" if raw.lower() == "sensible" else raw.lower()
        if name not in profiles:
            profiles.append(name)
    if not profiles:
        raise ValueError("No profiles selected. Use --profiles fast,full or a non-empty subset.")

    if torch.cuda.is_available() and not args.force_cpu:
        torch.cuda.set_device(args.gpu_id)
        device = torch.device(f"cuda:{args.gpu_id}")
    else:
        device = torch.device("cpu")

    sentence_df, sentence_variants = rms.load_sentence_data()
    n_rows = len(sentence_df)
    class_counts = sentence_df["Label"].value_counts()
    del sentence_df
    measured = measured_seconds_per_sample(ROOT / "data" / "models" / "experiments", n_rows, args.test_size, args.epochs)
    bench_cache: dict[tuple[str, str], float] = {}
    payload_profiles = {}
    for p in profiles:
        sel_path = ROOT / "data" / "models" / "experiments" / p / "selected_variants.json"
        selected = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.exists() else {}
        # Before screening the selection is unknown; any single variant gives the same run count.
        sel = {m: str(selected.get(m, {}).get("variant", sentence_variants[0])) for m in ["logreg", "lightgbm", "lstm", "transformer"]}
        imb_path = sel_path.parent / "selected_imbalance.json"
        global DEEP_IMBALANCE
        DEEP_IMBALANCE = str(json.loads(imb_path.read_text(encoding="utf-8")).get("imbalance_config", "default")) if imb_path.exists() else "default"
        payload_profiles[p] = estimate_profile(
            profile=p, args=args, class_counts=class_counts, sentence_variants=sentence_variants, sel=sel, measured=measured, device=device, bench_cache=bench_cache
        )
    payload: dict[str, object] = {
        "device": str(device),
        "safety_factor": float(args.safety_factor),
        "explainability": bool(args.explainability),
        "assumptions": {
            "per_run_time": "seconds_per_train_sample x n_train x safety_factor; seconds_per_train_sample is the median over completed runs of the family when available.",
            "deep_epochs_for_benchmark_fallback": int(args.epochs),
            "train_cap_per_class": int(args.train_cap),
            "extra_seeds": args.extra_seeds,
            "xai_only_backfill_seconds": {"deep": args.deep_xai_seconds, "tabular": args.tabular_xai_seconds},
            "full_reuses_fast": "full counts runs already copied from fast as complete only after the sync step has run.",
        },
        "profiles": payload_profiles,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Device: {device}")
    for p, sec in payload_profiles.items():
        print(
            f"[{p}] planned={sec['total_planned_runs']} complete={sec['complete_runs']} xai_only={sec['xai_only_runs']} "
            f"to_train={sec['runs_to_train']} | sequential: from scratch {sec['estimated_total_hours']:.2f} h, remaining {sec['estimated_remaining_hours']:.2f} h"
            f" | parallel lanes: from scratch {sec['estimated_wall_hours_parallel_lanes']:.2f} h, remaining {sec['estimated_remaining_wall_hours_parallel_lanes']:.2f} h"
        )
        for row in sec["families"]:
            print(
                f"  - {row['family']}: planned={row['planned_runs']} complete={row['complete']} xai_only={row['xai_only']} "
                f"to_train={row['to_train']} remaining_h={row['estimated_hours_remaining']:.2f} ({row['estimate_source']})"
            )
    print(f"Wrote estimate JSON: {out_path}")


if __name__ == "__main__":
    main()
