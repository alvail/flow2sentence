# flow2sentence - End-to-end pipeline (CIC-IDS2017)

Sequence models on packet metadata for intrusion detection: flow2sentence transcriptions, structured packet tokens and
raw time series, compared with LSTM, Transformer, LightGBM and Logistic Regression on the complete CIC-IDS2017 week.
Interdisciplinary Project in Data Science, TU Wien. The report is [docs/report/report.pdf](docs/report/report.pdf), the
poster [docs/poster/poster.pdf](docs/poster/poster.pdf).

This is the **single runbook** for the whole project.

---

## Quick start

```bash
git clone https://github.com/alvail/flow2sentence.git
cd flow2sentence
conda env create -f environment.yml
conda activate idps

# estimate how long the remaining work takes (no training)
python scripts/estimate_ml_budget.py --skip-runtime-benchmarks

# run everything for the fast profile (resumable; safe to restart after a crash)
bash scripts/run_full_pipeline.sh

# full profile (reuses completed fast runs)
EXPERIMENT_PROFILE=full bash scripts/run_full_pipeline.sh
```

The launcher performs: packet validation -> preprocessing -> run-layout migration ->
staged training/evaluation (SHAP and additional explanations for the stage-B primary runs) -> subclass metrics +
summary rebuild -> report assets (incl. TP/FP/FN post-analysis) -> PDF.

Before the first run, download the data and build the packet tables once (see [Data](#data)).

---

## Data

The dataset is not part of the repository. Download the five PCAPs of
[CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) (about 50 GB) to

```
data/raw/CIC-IDS-2017/PCAPs/{Monday,Tuesday,Wednesday,Thursday,Friday}-WorkingHours.pcap
```

and extract the packet tables from them once (slow):

```bash
python scripts/preprocess_dataset.py --from-pcap --days Monday-WorkingHours Tuesday-WorkingHours Wednesday-WorkingHours Thursday-WorkingHours Friday-WorkingHours
```

All later steps, including the launcher, start from these tables. Everything under `data/` is local and ignored by git.

---

## 0) What is compared

Three input representations are derived from the same flows (packet sizes, inter-arrival times, directions only):

| Input (`--inputs`) | Tabular models (LogReg, LightGBM) | Deep models (LSTM, Transformer) |
|---|---|---|
| `sentence` | symbol/bigram/run statistics of the flow2sentence text (6 transcription variants) | byte tokens of the transcription text |
| `structured` | not applicable | structured packet tokens (composite per-packet tokens; scheme `base/relative/dual/relative_dual/full`) |
| `timeseries` | per-flow summary statistics | normalised 3-channel sequence `[gap_ms, size, dir]` |

Structured tokens are built from the raw packet triplets, so they do **not** depend on the transcription variant
(one run per model and scheme).

Imbalance handling: tabular models use `class_weight="balanced"`. For the deep models it is **selected on validation**
in stage A: the LSTM on structured tokens is trained with no rebalancing (`imbal_none`), a weighted sampler
(`imbal_sampler_only`, `--weighted-sampler`), a class-weighted loss (`default`, `--class-weighted-loss`) and both
(`imbal_both`); `select_configs.py --stage imbalance` writes `selected_imbalance.{json,env}` and all later deep runs use
the chosen flags. Sampler + weighted loss corrects the imbalance twice and floods Normal traffic with false alarms.

---

## 1) Environment setup (once)

```bash
cd flow2sentence
conda env create -f environment.yml
conda activate idps
```

If the env already exists, install/update deps:

```bash
python -m pip install -r requirements.txt
```

---

## 2) Pipeline launcher

```bash
bash scripts/run_full_pipeline.sh
```

Staged design (`EXPERIMENT_PROFILE`, default `fast`; `fast` is a strict subset of `full`, same run directories):

| Stage | Runs | fast | full |
|---|---|---|---|
| A screening | GPU lane: LSTM on structured tokens with 4 imbalance settings -> deep imbalance handling selected by **validation** macro-F1; LogReg, LightGBM, LSTM (byte tokens) on all 6 transcription variants, then `select_configs.py` picks one variant per model by **validation** macro-F1 (Transformer reuses the LSTM choice) | 22 | 22 |
| B main | remaining primary configurations: LogReg/LightGBM on structured tokens (token/field statistics) + time series, LSTM/Transformer on structured tokens + time series, Transformer on the selected transcription | 9 | 9 |
| C ablations | LSTM on structured tokens (selected imbalance handling): token schemes (base/relative/dual/relative_dual); truncation in full | 4 | 7 |
| D seeds | `EXTRA_SEEDS` (10,11): LightGBM-transcription + LSTM-structured in fast, all 10 primary configurations in full | 4 | 20 |
| E protocol checks | time-ordered split + 25% training data for the primary configurations, uncapped training (2 configurations), open-set + hierarchical LightGBM | - | ~26 |

Time-ordered split (`--split-methods time`, run dirs `sp-tc`): every capture day x sub-label group (one attack session or
one day of benign traffic) is cut chronologically into 81% train / 9% validation / 10% test, so all classes occur in all
parts and test flows lie after the training flows of their session. The former single global time cut (`sp-t`) left
PortScan only in validation/test and is archived by `migrate_experiment_layout.py` to `_archive/time_global_cut/`.

Hypotheses are decided with a noise threshold per model/input family (2 x seed std of the primary configuration,
at least 0.005; table `noise_by_family`).

Shared protocol for all models: stratified 10% test, 10% of the rest as validation (early stopping and all selection
decisions), training part capped per class (`TRAIN_CAP=250000`, validation/test never capped). Deep models: weighted
loss, up to `EPOCHS=25` with `PATIENCE=5`.

Throughput:

- **Two concurrent lanes** (`PARALLEL_LANES=1`, default): the CPU lane runs LogReg/LightGBM, the GPU lane runs
  LSTM/Transformer; they synchronise only for the variant selection after stage A. Cores are split via
  `TABULAR_JOBS` / `DEEP_JOBS` (default: half each; deep data loaders use `NUM_WORKERS=6` on top). Both lanes load the
  datasets, so RAM use roughly doubles; use `PARALLEL_LANES=0` if memory is tight.
- **Parallel featurisation**: transcription statistics, time-series summary features and structured tokenisation run on
  `IDS_N_JOBS` cores (set per lane by the launcher).
- **Caches** in `data/models/cache/` (safe to delete): time-series summary features (computed once per dataset) and
  structured token ids (keyed by encoder settings and the exact split rows, so e.g. LSTM and Transformer or the
  imbalance-ablation runs share one tokenisation).
- Deep time-series runs parse only the rows of their (capped) splits.

Useful toggles:

```bash
GPU_ID=0 NUM_WORKERS=6 PREFETCH_FACTOR=4 EPOCHS=25 PATIENCE=5 bash scripts/run_full_pipeline.sh
PARALLEL_LANES=0 bash scripts/run_full_pipeline.sh               # sequential (less RAM)
TABULAR_JOBS=10 DEEP_JOBS=4 bash scripts/run_full_pipeline.sh   # custom core split between the lanes
TRAIN_CAP=0 bash scripts/run_full_pipeline.sh                  # train on all flows (much slower)
EXTRA_SEEDS=10,11,12 bash scripts/run_full_pipeline.sh
RUN_EXPLAINABILITY=0 bash scripts/run_full_pipeline.sh         # no SHAP/XAI
SKIP_EXISTING=0 bash scripts/run_full_pipeline.sh              # retrain everything
```

Experiment roots: `data/models/experiments/fast` and `data/models/experiments/full`. With
`EXPERIMENT_PROFILE=full` the launcher first copies completed fast runs into the full root (`COPY_FAST_TO_FULL=1`).

### Resuming

Every run directory is resumable at run granularity:

- complete runs (status `completed`, metrics, predictions, score metrics, requested SHAP/XAI manifests, current protocol version and training cap) are skipped;
- runs that only lack requested SHAP/XAI artifacts get explanations from the saved model (`best.pt` / `model.pkl`) without retraining (disable with `--no-xai-backfill`);
- partial runs are retrained;
- preprocessing skips days whose artifacts exist and were built with the current labelling rules (`SKIP_EXISTING=1`;
  stamp in `data/preprocessed/CIC-IDS-2017/stamps/<day>.json` with a fingerprint of `LABEL_MAPS` in `scripts/common.py`);
- per-flow time-series summary features are cached in `data/models/cache/`.

### Layout migration

`scripts/migrate_experiment_layout.py` (run automatically by the launcher, idempotent):

- former deep "structured" runs filed under transcription variants -> one canonical `structured` run; the other
  replicates go to `_archive/structured_replicates/` (+ `replicates.csv`, reported as evidence of run-to-run noise);
- every completed run recorded with an older protocol (`protocol_version` < 3: no shared validation split, no cap,
  vocabulary on all rows, sampler+loss default) -> `_archive/protocol_v<k>/`; the pipeline retrains them.

Directories starting with `_` are ignored by the summary. Changing `TRAIN_CAP` makes runs with another cap count as
incomplete (the cap is part of the run directory name and of the run status).

### Logs

- `data/models/logs/full-pipeline-<timestamp>.log` (merged)
- `data/models/logs/<timestamp>-<stage>.log` (per stage)

### Labeling

The CIC label-time offset defaults to `+3h` (`CIC_LABEL_TIME_OFFSET_HOURS=3`), matching the original notebook and the
CN-TU CICIDS17 labeling script. Flows are labeled by inclusive flow-window overlap
(`flow_start <= window_end` and `flow_end >= window_start`); attacker-only windows (e.g. Botnet/ARES) are supported.

---

## 3) Runtime budget

```bash
python scripts/estimate_ml_budget.py --skip-runtime-benchmarks          # defaults: --train-cap 250000 --extra-seeds 10,11 --epochs 25
python scripts/estimate_ml_budget.py --profiles fast
```

The estimator enumerates exactly the launcher's staged invocations (shared runs counted once; before screening one
placeholder variant stands in for the selection), checks which run directories are complete / need only explanations /
need training, computes capped training-set sizes from the real class counts, and calibrates per-run cost from completed
runs of the same model/input family (deep runs scaled to the epoch budget). Output: `data/models/logs/ml_budget_estimate.json`.

---

## 4) Preprocessing

```bash
python scripts/validate_packets_parquet.py
python scripts/preprocess_dataset.py --days Monday-WorkingHours Tuesday-WorkingHours Wednesday-WorkingHours Thursday-WorkingHours Friday-WorkingHours
# or in parallel (Git Bash):
WORKERS=5 VALIDATE_FIRST=0 bash scripts/run_preprocess_parallel.sh
# rebuild packets from raw PCAP (slow, only if needed):
python scripts/preprocess_dataset.py --from-pcap
```

Outputs: `data/preprocessed/CIC-IDS-2017/{labels,flows,sentences,timeseries}/*.parquet`. Changing a rule in
`LABEL_MAPS` re-triggers preprocessing; bump `PROTOCOL_VERSION` in `run_model_suite.py` (and `CURRENT_PROTOCOL` in the
migration/materializer scripts) so that runs trained on the old labels are archived and retrained. Protocol 4 corrects
the Thursday *Web Attack - Brute Force* rule (victim 192.168.10.50, not .51).

---

## 5) Running the suite manually

The launcher is the reference; single invocations look like this:

```bash
# tabular baselines
python scripts/run_model_suite.py --models logreg,lightgbm --inputs sentence,timeseries --run-explainability --skip-existing --summary-from-existing

# imbalance comparison of the LSTM on structured tokens (base: weighted loss; adds none / sampler / both)
python scripts/run_model_suite.py --models lstm --inputs structured --run-imbalance-ablation --class-weighted-loss --gpu-id 0 --amp --skip-existing --summary-from-existing

# deep models on structured tokens and time series; add the selected imbalance flags (none: no flag)
python scripts/run_model_suite.py --models lstm,transformer --inputs structured,timeseries --gpu-id 0 --amp --run-explainability --skip-existing --summary-from-existing

# deep models on byte tokens of the transcription
python scripts/run_model_suite.py --models lstm --inputs sentence --gpu-id 0 --amp --run-explainability --skip-existing --summary-from-existing

# ablations (structured tokens, LSTM)
python scripts/run_model_suite.py --models lstm --inputs structured --run-structured-token-ablation --gpu-id 0 --amp --skip-existing --summary-from-existing
```

Add `--train-cap-per-class 250000` (and `--epochs 25 --patience 5` for deep models) to match the launcher; otherwise the
runs form a separate, uncapped configuration. Default output root: `data/models/experiments/fast`. Several invocations can share one root: `summary.csv` is merged,
not overwritten. Structured token schemes: `base` (quantile bins), `relative` (+ relative-time grammar), `dual`
(+ burst-segment tokens), `relative_dual` (both, quantile bins), `full` (both, k-means bins).

Other options: `--open-set-holdout-label "Web Attack"`, `--run-hierarchical-ablation`, `--run-truncation-ablation`,
`--cv-folds K --random-search-trials T` (tabular model selection), `--max-samples N` (small smoke runs).
`scripts/train_baseline.py`, `train_lstm.py`, `train_transformer.py`, `train_model_suite.py` are thin wrappers.

---

## 6) Run artifacts

Run directory layout:

```
<root>/<model>/<input>/<scope>/<day>/<variant>[/sch-<scheme>][/trunc-<t>][/<imbalance>][/obj-<objective>]/sp-<r|tc>/tf-<fraction>-<mode>[/os-<label>]/
```

Per run: `run_status.json` (configuration + status), `metrics.json`, `predictions.csv` (with class probabilities,
day, sub-label and the flow's dataset `row`), `score_metrics.json`, `robustness.json`, `subclass_metrics*.{csv,json}`, model (`best.pt` or
`model.pkl` + `vectorizer.pkl`), `preprocessing/`, `shap/` (manifest, importances, `sample_attributions.npz` for
TP/FP/FN analysis), `explainability/` (manifest, permutation / gradient / occlusion importances, counterfactuals).

Rebuild the summary and subclass metrics from artifacts (no training):

```bash
python scripts/backfill_subclass_metrics.py --experiments-root data/models/experiments/fast
python scripts/materialize_summary_from_artifacts.py --experiments-root data/models/experiments/fast
```

---

## 7) Report

Source: `docs/report/report.tex`. Assets (tables and figures) are generated from the run artifacts; every table/figure
is regenerated and stale ones are removed:

```bash
python scripts/generate_report_assets.py --experiments-root data/models/experiments/fast
# or: summary rebuild + assets + PDF
cd docs/report && EXPERIMENT_PROFILE=fast bash build_pdf.sh
```

Report structure: introduction and research questions -> data -> representations -> experimental design (hypotheses
and noise-based decision rule) -> methodological corrections -> results -> error analysis -> explainability ->
discussion (data-driven answers per research question) -> conclusion; labelling protocol, convergence, coverage and the
list of all runs are in the appendix.

Generated assets used by the report (`docs/report/tables`, `docs/report/figures`):

- Data: `data_overview`, `class_distribution` (flow level, with sub-labels), `data_distributions.png`, `labeling_*`
- Results: `main_comparison` (+ `main_comparison.png`: macro-F1 and FAR/DR operating points; mean ± std over seeds), `time_encoding_comparison` (variants V1-V6, * = selected on validation), `structured_scheme_ablation`, `imbalance_ablation`, `split_comparison` / `train_fraction_sensitivity` (full profile), `operational_summary` (ROC/PR-AUC, held-out calibration, selective accuracy, worst perturbation), `curves_best_overall.png`, `curves_best_deep.png`
- Methodology: `replicate_variance` (former-protocol replicates), `noise_threshold.tex` (epsilon from seeds), `cap_check` (full), `deep_convergence`
- Errors: `per_class_f1_primary.png`, `confusion_grid_primary.png`, `sublabel_accuracy_by_run.png`, `per_day_operational.png`,
  TP/FP/FN post-analysis of the best LSTM token run: `outcome_profiles` (flow profile per outcome and class),
  `outcome_examples.png` (example flows + median profile per outcome), `outcome_examples` (most confident errors with transcription)
- Explainability: `shap_global_primary.png`, `shap_by_outcome` (TP/FP/FN), `xai_consistency`, `counterfactual_summary`, `xai_coverage`
- Observations: `findings_<key>.tex`, one data-driven paragraph per result (`scripts/report_findings.py`), included after
  each table/figure; every number and effect statement is computed from the artifacts and judged against `noise_by_family`
- Discussion: `hypothesis_outcomes`, `rq_answers` (generated answer paragraphs per research question)
- Appendix: `all_runs` (longtable), open-set / hierarchical / CV tables when those runs exist

### Poster

A0 poster on the TU Wien Informatics template (`docs/report/poster_templates`). The asset script extracts the template
fonts, removes the template placeholders (`template_clean.pdf`, needs `pymupdf`) and renders large-font figures from the
report tables, so run `generate_report_assets.py` first:

```bash
python scripts/make_poster_assets.py
cd docs/poster && lualatex poster.tex && lualatex poster.tex   # two passes for the page overlay
```

The research-unit logo slot (top right) is left empty; place the official logo there if required.

---

## 8) Normalization and leakage control

- Time series: `log1p` + standardisation of `gap_ms` and `size` fitted on the training split; `dir` kept as sign.
- Structured tokens: bin edges and vocabulary fitted on the training split.
- Sentence tabular features: symbol/bigram vocabulary fitted on the training split.
- Calibration: temperature fitted on one half of the test predictions, evaluated on the other half.
- Explanation sets are class-stratified samples of the test split.

---

## Acknowledgements

This project continues two earlier Interdisciplinary Projects at TU Wien on flow2sentence transcriptions, which built on
the original pcap-to-transcription scripts by Félix Iglesias Vázquez (2020):

- A. Kálnay, *TCP/IP communication flows into sentence-like transcriptions* (2021):
  <https://github.com/scarfaace/tu-interdiscplinary-network-flows>
- A. Marksfeld, *Attack detection in transcriptions of TCP/IP communication flows with text-mining techniques* (2021)

## License and citation

The code is released under the [MIT License](LICENSE). If you use this work, please cite it as given in
[CITATION.cff](CITATION.cff) (GitHub: *Cite this repository*).
