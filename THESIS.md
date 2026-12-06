An empirical, software-heavy Master’s thesis on machine learning for network traffic analysis and cybersecurity generally results in a substantive document due to the extensive evaluation sections. [1] (https://repositum.tuwien.at/bitstream/20.500.12708/188672/1/Meghdouri%20Fares%20-%202023%20-%20Machine%20Learning%20for%20Network%20Traffic%20Analysis.pdf), [2] (https://www.researchgate.net/publication/340636248_Machine_Learning_for_Traffic_Analysis_A_Review)
While the official Faculty of Informatics at TU Wien enforces no rigid page limits, specific labs like the Computer Graphics or Computer Vision units advise an average range of 80 to 120 pages for deep engineering theses. Because a large portion of your contribution comes from data pipelines, model training, and performance metrics, your pages will distribute differently than a theoretical paper. [1] (https://www.cg.tuwien.ac.at/courses/Diplomarbeit/DA/all), [2] (https://www.tuwien.at/index.php?eID=dumpFile&t=f&f=1453262&token=fc2ea223640c562efa6126efeff6ddcfcf59e725), [3] (https://www.cg.tuwien.ac.at/courses/Diplomarbeit/DA), [4] (https://cvl.tuwien.ac.at/teaching/student-topics/guidelines-master-thesis/)

Expected Structural Layout & Page Breakdown

A standard empirical ML thesis using the mandatory vutinfth TU Wien LaTeX Template spans several key sections: [1] (https://www.overleaf.com/latex/templates/thesis-template-tu-wien-faculty-of-informatics-vutinfth/ygcskyrqcrff)

Chapter	Focus for ML & Cybersecurity Traffic Data	Estimated Page Yield
1. Introduction	Problem statement: Why traditional firewalls fail and why ML/anomaly detection is required for traffic metadata. Clear definitions of your research questions.	5 – 8 pages
2. Related Work	Literature review on existing ML approaches for network forensics, intrusion detection systems (IDS), or traffic analysis.	10 – 15 pages
3. Methodology & Pipelines	Feature engineering definitions (IPs, ports, packet metadata, flow durations). Detailed mathematical explanation of your ML architectures (e.g., Autoencoders, Decision Trees, Transformers).	15 – 20 pages
4. Software Implementation	Documentation of your codebase framework, data streaming logic, preprocessing pipelines, and Git architecture. (Do not paste raw code listings; explain logic flows).	15 – 25 pages
5. Empirical Evaluation	Descriptions of benchmark datasets (e.g., CICIDS2017, SUTD). This generates major page volume using ROC curves, confusion matrices, precision/recall metrics, and adversarial robustness tests.	20 – 30 pages
6. Discussion & Future Work	Analyzing false positives, deployment latency constraints in real-world traffic, and potential model evasion/poisoning risks.	5 – 8 pages


Crucial Steps for Formatting

1. Repository Standards: Your software framework must be hosted on either the TU Wien GitLab instance or the official research unit's server and fully shared with your supervisor. [1] (https://www.cg.tuwien.ac.at/courses/Diplomarbeit/DA)
2. The First Page Rule: While formatting the body text is flexible, the cover sheet must strictly follow the official TU Wien Informatics mandatory design layout. [1] (https://www.cg.tuwien.ac.at/courses/Diplomarbeit/DA), [2] (https://www.overleaf.com/latex/templates/thesis-template-tu-wien-faculty-of-informatics-vutinfth/ygcskyrqcrff)
3. Plagiarism & AI Check: Once submitted, your PDF is run through an automated plagiarism scanner in TISS. Ensure you cleanly cite all open-source libraries (like PyTorch, Scikit-learn, etc.) and adhere to the university's strict guidelines regarding generative AI usage for writing. [1] (https://informatics.tuwien.ac.at/study-services/master-graduation/), [2] (https://dspace.mit.edu/bitstream/handle/1721.1/150269/kalra-geet-sm-sdm-2023-thesis.pdf?sequence=1&isAllowed=y), [3] (https://www.cg.tuwien.ac.at/courses/Diplomarbeit/DA)
If you want, let me know:
• Which benchmark datasets you are planning to process (e.g., CICIDS, custom PCAP files)?
• What specific ML models are you deploying (e.g., deep anomaly detection, tree-based models)?
I can help tailor an exact layout suggestion or draft an abstract outline for your TISS proposal.





now all those new imporvements is this both evaluated for both sentence type structures we have? and are those free exploratory experiments or do they deserve their own minor hypotheses, would be nice to have according hypothese

→ Answered below in *Design principles*: yes, every experiment runs on both sentence-type representations (transcription T and
structured tokens S), plus the raw time series R and a flow-statistics baseline F; and every refinement is a pre-registered minor
hypothesis with the noise-based decision rule of the project, not a free exploratory experiment.

---

# Thesis directions – literature check and research questions (2026-11-02)

## How the novelty check was done

- **IEEE Xplore** (REST search, 2018–2026, 19 queries, 204 unique records; full abstracts for the closest papers).
- **Google Scholar** (12 queries, 2018–2026, first result page each).
- **arXiv, Crossref and OpenAlex**: three literature agents, cross-checked against the publisher records.
- Raw results and scripts are in [docs/thesis_search/](docs/thesis_search/). The protocol is in Appendix A and the
  references in Appendix B.

Limits: only the first 10–25 hits per query were screened, and paywalled full texts were not read.
"Not found" means not found in these searches; it is not proof that no such paper exists.
Repeat a targeted search right before writing the proposal; this area produces many papers every month.

## Design principles (apply to every direction)

1. **Representations.** Every experiment runs on all four:
   - **T**: flow2sentence transcription (character sentence).
   - **S**: structured packet tokens (token sentence).
   - **R**: raw packet time series (size, gap, direction).
   - **F**: flow-statistics baseline (CICFlowMeter/NetFlow-style features).

   T and S are the two "sentence-type" structures. Every claim about them is tested on both, and they are reported side
   by side.
2. **Models.** LightGBM (tabular view of every representation), LSTM and Transformer. Logistic Regression only as a sanity
   baseline.
3. **No free exploration.** Every experiment answers a pre-registered hypothesis:
   - Main hypotheses (H*x*.*y*) answer a research question.
   - Minor hypotheses (H*x*.*y*a, b, …) cover single refinements such as an encoding choice or an imbalance setting.
   - Each states the expected direction, the representations it applies to (T and S unless stated otherwise) and the
     metric.
   - Anything that comes up later is labelled *post hoc* in the thesis.
4. **Decision rule** (as in the interdisciplinary project):
   - A difference counts only if it exceeds the per-family seed noise ε (twice the seed std, at least 0.005; at least
     3 seeds).
   - Each minor hypothesis gets one of three outcomes: **supported**, **not supported** (effect within ε) or
     **contradicted** (effect beyond ε in the opposite direction).
5. **Selection on validation only.** The test data and the external datasets are used once, after all choices are frozen.
6. **Labels.**
   - Use corrected labels where they exist (Engelen et al. 2021, Lanvin et al. 2022, Liu et al. 2022).
   - Use the project's label-rule fingerprints.
   - Map all datasets to one shared, coarse class ontology before any cross-dataset comparison.

## Direction 1 – Generalisation across datasets of packet-metadata representations (CORE)

**Closest work.**
- Flow features, transfer across datasets:
  - D'hooge et al., JISA 2020.
  - Apruzzese et al., XeNIDS, IEEE TNSM 2022.
  - Layeghy & Portmann 2023; DI-NIDS (KBS 2023).
  - Cantone et al., IEEE Access 2024 (doi:10.1109/ACCESS.2024.3472907; CIC-IDS2017/2018 including corrected variants).
  - Kılıç & Şengül, IEEE Access 2026 (SHAP-guided feature selection for transfer across datasets).
  - Leakage-aware evaluation under unseen attacks and dataset shift, IAICT 2026 (doi:10.1109/IAICT71158.2026.11620817).
- Sequence models, but on flow records or NetFlow:
  - Corsini, Yang & Apruzzese, ARES 2021.
  - Luay, Layeghy et al., *Time Matters*: NF3 temporal NetFlow features, Transformer/LSTM/1D-CNN under controlled
    transfer across datasets, IEEE Access 2026 (doi:10.1109/ACCESS.2026.3688204).
  - McCleary 2026, TRACER (thesis): seven corpora pooled; compact sequence backbones vs. tabular baselines; finds
    **temporal shortcuts** tied to capture schedules.
- Graphs, transferability: K-GetNID, IEEE TIFS 2024 (doi:10.1109/TIFS.2024.3431932).
- CIC-IDS2017 relabelled from PCAP:
  - Engelen 2021, Lanvin 2022, Liu 2022.
  - Xin et al. 2026, arXiv:2609.36039 (tabular only).
- MAWI as real traffic: used in pretraining or as background (Fu et al., CCS 2025; NetAgent 2026, arXiv:2610.07386).
  No study found that reports the false-alarm rate on MAWI of a supervised NIDS trained on CIC-IDS2017.

**What is open.**
- None of these compares **per-packet metadata representations** (symbolic T, token S, raw R) with flow features F for
  transfer across datasets.
- None asks which **encoding choices** (size alphabet, timing encoding, adaptive vs. fixed bins, relative-time grammar)
  make a representation transferable.
- None measures **false alarms on real backbone traffic (MAWI)** for these models.

**Novelty: medium.** The field is active, and *Time Matters* and TRACER have moved closer in 2026. The contribution must be
framed as the representation and encoding comparison at packet level, not as "models don't transfer".

**Research questions and hypotheses.**

- **RQ1.1** How much performance is lost when models trained on CIC-IDS2017 are applied to other networks?
  - Near transfer: CSE-CIC-IDS2018.
  - Far transfer: UNSW-NB15, CTU-13.
  - Relabelling check: corrected CIC-IDS2017.
  - **H1.1** Every combination of representation and model loses more than ε macro-F1 on the shared classes in far
    transfer. The loss is smaller in near transfer than in far transfer.
- **RQ1.2** Do packet-metadata representations (T, S, R) transfer better than flow statistics (F)?
  - **H1.2** T, S and R keep more of their in-dataset macro-F1 than F (retention ratio, difference > ε), because they
    depend less on tool-specific aggregate features.
  - **H1.2a** S keeps at least as much as T (sequence models on both).
- **RQ1.3** Which encoding choices make T and S transferable? Refinements that were within noise in the project may still
  matter here.
  - **H1.3a (T, S)** Encodings fitted to the training distribution (gap deciles V5, adaptive bins in S) transfer *worse*
    than fixed log or digit bins.
  - **H1.3b (T, S)** Relative-time encodings (gaps relative to the flow's own timing; relative-time grammar in S) transfer
    *better* than absolute gap symbols, because RTTs differ between networks.
  - **H1.3c (T, S, R)** Removing timing (size and direction only) costs less than ε in-dataset but *improves* far
    transfer.
  - **H1.3d (T, S)** Coarser size alphabets transfer better than fine ones (trade-off with the in-dataset score).
- **RQ1.4** What false-alarm rate do the models produce on real backbone traffic?
  - Setup: MAWI samples on several days, with the MAWILab-flagged anomalies removed.
  - **H1.4** The MAWI false-alarm rate is at least an order of magnitude above the in-dataset rate for every
    representation.
  - **H1.4a** The ranking of the representations by false-alarm rate on MAWI differs from their in-dataset ranking.
- **RQ1.5** Why do transfers fail?
  - **H1.5** The classes that fail transfer are those whose top SHAP features in the source data are timing features.
  - **H1.5a (T, S)** Attribution shifts between source and target are larger for timing tokens than for size tokens.

**Experiments.**
- 1 training dataset with validation-based selection, then the test sets, 4 representations × 3 models × 3 seeds.
- Encoding ablations (H1.3) only for T and S, with the LSTM and LightGBM.
- Prerequisites: PCAP-to-flow processing and labelling for CSE-CIC-IDS2018, UNSW-NB15 and CTU-13; a flow-feature
  extractor for F.

## Direction 2 – Detection of unknown attacks with packet-metadata models (SECOND AXIS)

**Closest work.**
- Open-set NIDS:
  - Cruz et al., HST 2017.
  - Baye et al., NOMS 2023 (doi:10.1109/NOMS56928.2023.10154410).
  - Hierarchical IDS for unknown attacks, IEEE TNSM 2025 (doi:10.1109/TNSM.2025.3600378).
  - Multi-dimensional cross-granularity open set, IEEE TNSM 2026 (doi:10.1109/TNSM.2026.3693141).
- Comparing out-of-distribution (OOD) scores:
  - Corsini & Yang, *Are existing OOD techniques suitable for network intrusion detection?*, IEEE CNS 2023
    (doi:10.1109/CNS59707.2023.10288685).
  - Many 2026 IoT papers that compare max-softmax, energy and Mahalanobis scores: DA-DCC-IDS, OpenTriIDS,
    conformal MQTT, MaGOS-IDS.
- Payload-free open set: SepSpace, *Cybersecurity* 2026.
- Zero-day detection with autoencoders: Hindy et al. 2020, Kitsune NDSS 2018.
- Holding out one attack class in turn (leave-one-attack-out) is now common: several 2026 papers, Spanos & Kantzavelou 2026.

**What is open.** Only the combination: OOD scores and objectives compared on **packet-metadata sequence models over the
same T/S/R representations**, with every CIC-IDS2017 attack class held out in turn and transfer from Direction 1.

**Novelty: low to medium.** Use it as a second evaluation axis on the Direction 1 models, not as the core.

**Research questions and hypotheses.**

- **RQ2.1** How well do the models flag a held-out attack class as an attack?
  - **H2.1** Detection of the held-out class as *any attack* is clearly above chance for DoS-like and scan-like classes
    and near chance for Infiltration (benign-looking behaviour).
- **RQ2.2** Which OOD score separates unknown attacks best?
  - **H2.2** Energy and Mahalanobis scores beat max-softmax by more than ε AUROC on T and S.
  - **H2.2a** The ranking of the scores is the same for T and S.
- **RQ2.3** Does the training objective matter?
  - **H2.3** A hierarchical objective (attack yes/no, then attack type) flags more held-out attacks as attacks than the
    flat objective, at equal false-alarm rate.
- **RQ2.4** Which known classes absorb unknown attacks?
  - **H2.4** Unknown attacks are assigned to the known class with the most similar size/direction profile, measured
    with SHAP and profile distances.

## Direction 3 – Self-supervised pretraining on packet metadata (DROPPED)

**Closest work.** This area is crowded in 2025–2026:
- Byte-level models: ET-BERT (WWW 2022), YaTC (AAAI 2023), TrafficFormer (S&P 2025), NetMamba.
- Metadata-oriented pretraining:
  - netFound.
  - Janus (IEEE IoT-J 2026: contrastive pretraining on packet length and gap).
  - Towhid & Shahriar (IEEE TNet 2026: self-supervised learning on gap and packet-size time series, few-shot).
  - TP-Net (Sensors 2026: self-supervised pretraining, few-shot threat detection, transfer matrix across datasets).
  - Odysseus (2026, OOD encrypted traffic).
  - NetLexicon (arXiv 2026, **pretrained on MAWI**, discrete behavioural tokens from sizes and timing).
  - GCP (Algorithms 2026: payload-free contrastive pretraining, transfer across datasets for IDS).
- Critiques: Demystifying Network Foundation Models (NeurIPS 2025), Sweet Danger of Sugar (SIGCOMM 2025),
  Bias in the Shadows (arXiv 2026).

**Novelty: low to medium, high risk of being pre-empted, high compute.** Not part of the thesis.
At most one discussion paragraph: does a pretrained metadata encoder change the Direction 1 ranking?

## Direction 4 – Robustness to evasion in the problem space (ALTERNATIVE SECOND AXIS)

**Closest work.**
- Timing and padding attacks on NIDS:
  - TANTRA, IEEE TIFS 2022 (doi:10.1109/TIFS.2022.3201377): an LSTM reshapes attack timing, about 99.99 % evasion.
  - Venturi et al., NCA 2022 (doi:10.1109/NCA57778.2022.10013643): delay attack on sequential NIDS.
  - FlowUAP, IEEE TIFS 2026: payload padding and per-packet delay.
  - NetGuise, arXiv 2026: packet-level padding and delay against early-stage classifiers.
  - Liuer Mihou, TNSM 2026.
- Traffic-space attacks against other classifiers: Han et al., IEEE JSAC 2021; Amoeba, CoNEXT 2023.
- Reviews: Verkerken et al. on the problem space; Alatawi, IEEE Access 2026.

**What is open.** Only the controlled comparison: **the same constrained attacker against T, S, R and F**. It asks whether
symbolic quantisation (T, S) buys robustness compared with raw values (R) or aggregates (F).

**Novelty: medium.** Choose this instead of Direction 2 if a security angle is preferred.

**Research questions and hypotheses.**

- **RQ4.1** How robust are the representations to protocol-valid padding, delay and dummy packets?
  - **H4.1** For the same perturbation budget, T and S lose less than R, because quantisation absorbs small changes.
    They lose more than F against timing attacks, because F aggregates timing over the whole flow.
  - **H4.1a (T, S)** Coarser alphabets are more robust (trade-off with in-dataset accuracy).
- **RQ4.2** Does robustness carry over across representations?
  - **H4.2** Adversarial training on one representation does not improve robustness on another by more than ε.

## Direction 5 – Explanations turned into signatures (OPTIONAL CHAPTER)

**Closest work.**
- Automata extraction from RNNs: Weiss et al., ICML 2018.
- Distilling decisions into trees or rules: Trustee, CCS 2022; DeepAID, CCS 2021; Metis, SIGCOMM 2020.
- Rule extraction for IDS on CICFlowMeter features: Wang et al., IJCNN 2025 (doi:10.1109/IJCNN64981.2025.11228580).
- PS-GRNN: interpretable IDS gated by protocol-state automata, 2026.
- Evaluating explanations: Warnecke et al., EuroS&P 2020; Nadeem et al., SoK EuroS&P 2023.

**What is open.** Readable regex or automaton signatures distilled from sequence models **over symbolic transcriptions
(T, S)**, with a faithfulness evaluation.

**Novelty: medium, niche.**

**Research questions and hypotheses.**

- **RQ5.1** Can the decisions of the sequence models be distilled into regex or automaton signatures over T and S?
  - **H5.1** For DoS, PortScan and Brute Force, the distilled signatures reach at least 95 % agreement with the model on
    test data; for Web Attack and Infiltration they do not.
  - **H5.1a** Signatures over S are shorter and more faithful than signatures over T.
- **RQ5.2** Are the signatures more stable than token SHAP?
  - **H5.2** Across seeds, the signatures overlap more than the top-k token-SHAP sets.

## Separate short paper (not the thesis): using false alarms to find label noise

**Closest work.**
- CIC-IDS2017 audits: Engelen 2021, Lanvin 2022, Liu et al. CNS 2022, Flood et al. EuroS&P 2024 ("bad design smells").
- Xin et al. 2026 (corrected PCAP labels).
- IDS2Eval (SSRN, falsification-oriented relabelling).
- NoiseGuard, IJCNN 2025 (training under label noise).

**What is open.** **Using model false alarms as a detector** of attacker traffic outside the documented attack windows.

**Novelty: medium for a workshop paper** (AISec or the DLS workshop). Check IDS2Eval in detail first.
Positioning paper: Arp et al., USENIX Security 2022.

## Recommended thesis composition

1. **Core: Direction 1.** Generalisation across datasets of T, S and R vs. F, with encoding ablations as minor hypotheses
   for T and S, and false alarms on MAWI.
2. **Second axis: Direction 2** (cheap, same models and data) **or Direction 4** (stronger security angle). Not both.
3. **Optional: Direction 5**, if time remains, since it reuses the symbolic representations.
4. The interdisciplinary project is cited as preliminary work: protocol, CIC-IDS2017 results and the methodological audit.
   It is not counted as a thesis contribution.

## Open checks before writing the proposal

- [ ] Read *Time Matters* (NF3) and TRACER (McCleary 2026) in full. They are the closest neighbours of Direction 1; make
      sure neither covers packet-level representations.
- [ ] Read Apruzzese, *SoK: Reshaping Research on NIDS* (AsiaCCS 2026), for named open problems.
- [ ] Check NetAgent (arXiv:2610.07386): how it uses MAWI together with CIC-IDS2017.
- [ ] Check IDS2Eval and Xin et al. 2026 for overlap with the label-noise analysis.
- [ ] Verify that xNIDS (USENIX Security 2023) exists before citing it.
- [ ] Supervision: a habilitated main advisor for the Data Science MSc (e.g. Zseby group), with Félix as co-advisor.
- [ ] Feasibility: PCAP availability and labelling effort for CSE-CIC-IDS2018 (large), UNSW-NB15 and CTU-13; MAWI sampling
      plan.

---

# Appendix A – Search protocol of the research-gap check (2026-11-02)

Purpose: document what was searched, where, and what was or was not found. The novelty claims of the thesis
proposal must be traceable to this protocol. Repeat the protocol (same queries plus new ones) before submitting the
proposal and append the results as a new dated round.

## A.1 Round 1 – literature agents (arXiv, Crossref, OpenAlex, publisher pages)

Three independent research agents were each given a brief that listed the candidate direction, the context of the
project and named seed papers to verify.

| Agent | Directions | Sources actually reachable | Papers verified |
|---|---|---|---|
| lit-crossdataset | 1 (cross-dataset, MAWI, corrected CIC-IDS2017) | arXiv, Crossref, publisher pages (Semantic Scholar rate-limited) | 28 |
| lit-openset-ssl | 2 (open set) and 3 (self-supervised pretraining) | arXiv search and API, Crossref, Semantic Scholar (partial) | 9 open-set, 20 pretraining |
| lit-adv-rules | 4 (adversarial), 5 (signatures), label-noise and pitfalls paper | arXiv, OpenAlex, publisher pages (Semantic Scholar and DBLP blocked) | 13 adversarial, 11 signatures, 6 pitfalls |

Each agent reported the closest papers with venue and DOI or arXiv ID, what is covered, what is open, and a novelty
rating.

## A.2 Round 2 – IEEE Xplore

- **Interface:** `ieeexplore.ieee.org/rest/search` (script [docs/thesis_search/ieee_search.py](docs/thesis_search/ieee_search.py);
  raw output [ieee_results.md](docs/thesis_search/ieee_results.md), with abstracts).
- **Filter:** publication years 2018–2026; first 25 records per query.
- **Result:** 204 unique records screened by title. Full abstracts were fetched for 10 of them.

| # | Direction | Query | Total hits |
|---|---|---|---|
| I1 | 1 | `"cross-dataset" AND "intrusion detection" AND ("packet sequence" OR "packet length" OR "inter-arrival")` | 3 |
| I2 | 1 | `"cross-dataset" AND "intrusion detection" AND (LSTM OR transformer)` | 32 |
| I3 | 1 | `"generalization" AND "intrusion detection" AND "CIC-IDS2017" AND ("UNSW-NB15" OR "CSE-CIC-IDS2018")` | 8 |
| I4 | 1 | `"domain shift" AND "network intrusion detection" AND (packet OR sequence)` | 10 |
| I5 | 1 | `"MAWI" AND ("intrusion detection" OR "false positive" OR "false alarm") AND (supervised OR "deep learning")` | 5 |
| I6 | 1 | `"encrypted traffic" AND "intrusion detection" AND "packet length" AND "cross-dataset"` | **0** |
| I7 | 2 | `"open set" AND "intrusion detection" AND ("deep learning" OR LSTM OR transformer)` | 47 |
| I8 | 2 | `"zero-day" AND "intrusion detection" AND ("leave-one" OR "unseen attack") AND "CIC-IDS2017"` | 1 |
| I9 | 2 | `("out-of-distribution" OR "energy score" OR Mahalanobis) AND "network intrusion detection"` | 24 |
| I10 | 3 | `("self-supervised" OR "contrastive" OR "pre-training") AND "intrusion detection" AND ("packet length" OR "inter-arrival" OR metadata)` | 32 |
| I11 | 3 | `"foundation model" AND ("network traffic" OR "encrypted traffic") AND ("intrusion detection" OR "few-shot")` | 11 |
| I12 | 3 | `"masked" AND "pre-train" AND "network traffic" AND "packet" AND ("intrusion" OR "anomaly")` | 1 |
| I13 | 4 | `"adversarial" AND "intrusion detection" AND ("packet padding" OR "packet injection" OR "timing") AND ("problem space" OR "traffic space" OR realistic)` | 23 |
| I14 | 4 | `"adversarial" AND "network intrusion detection" AND (LSTM OR "sequence model" OR transformer) AND robustness` | 58 |
| I15 | 5 | `("rule extraction" OR "automata extraction" OR "signature generation") AND ("recurrent neural network" OR LSTM OR transformer) AND (intrusion OR "network traffic")` | 6 |
| I16 | 5 | `("explainable" OR XAI) AND "intrusion detection" AND ("decision tree" OR rules OR signatures) AND (distillation OR surrogate)` | 19 |
| I17 | LN | `"label noise" AND "intrusion detection" AND ("CIC-IDS2017" OR CICIDS2017)` | 2 |
| I18 | LN | `("labeling errors" OR "mislabeled") AND "intrusion detection dataset"` | **0** |

A 19th query, the very first test, was `cross-dataset intrusion detection packet sequence` without operators; it returned
2 hits.

## A.3 Round 2 – Google Scholar

- **Interface:** `scholar.google.com/scholar`, `as_ylo=2018`, first result page (10 hits) per query (script
  [docs/thesis_search/scholar_search.py](docs/thesis_search/scholar_search.py); raw output
  [scholar_results.md](docs/thesis_search/scholar_results.md)).
- **Result:** no CAPTCHA was triggered; about 115 hits screened by title and snippet.

| # | Direction | Query |
|---|---|---|
| G1 | 1 | `"cross-dataset" intrusion detection "packet sizes" "inter-arrival" sequence model generalization` |
| G2 | 1 | `cross-dataset generalization intrusion detection packet-level sequence LSTM transformer CIC-IDS2017 UNSW-NB15 raw packets` |
| G3 | 1 | `"MAWI" false alarm rate supervised intrusion detection trained on CIC-IDS2017` |
| G4 | 1 | `nPrint OR "FS-Net" cross-dataset intrusion detection domain shift packet sequence` |
| G5 | 2 | `"leave-one-attack-out" OR "leave one attack out" intrusion detection deep learning unknown attacks` |
| G6 | 2 | `energy score Mahalanobis out-of-distribution network intrusion detection benchmark unknown attacks` |
| G7 | 3 | `self-supervised pretraining packet length inter-arrival time direction sequences intrusion detection few-shot` |
| G8 | 3 | `MAWI pretraining traffic foundation model metadata packet sizes timing transfer` |
| G9 | 4 | `adversarial packet padding timing delay evasion sequence model versus flow features intrusion detection comparison` |
| G10 | 5 | `automata extraction OR regular expression extraction recurrent neural network network traffic signatures intrusion` |
| G11 | LN | `CIC-IDS2017 label noise attacker traffic outside attack windows false positives` |
| G12 | repr. | `flow2sentence OR "traffic transcription" OR "network flows as sentences" LSTM intrusion detection` |

Follow-up lookups:
- Exact-title searches for *Are Existing OOD Techniques Suitable for NIDS?* and *Time-Robust Evaluation for Multi-Dataset
  Intrusion Detection* (TRACER).
- arXiv API lookups of 2609.36039, 2610.07386, 2610.27456 and 2601.10180.

## A.4 Gap matrix – found vs. not found

The **found** column lists the closest existing work; **not found** lists what the searches did not turn up, which is the
candidate gap. Reference keys point to Appendix B.

| Direction | Aspect searched | Found (closest work) | Not found (gap) |
|---|---|---|---|
| 1 | Flow features lose performance across datasets | Many: [Dho20], [Apr22], [Lay23a], [Lay23b], [Sar21], [Can24], [Kil26], [Kha26], [Sud26a], [Sud26b] | – (well established; do **not** claim) |
| 1 | Sequence models across datasets | On NetFlow records or windows: [Cor21], [Lua26] (NF3, Transformer/LSTM/1D-CNN), [McC26] (TRACER, 7 corpora), [Say26] (NetFlow 1D-CNN/LSTM) | Sequence models on **per-packet** size, gap and direction representations tested across datasets |
| 1 | Packet-level representation compared across datasets | Graph representations [Wan24]; encrypted-traffic classification across datasets with packet-length sequences (FS-Net-style baselines in [Zha25b], [Wan26b]; not IDS) | **Symbolic transcription vs. structured tokens vs. raw series vs. flow features** for IDS transfer (I6 = 0 hits) |
| 1 | Which encoding choices transfer (alphabet, timing, adaptive bins) | Temporal NetFlow features help in-dataset [Lua26]; temporal shortcuts tied to capture schedules [McC26] | Ablation of **encoding choices** of symbolic representations under shift |
| 1 | MAWI false-alarm rate of a supervised NIDS trained on synthetic data | MAWI used for pretraining or background traffic: [Fu25], [Jal22], NetAgent [Fu26], NetLexicon [Gao26]; MAWILab [Fon10] | **False-alarm rate on MAWI** of models trained on CIC-IDS2017 (I5, G3: no hit) |
| 1 | Corrected CIC-IDS2017 benchmarks | [Eng21], [Lan22], [Liu22], [Xin26] (tabular), [Can24] (tabular, across datasets) | Corrected labels combined with packet-sequence models across datasets |
| 2 | Open-set NIDS | Many: [Cru17], [Bay23], [Art25], [Thi26], [Din26], [Kha26b], [Wu26], [Ngu26], [Qu26] (payload-free) | – |
| 2 | Comparison of OOD scores (MSP, energy, Mahalanobis) for NIDS | [Cor23], [Din26], [Wu26], [Gul26] | Same comparison on **packet-metadata sequence models over T/S/R** |
| 2 | Holding out one attack class in turn | [Spa26], several 2026 papers (G5) | Combined with transfer across datasets on packet-sequence models |
| 3 | Pretraining on packet bytes | [Lin22] ET-BERT, [Zha23] YaTC, [Zho25] TrafficFormer, [Wan24b] NetMamba, [Che25] MIETT | – |
| 3 | Pretraining on metadata | netFound [Bel23], Janus [Che26], [Tow26], TP-Net [Yao26], Odysseus [Don26], NetLexicon [Gao26] (MAWI), GCP [Arc26] | Only narrow combinations remain; area crowded, so **dropped** |
| 3 | Critiques of traffic foundation models | [Bel25], [Zha25], [Wan26a] | – |
| 4 | Timing and padding evasion of NIDS | TANTRA [Sha22], [Ven22], FlowUAP [Gon26], NetGuise [Wu26b], [Han21], Amoeba [Liu23] | **Same constrained attacker against T, S, R and F** (controlled comparison of representations) |
| 5 | Rules and automata from DL models in security | [Wei18], Trustee [Jac22], DeepAID [Han21b], Metis [Men20], [Wan25] (CICFlowMeter rules), PS-GRNN [Adh26] | **Regex or automaton signatures distilled from sequence models over symbolic flow transcriptions** |
| LN | CIC-IDS2017 label errors | [Eng21], [Lan22], [Liu22], [Flo24], [Xin26], IDS2Eval [Rel26] | **Model false alarms used as detector** of attacker traffic outside the attack windows (to be checked against [Rel26]) |
| Repr. | flow2sentence-style "flows as sentences" | Only the preceding TU Wien projects (Kálnay 2021, Marksfeld 2021); G12 returned no matching work | Symbolic flow sentences are unusual in the literature, which helps the novelty of T and S |

## A.5 Log of the novelty ratings

| Direction | Round 1 (agents) | Round 2 (IEEE Xplore and Scholar) | Main reason for the change | Decision |
|---|---|---|---|---|
| 1 Generalisation across datasets | medium-high | **medium** | [Lua26] *Time Matters* and [McC26] TRACER compare sequence and tabular models across datasets (NetFlow or window level) | **Core** |
| 2 Unseen attacks (open set) | medium-high | **low-medium** | [Cor23] and many 2026 open-set NIDS papers compare OOD scores | Second axis (option A) |
| 3 Self-supervised pretraining | high | **low-medium, high risk** | 2026 metadata pretraining papers ([Che26], [Tow26], [Yao26], [Gao26] on MAWI, [Arc26]) | **Dropped** |
| 4 Problem-space evasion | medium-high | **medium** | [Sha22], [Ven22], [Gon26], [Wu26b] already do timing and padding evasion | Second axis (option B) |
| 5 Explanations into signatures | medium-high | **medium** | Rule extraction exists, but on tabular features ([Wan25]) | Optional |
| Label noise via false alarms | low-medium (audit) / medium-high (method) | **medium** | [Xin26], [Rel26] relabel CIC-IDS2017 | Separate workshop paper |

## A.6 Limitations of the protocol

- Only the first page per query was screened: 25 records on IEEE Xplore, 10 on Google Scholar.
- ACM DL, Springer, Elsevier and MDPI were not searched directly; they were reached through Google Scholar only. MDPI
  search returned HTTP 403.
- Paywalled full texts were not read; judgements rely on titles, abstracts and snippets.
- Semantic Scholar and DBLP were rate-limited or blocked during Round 1.
- Some 2026 items are theses or preprints: TRACER (ProQuest), IDS2Eval (SSRN), several arXiv papers. They may change.
- **Unverified:** xNIDS (USENIX Security 2023) was cited by another paper but could not be retrieved. One arXiv listing
  (AEGIS, arXiv:2604.02149) was excluded as implausible.
- "Not found" means not found with these queries; it is not proof of absence.

---

# Appendix B – References of the research-gap check

DOIs and arXiv IDs as retrieved. Entries without a DOI were found via Google Scholar only; verify them before citing.

**Datasets and base references**
- [Sha18] I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. Toward generating a new intrusion detection dataset and intrusion traffic characterization. ICISSP 2018. doi:10.5220/0006639801080116
- [Mou15] N. Moustafa, J. Slay. UNSW-NB15: a comprehensive data set for network intrusion detection systems. MilCIS 2015. doi:10.1109/MilCIS.2015.7348942
- [Gar14] S. García, M. Grill, J. Stiborek, A. Zunino. An empirical comparison of botnet detection methods (CTU-13). Computers & Security, 2014. doi:10.1016/j.cose.2014.05.011
- [Fon10] R. Fontugne, P. Borgnat, P. Abry, K. Fukuda. MAWILab: combining diverse anomaly detectors for automated anomaly labeling and performance benchmarking. ACM CoNEXT 2010. doi:10.1145/1921168.1921179
- [Axe00] S. Axelsson. The base-rate fallacy and the difficulty of intrusion detection. ACM TISSEC, 2000. doi:10.1145/357830.357849
- [Kal21] A. Kálnay. TCP/IP communication flows into sentence-like transcriptions. Interdisciplinary project, TU Wien, 2021.
- [Mar21] A. Marksfeld. Attack detection in transcriptions of TCP/IP communication flows with text-mining techniques. Interdisciplinary project, TU Wien, 2021.

**Direction 1 – generalisation across datasets**
- [Dho20] L. D'hooge, T. Wauters, B. Volckaert, F. De Turck. Inter-dataset generalization strength of supervised machine learning methods for intrusion detection. JISA, 2020. doi:10.1016/j.jisa.2020.102564
- [Dho23] L. D'hooge et al. Characterizing the impact of data-damaged models on generalization strength in intrusion detection. J. Cybersecurity & Privacy, 2023. doi:10.3390/jcp3020008
- [Apr22] G. Apruzzese, L. Pajola, M. Conti. The cross-evaluation of machine learning-based network intrusion detection systems. IEEE TNSM, 2022. doi:10.1109/TNSM.2022.3157344
- [Lay23a] S. Layeghy, M. Portmann. Explainable cross-domain evaluation of ML-based network intrusion detection systems. Computers & Electrical Engineering, 2023. doi:10.1016/j.compeleceng.2023.108692
- [Lay23b] S. Layeghy, M. Baktashmotlagh, M. Portmann. DI-NIDS: domain invariant network intrusion detection system. Knowledge-Based Systems, 2023. doi:10.1016/j.knosys.2023.110626
- [Sar21] M. Sarhan, S. Layeghy, M. Portmann. Towards a standard feature set for network intrusion detection system datasets. Mobile Networks and Applications, 2021. doi:10.1007/s11036-021-01843-0
- [Ver21] M. Verkerken et al. Towards model generalization for intrusion detection: unsupervised machine learning techniques. JNSM, 2021. doi:10.1007/s10922-021-09615-7
- [Can24] M. Cantone, C. Marrocco, A. Bria. Machine learning in network intrusion detection: a cross-dataset generalization study. IEEE Access, 2024. doi:10.1109/ACCESS.2024.3472907
- [Cor21] A. Corsini, S. J. Yang, G. Apruzzese. On the evaluation of sequential machine learning for network intrusion detection. ARES 2021. doi:10.1145/3465481.3470065
- [Lua26] M. Luay, S. Layeghy, N. Noorbin, M. Sarhan. Time matters: temporal NetFlow features for ML-based network intrusion detection. IEEE Access, 2026. doi:10.1109/ACCESS.2026.3688204
- [McC26] K. A. McCleary. Time-robust evaluation for multi-dataset intrusion detection reveals temporal shortcuts and strong baselines (TRACER). Thesis, 2026 (ProQuest). **No DOI; verify.**
- [Say26] M. Sayem et al. Cross-dataset evaluation of 1D-CNN and LSTM architectures for robust network intrusion detection. IEEE TENSYMP 2026. doi:10.1109/TENSYMP68909.2026.11704085
- [Ala26] D. Alalisalem et al. Cross-dataset generalization in intrusion detection systems using transfer learning. IEEE Access, 2026. doi:10.1109/ACCESS.2026.3700037
- [Kil26] C. Kılıç, G. Şengül. SHAP-guided feature selection for cross-dataset generalization in network intrusion detection systems. IEEE Access, 2026. doi:10.1109/ACCESS.2026.3703481
- [Kha26] A. U. Khan. Leakage-aware IDS evaluation under unseen attacks and cross-dataset shift. IEEE IAICT 2026. doi:10.1109/IAICT71158.2026.11620817
- [Sud26a] D. Sudyana, W. Y. Xuan, L. D'hooge, R.-H. Hwang. Beyond retraining: source-free adaptation for generalizable intrusion detection. IEEE ICC 2026. doi:10.1109/ICC59461.2026.11588023
- [Sud26b] D. Sudyana et al. Bridging training–deployment gap in intrusion detection with source-free domain adaptation. IEEE TNSM, 2026. doi:10.1109/TNSM.2026.3723866
- [Onu26] M. O. Onuorah, Y. Sun, D. Mashao. Toward generalization and interpretable deep learning-based IDS for heterogeneous network environments. IEEE Access, 2026. doi:10.1109/ACCESS.2026.3675887
- [Wan24] M. Wang, N. Yang, N. Weng. K-GetNID: knowledge-guided graphs for early and transferable network intrusion detection. IEEE TIFS, 2024. doi:10.1109/TIFS.2024.3431932
- [Ple25] B. Pletzer, J. Mottok. Efficient end-to-end intrusion detection with packet and flow-level Mamba sequence models. Cyber-AI 2025. doi:10.1109/Cyber-AI66431.2025.11233569
- [Liu19] C. Liu, L. He, G. Xiong, Z. Cao, Z. Li. FS-Net: a flow sequence network for encrypted traffic classification. IEEE INFOCOM 2019. doi:10.1109/INFOCOM.2019.8737507
- [Hol21] J. Holland, P. Schmitt, N. Feamster, P. Mittal. New directions in automated traffic analysis (nPrint). ACM CCS 2021. doi:10.1145/3460120.3484758
- [Mir18] Y. Mirsky, T. Doitshman, Y. Elovici, A. Shabtai. Kitsune: an ensemble of autoencoders for online network intrusion detection. NDSS 2018. doi:10.14722/ndss.2018.23204
- [Fu25] C. Fu, Q. Li, E. Bertino, K. Xu. Training with only 1.0‰ samples: malicious traffic detection via cross-modality feature fusion. ACM CCS 2025. **DOI not retrieved.**
- [Jal22] K. A. Jallad. FastPacket: towards pre-trained packets embedding based on FastText for next-generation NIDS. arXiv:2209.14727, 2022.
- [Fu26] H. Fu, D. Song, P. Gao. NetAgent: multi-task agentic network traffic analysis made practical. arXiv:2610.07386, 2026.
- [Zha25b] Z. Zhang et al. Encrypted malicious traffic detection using multi-instance learning. Springer conference, 2025. **Verify.**
- [Wan26b] H. Wang et al. Generating adversarial network traffic via multi-model guided adversarial diffusion. IEEE Trans., 2026. **Verify.**
- [Wan26a] C. Wang, X. Xie, T. Wang, Y. Cui. Bias in the shadows: explore shortcuts in encrypted network traffic classification. arXiv:2601.10180, 2026.
- [Ver26] M. Verkerken, L. D'hooge, B. Volckaert, F. De Turck, G. Apruzzese. ConCap: practical network traffic generation for (ML- and) flow-based IDS. IEEE SaTML 2026. doi:10.1109/SaTML68715.2026.00051
- [Cat23] M. Catillo, A. Pecchia, U. Villano. Machine learning on public intrusion datasets: academic hype or concrete advances in NIDS? IEEE/IFIP DSN-S 2023. doi:10.1109/DSN-S58398.2023.00038
- [Apr23] G. Apruzzese, P. Laskov, J. Schneider. SoK: pragmatic assessment of machine learning for network intrusion detection. IEEE EuroS&P 2023. doi:10.1109/EuroSP57164.2023.00042
- [Apr26] G. Apruzzese. SoK: reshaping research on network intrusion detection systems. ACM AsiaCCS 2026. doi:10.1145/3779208.3807488

**Corrected CIC-IDS2017, label noise, pitfalls**
- [Eng21] G. Engelen, V. Rimmer, W. Joosen. Troubleshooting an intrusion detection dataset: the CICIDS2017 case study. IEEE SPW 2021. doi:10.1109/SPW53761.2021.00009
- [Lan22] M. Lanvin et al. Errors in the CICIDS2017 dataset and the significant differences in detection performances it makes. CRiSIS 2022 (LNCS 2023). doi:10.1007/978-3-031-31108-6_2
- [Liu22] L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen. Error prevalence in NIDS datasets: a case study on CIC-IDS-2017 and CSE-CIC-IDS-2018. IEEE CNS 2022. doi:10.1109/CNS56114.2022.9947235
- [Flo24] R. Flood, G. Engelen, D. Aspinall, L. Desmet. Bad design smells in benchmark NIDS datasets. IEEE EuroS&P 2024. doi:10.1109/EuroSP60621.2024.00042
- [Arp22] D. Arp et al. Dos and don'ts of machine learning in computer security. USENIX Security 2022.
- [Xin26] Y. Xin, B. Goseland, M. Rahouti. Multi-class, multi-tier network intrusion detection: a comprehensive and reproducible benchmark. arXiv:2609.36039, 2026.
- [Rel26] R. Relapanawa. IDS2Eval: a falsification-oriented framework for auditing machine-learning intrusion detection benchmarks. SSRN 7610687. **Verify.**
- [Din25] J. Ding et al. NoiseGuard: a three-pronged solution to malicious traffic detection under label noise and class imbalance. IJCNN 2025. doi:10.1109/IJCNN64981.2025.11228174
- [Men26] Q. Meng, Q. Yuan, M. Shen, S. Lu. Fine-grained detection and analysis of unknown encrypted malicious traffic from mixed noisy labels. IEEE TDSC, 2026. doi:10.1109/TDSC.2026.3697849

**Direction 2 – open set and unknown attacks**
- [Cru17] S. Cruz, C. Coleman, E. M. Rudd, T. E. Boult. Open set intrusion recognition for fine-grained attack categorization. IEEE HST 2017. arXiv:1703.02244
- [Hin20] H. Hindy et al. Utilising deep learning techniques for effective zero-day attack detection. arXiv:2006.15344, 2020.
- [Bay23] G. Baye, P. Silva, A. Broggi, L. Fiondella. Performance analysis of deep-learning based open set recognition algorithms for network intrusion detection systems. IEEE/IFIP NOMS 2023. doi:10.1109/NOMS56928.2023.10154410
- [Bay24] G. Baye et al. varMax: towards confidence-based zero-day attack recognition. MILCOM 2024. doi:10.1109/MILCOM61039.2024.10773707
- [Cor23] A. Corsini, S. J. Yang. Are existing out-of-distribution techniques suitable for network intrusion detection? IEEE CNS 2023. doi:10.1109/CNS59707.2023.10288685
- [Art25] M. P. Arthur, G. Ramachandran, K. Sood, P. Kaarthik. Empirical study of hierarchical intrusion detection systems for unknown attacks. IEEE TNSM, 2025. doi:10.1109/TNSM.2025.3600378
- [Thi26] M.-T. T. Thi, M. Gurusamy. Multi-dimensional cross-granularity open-set network intrusion detection. IEEE TNSM, 2026. doi:10.1109/TNSM.2026.3693141
- [Din26] G. Dinesh, V. K. Kolil, D. Rajeev, K. Achuthan. DA-DCC-IDS: trustworthy open-set IoT intrusion detection under temporal and device uncertainty. IEEE Access, 2026. doi:10.1109/ACCESS.2026.3732976
- [Kha26b] N. Khan, J. Ma, D. Tang, S. A. Chaudhry. ProtoWave-Open: knownness calibrated prototype and energy meta-ensemble for zero-day intrusion detection. IEEE IoT Journal, 2026. doi:10.1109/JIOT.2026.3714863
- [Cir26] E. Cirillo et al. HiNeS-IDS: hierarchical neural selective intrusion detection system. MLISE 2026. doi:10.1109/MLISE70044.2026.11607567
- [Wu26] X. Wu, P. Wang, Y. Song, X. Wang. OpenTriIDS: confidence-guided open-set intrusion triage for unknown attack detection in IoT devices. Sensors, 2026. **Verify DOI.**
- [Gul26] L. Gulappagol et al. Uncertainty-aware rejection of unknown attacks in MQTT networks via class-conditional conformal calibration in embedding space. IEEE conference, 2026. **Verify.**
- [Ngu26] T. T. Nguyen, M. Park. MaGOS-IDS: a Mahalanobis-enhanced OpenMax method for GNN-based intrusion detection. Electronics, 2026. **Verify DOI.**
- [Qu26] Y. Qu et al. SepSpace: payload-free open-set network traffic classification via supervised contrastive representation learning and prototype-radius rejection. Cybersecurity (Springer), 2026. **Verify DOI.**
- [Spa26] A. Spanos, I. Kantzavelou. Evaluating ML-based intrusion detection systems: the illusion of model efficacy. arXiv:2609.02469, 2026.
- [Far23] U. Farrukh et al. Detecting unknown attacks in IoT environments: an open set classifier for enhanced network intrusion detection. arXiv:2309.09906, 2023.
- [Wu24] J. Wu et al. Open set dandelion network for IoT intrusion detection. ACM TOIT, 2024. arXiv:2311.11249
- [Fan25] Fang, Xie. Unknown intrusion traffic detection method based on unsupervised learning and open-set recognition. Scientific Reports, 2025. doi:10.1038/s41598-025-01084-1

**Direction 3 – self-supervised pretraining and traffic foundation models**
- [Lin22] X. Lin et al. ET-BERT: a contextualized datagram representation with pre-training transformers for encrypted traffic classification. WWW 2022. doi:10.1145/3485447.3512217
- [Zha23] R. Zhao et al. Yet another traffic classifier (YaTC). AAAI 2023. doi:10.1609/aaai.v37i4.25674
- [Zho25] G. Zhou et al. TrafficFormer. IEEE S&P 2025. doi:10.1109/SP61157.2025.00102
- [Wan24b] T. Wang et al. NetMamba. arXiv:2405.11449, 2024.
- [Che25] X. Chen et al. MIETT: multi-instance encrypted traffic transformer. AAAI 2025. doi:10.1609/aaai.v39i15.33748
- [He20] H. He, Z. Yang, X. Chen. PERT: payload encoding representation from transformer. ITU Kaleidoscope 2020. doi:10.23919/ITUK50268.2020.9303204
- [Li24] Q. Li et al. Lens: a knowledge-guided foundation model for network traffic. arXiv:2402.03646, 2024.
- [Li24b] Towards a graph-based foundation model for network traffic analysis. arXiv:2409.08111, 2024.
- [Bel23] R. Beltiukov et al. netFound: principled design for network foundation models. arXiv:2310.17025.
- [Bel25] R. Beltiukov et al. Demystifying network foundation models. NeurIPS 2025. doi:10.52202/085713-4769
- [Zha25] Y. Zhao, G. Dettori, M. Boffa, L. Vassio, M. Mellia. The sweet danger of sugar: debunking representation learning for encrypted traffic classification. ACM SIGCOMM 2025. doi:10.1145/3718958.3750498
- [Arc26] Arcos-Argudo, Bojorque, Galarza. Graph-contrastive pretraining for payload-free encrypted-traffic intrusion detection: cross-dataset OOD transfer with frozen artifacts (GCP). Algorithms, 2026. doi:10.3390/a19050389
- [Che26] K. Chen et al. Janus: heterogeneous contrastive pre-training for encrypted traffic detection in IoT environments. IEEE IoT Journal, 2026. **Verify DOI.**
- [Tow26] M. S. Towhid, N. Shahriar. Encrypted network traffic classification using generative and contrastive self-supervised learning. IEEE Transactions on Networking, 2026. **Verify DOI.**
- [Yao26] X. Yao, Y. Feng, Q. Wang. TP-Net: self-supervised pretrained network traffic representations for few-shot threat detection in IoT and sensor networks. Sensors, 2026. **Verify DOI.**
- [Don26] W. Dong et al. Odysseus: a context-level pre-training framework for out-of-distribution encrypted traffic classification. IEEE/ACM conference, 2026. **Verify.**
- [Gao26] X. Gao et al. NetLexicon: learning discrete behavioral representations for encrypted web traffic analysis. arXiv, 2026. **Verify ID.**
- [Nak24] M. Nakıp, E. Gelenbe. Online self-supervised deep learning for intrusion detection systems. IEEE TIFS, 2024. doi:10.1109/TIFS.2024.3402148
- [Ste25] K. Stein et al. Packet inspection transformer: a self-supervised journey to unseen malware detection with few samples. IEEE Access, 2025. doi:10.1109/ACCESS.2025.3632207
- [Shr25] R. K. Sharma et al. Self-supervised representation learning for zero-day attack detection in encrypted network traffic. iCONECCT 2025. doi:10.1109/iCONECCT67014.2025.11470104
- [May26] S. Mayhoub et al. Talk like a packet: rethinking network traffic analysis with transformer foundation models. IEEE Communications Magazine, 2026. doi:10.1109/MCOM.001.2500414

**Direction 4 – adversarial robustness**
- [Apr21] G. Apruzzese et al. Modeling realistic adversarial attacks against network intrusion detection systems. ACM DTRAP, 2021. doi:10.1145/3469659
- [Apr23b] G. Apruzzese et al. "Real attackers don't compute gradients": bridging the gap between adversarial ML research and practice. IEEE SaTML 2023. doi:10.1109/SaTML54575.2023.00031
- [Han21] D. Han et al. Evaluating and improving adversarial robustness of machine learning-based network intrusion detectors. IEEE JSAC, 2021. doi:10.1109/JSAC.2021.3087242
- [She21] R. Sheatsley et al. On the robustness of domain constraints. ACM CCS 2021. arXiv:2105.08619
- [Che22] A. Chernikova, A. Oprea. FENCE: feasible evasion attacks on neural networks in constrained environments. ACM TOPS, 2022. doi:10.1145/3544746
- [Zol22] D. Zolbayar et al. Generating practical adversarial network traffic flows using NIDSGAN. arXiv:2203.06694, 2022.
- [Sha22] Y. Sharon, D. Berend, Y. Liu, A. Shabtai. TANTRA: timing-based adversarial network traffic reshaping attack. IEEE TIFS, 2022. doi:10.1109/TIFS.2022.3201377
- [Ven22] A. Venturi, C. Zanasi, M. Marchetti, M. Colajanni. Robustness evaluation of network intrusion detection systems based on sequential machine learning. IEEE NCA 2022. doi:10.1109/NCA57778.2022.10013643
- [Liu23] D. Liu, Y. Diallo, P. Patras. Amoeba: circumventing ML-supported network censorship via adversarial reinforcement learning. Proc. ACM Networking (CoNEXT), 2023. doi:10.1145/3629131
- [Cat23b] M. Catillo, A. Del Vecchio, A. Pecchia, U. Villano. A case study with CICIDS2017 on the robustness of machine learning against adversarial attacks in intrusion detection. ARES 2023. doi:10.1145/3600160.3605031
- [Gon26] Z. Gong et al. FlowUAP: evading network intrusion detection systems with type-specific universal adversarial perturbations. IEEE TIFS, 2026. doi:10.1109/TIFS.2026.3737644
- [Wu26b] B. Wu, D. M. Divakaran, M. Gurusamy. NetGuise: adversarial traffic generation for early-stage classifier evasion. arXiv:2610.27456, 2026.
- [He26] K. He et al. Liuer Mihou: a practical grey-box adversarial attack against anomaly-based NIDS. IEEE TNSM, 2026. **Verify DOI.**
- [Ala26b] H. A. Alatawi. Adversarial evasion in machine-learning-based network intrusion detection: a systematic review, threat modeling, and research roadmap. IEEE Access, 2026. doi:10.1109/ACCESS.2026.3720554
- [Ver26b] M. Verkerken et al. "What is the problem space?" Defining host-space adversarial perturbations against NIDS. arXiv, 2025/26. **Verify ID.**
- [Puj21] D. Pujol-Perich et al. Unveiling the potential of GNNs for robust intrusion detection. arXiv:2107.14756, 2021.
- [Sir18] P. Sirinam, M. Imani, M. Juarez, M. Wright. Deep fingerprinting. ACM CCS 2018. doi:10.1145/3243734.3243768
- [Rah20] M. S. Rahman et al. Tik-Tok: the utility of packet timing in website fingerprinting attacks. PoPETs, 2020. doi:10.2478/popets-2020-0043
- [Nas20] M. Nasr, A. Bahramali, A. Houmansadr. Blind adversarial network perturbations. arXiv:2002.06495, 2020.

**Direction 5 – explanations, rules and signatures**
- [Wei18] G. Weiss, Y. Goldberg, E. Yahav. Extracting automata from recurrent neural networks using queries and counterexamples. ICML 2018. arXiv:1711.09576
- [Men20] Z. Meng et al. Interpreting deep learning-based networking systems (Metis). ACM SIGCOMM 2020. doi:10.1145/3387514.3405859
- [Guo18] W. Guo et al. LEMNA: explaining deep learning based security applications. ACM CCS 2018. doi:10.1145/3243734.3243792
- [War20] A. Warnecke, D. Arp, C. Wressnegger, K. Rieck. Evaluating explanation methods for deep learning in security. IEEE EuroS&P 2020. arXiv:1906.02108
- [Han21b] D. Han et al. DeepAID: interpreting and improving deep learning-based anomaly detection in security applications. ACM CCS 2021. doi:10.1145/3460120.3484589
- [Jac22] A. S. Jacobs et al. AI/ML for network security: the emperor has no clothes (Trustee). ACM CCS 2022. doi:10.1145/3548606.3560609
- [Nad23] A. Nadeem et al. SoK: explainable machine learning for computer security applications. IEEE EuroS&P 2023. doi:10.1109/EuroSP57164.2023.00022
- [Wan25] X. Wang, H. Miao, Z. Li, W. Wang. Towards automatic rule extraction for intrusion detection with explainable AI. IJCNN 2025. doi:10.1109/IJCNN64981.2025.11228580
- [Adh26] V. S. Adharsh et al. PS-GRNN: a protocol-state-gated recurrent neural network for interpretable intrusion detection. Springer conference, 2026. **Verify.**
- [Wan21] Z. Wang et al. Themis: ambiguity-aware network intrusion detection based on symbolic model comparison. ACM CCS 2021. **DOI not retrieved.**
- [New05] J. Newsome, B. Karp, D. Song. Polygraph: automatically generating signatures for polymorphic worms. IEEE S&P 2005. doi:10.1109/SP.2005.15
- [Kim04] H.-A. Kim, B. Karp. Autograph: toward automated, distributed worm signature detection. USENIX Security 2004.