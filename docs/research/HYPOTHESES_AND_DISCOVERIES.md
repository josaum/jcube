# Engineering Lab Notebook — Hypotheses, Spikes, Discoveries & Negative Results

**Status:** Active Living Lab Notebook
**Snapshot Anchor:** `2026-12-13` · Commit `b1f7542`
**Companion Docs:** [SOTA Literature Hub](SOTA_LITERATURE.md) · [Lessons Learned](../engineering/LESSONS_LEARNED.md) · [Invariants](../engineering/INVARIANTS.md) · [Tech Debt](../engineering/TECH_DEBT.md)

> **Epistemic Hygiene Rule:** Ideas, untested hypotheses, synthetic/proxy results, production measurements, and negative results MUST NEVER be conflated. Every quantitative claim below cites its exact source document and sample scope verbatim.

---

## 1. Ideas & Curiosities Inbox *(Untested — Zero Claims)*

Parking lot for raw questions and curiosities before promotion to a falsifiable `HYP-NNN` or timeboxed spike:

- **CUR-001 (SPOT Anomaly-Excluding Ring Buffer):** Could excluding flagged anomalies from the rolling `W = 500` EVT ring buffer (inspired by Siffer et al. SPOT) recover point-wise AUC on sustained SMD anomaly plateaus (`machine-2-2`, 11.95% anomalies) without sacrificing the calibrated `6.30%` mean flag rate and `98.3%` incident recall? *(Promotable from [`HYP-007`](#hyp-007) limitation into `v0.8.0+` spike.)*
- **CUR-002 (Pure-Rust `jcube-fit` vs. Legacy PyTorch V6 DDP at Hospital Scale):** At what edge count does pure-Rust keyed CPU graph training (`rust/src/learning.rs`, `jcube-fit`) outperform or economically supersede multi-GPU PyTorch TKG training (`TD-010`) on downstream admission-truncated probes (`TD-009`)?
- **CUR-003 (Intrinsic-Dimension Adaptive Regularization — UR-JEPA):** Does selecting between `WeakSIGReg`, `NormReg`, `SACReg`, and `SubSIGReg` by measured intrinsic dimension (`docs/SOTA_2026.md:136`) avoid the cosine link-ranking vs. isotropy conflict observed in [`HYP-004`](#hyp-004)?
- **CUR-004 (Admission-Time Truncation Gap Quantification):** How much of V5's historical `0.690` Glosa AUC and `6.86d` LOS MAE (`TD-009`, `LL-009`) survives once embeddings are strictly recomputed from edges `<= t_admission` (`INV-007`)?

---

## 2. Falsifiable Hypotheses (`HYP-001`–`HYP-008`)

Every hypothesis follows the strict falsifiable format:
> **We believe that** `<change / mechanism>` **will result in** `<measurable effect>`. **We will know this is true when** `<predeclared quantitative threshold & scope>`.

### `HYP-001`
- **Hypothesis:** *We believe that* adding auxiliary graph-reconstruction losses (`edge_type_pred`, `link_pred`) in V5 epoch 2 *will result in* stronger downstream hospital TKG representations. *We will know this is true when* V5 epoch-2 probes beat epoch-1 baselines (Glosa AUC `> 0.690`, LOS MAE `< 6.86d`, Anomaly top-z `> 28.34`).
- **Status / Verdict:** `Closed` — **Falsified** (`2026-03-23`)
- **Empirical Evidence & Citation:** Every downstream metric degraded at epoch 2: Glosa AUC `0.690 → 0.674` (`-2.4%`), LOS MAE `6.86d → 6.93d` (`+1.0%`), Anomaly top-z `28.34 → 25.12` (`-11.3%`), Semantic search `0.920 → 0.891` (`-3.2%`). Source: [`docs/V5_POSTMORTEM.md`](../V5_POSTMORTEM.md) (`lines 90–112`) → graduated to [`LL-001`](../engineering/LESSONS_LEARNED.md#ll-001).

### `HYP-002`
- **Hypothesis:** *We believe that* adding BiJEPA's bidirectional cycle-consistency + `NormReg` to JEPA training *will result in* improved out-of-distribution generalization without hurting in-distribution accuracy. *We will know this is true when* held-out synthetic cross-system dynamics MSE improves across seeds AND production V6.3 probes beat Glosa AUC `0.690` / LOS MAE `6.86d`.
- **Status / Verdict:** `Open` — **Partially Validated (Synthetic) / Open (Production V6.3)** (`2026-07-24`)
- **Empirical Evidence & Citation:** Synthetic CPU A/B ([`examples/bijepa_ab_benchmark.py`](../../examples/bijepa_ab_benchmark.py), 5 seeds, dim 16, spectral radius ~`0.95`, noise `0.05`, torch `2.13`): Cross-system held-out MSE improved `0.1969 ± 0.1278` → **`0.1852 ± 0.1243`** (**5/5 seed wins**); Same-system future windows `0.0141 ± 0.0021` vs `0.0143 ± 0.0019` (2/5 tie). Explicitly scoped as library-scale evidence only — production V6.3 GPU run (`cycle_weight ≈ 0.1`, probe-gated) remains open. Source: [`docs/SOTA_2026.md`](../SOTA_2026.md) (`lines 73–122`).

### `HYP-003`
- **Hypothesis:** *We believe that* replacing V6's $O(N)$ node embedding table with a fixed-size hash codebook + frozen BGE ontology rows trained via two-neighborhood alignment MSE + `SIGReg` (v7 v1) *will result in* constant $O(1)$ parameter bytes while learning graph link structure. *We will know this is true when* parameter bytes remain invariant across graph sizes AND link AUC rises above initialization (`link_auc > init`).
- **Status / Verdict:** `Closed` — **Falsified / Withdrawn** (`2026-11-13`)
- **Empirical Evidence & Citation:** Constant parameter bytes (`40,960` bytes at 5 and 10 nodes) held, **but** link quality collapsed: doubled fixture `link_auc` dropped `0.617778 → 0.524444`; 2048-edge `GHO-BRADESCO` sample `link_auc = 0.527330`; stopped 12h cluster run `sample_link_auc = 0.469` at epoch 100. Objective withdrawn (`sigreg_statistic=3.171595` and `parameter_bytes=40960` retired). Sources: [`docs/v7-design.md`](../v7-design.md) (`lines 10–20`), [`docs/v7-quality.md`](../v7-quality.md) (`lines 29–48, 62–75`), [`docs/v7-log.md`](../v7-log.md) (`lines 3–10, 94–108`) → graduated to [`LL-005`](../engineering/LESSONS_LEARNED.md#ll-005).

### `HYP-004`
- **Hypothesis:** *We believe that* training v7 with typed temporal masked-edge completion (Attempt 2) at `sigreg_lambda = 0` *will result in* improved link AUC with $O(1)$ parameter bytes (`2,150,432` B), whereas adding isotropic `SIGReg` ($\lambda > 0$) *will result in* degraded cosine link ranking on larger graphs. *We will know this is true when* parameter bytes stay invariant across 5 to 20,550 nodes, `λ=0` beats init on held-out links, and `λ > 0` monotonically lowers 20,550-node AUC.
- **Status / Verdict:** `Closed` — **Mixed: Validated (in-sample, `O(1)` bytes & SIGReg conflict) / Falsified (10-node holdout)** (`2026-11-13`)
- **Empirical Evidence & Citation:** Parameter bytes remained invariant at `2,150,432` across 5, 10, 65, 85, and 20,550 nodes (`v7-design.md:223-224`). In-sample doubled fixture (seeds 42–57): init `0.4678` → trained `0.8789` (16/16 wins). On 20,550-node synthetic graph (batch 512, seed 42): `λ=0` AUC `0.7823` (eff. rank `14.90`, top singular energy `0.894`) monotonically dropped with `SIGReg` (`λ=0.001`: `0.6637`, `λ=0.01`: `0.6299`, `λ=0.05`: `0.5582`, eff. rank `28.78`, top energy `0.204`). **Holdout falsification:** on a 20% held-out split of the 10-node fixture (seed 42, 50 epochs), held-out link AUC remained `0.0` (both init & trained, 1 scored negative; positive cosine `-0.0133 → -0.3814`). Source: [`docs/v7-design.md`](../v7-design.md) (`lines 102–148, 274–359`).

### `HYP-005`
- **Hypothesis:** *We believe that* independently trained modality encoders paired on matched entity states *will result in* a shared Platonic representation enabling zero-target-label orthogonal transfer across modalities and hospitals. *We will know this is true when* matched-state alignment beats shuffled/same-observation controls on synthetic views AND clears predeclared directional transfer gates on real hospital EHR cohorts.
- **Status / Verdict:** `Closed` — **Validated (Synthetic) / Falsified (Hospital EHR — 3 consecutive benchmarks)**
- **Empirical Evidence & Citation:**
  - *Synthetic linear views* ([`examples/platonic_views.py`](../../examples/platonic_views.py), 5 seeds): Matched-state beat all 3 controls — Align RMSE `0.285 ± 0.020`, Checkpoint acc `93.4% ± 0.7 pp`, 16-label Transfer MAE `0.532 ± 0.061` vs Same-obs `1.723`, Wrong-ckpt `0.690`, Shuffled `1.490` ([`docs/platonic-representation.md`](../platonic-representation.md), `lines 71–82`).
  - *Hospital 285-row pilot:* Failed directional check; matched transfer MAE `4.57d` / `5.80d` worse than median baseline `4.11d` ([`docs/platonic-hospital.md`](../platonic-hospital.md), `lines 77–89`).
  - *22,342-row GRU JEPA:* All 4 predeclared gates **FAIL** ([`docs/platonic-hospital-jepa.md`](../platonic-hospital-jepa.md), `lines 107–115`).
  - *HyperPlatonicEncoder:* All 6 predeclared gates **FAIL** — zero-shot CNU→BRADESCO blocked by missing-table schema shift (`0.0%` device & `0.0%` intervention in BRADESCO vs `78.6%` / `99.7%` in CNU), and `raw_bow_b` (`0.716`) beat HP-JEPA (`0.656`), though ZCA regularization (`ZCA_REG=1.0`) fixed `@128` transfer MAE collapse (`5.319/5.373` → `4.278/4.270d`, beating `4.325d` median) ([`docs/hyper-platonic-encoder.md`](../hyper-platonic-encoder.md), `lines 101–119`).

### `HYP-006`
- **Hypothesis:** *We believe that* hospital LOS and billing distributions sit in Taleb's Extremistan (heavy-tailed / infinite-variance regimes) and combining causal volume counts with covariate-residualized JEPA EVT channels (`volume_augmented_evt_ensemble`) *will result in* improved tail-event ranking over raw event counts. *We will know this is true when* Hill $\alpha_{p95} < 2$ appears across major payers AND `ΔAUC > 0` across within-cohort and zero-shot cohorts.
- **Status / Verdict:** `Open (Zero-Shot CIs)` — **Validated (Extremistan & Within-Cohort) / Positive-Trend (Zero-Shot)**
- **Empirical Evidence & Citation:** Among top 15 LOS payers (`N = 3,570`–`237,208`), **8/15** sit in `extremistan_infinite_variance` (Hill $\alpha_{p95} < 2$, e.g., `PASA` $\alpha = 1.452$, `GOHOSP-CNU` $\alpha = 1.605$), **7/15** in `subexponential_fat_tail`, **0** in Mediocristan. In `GHO-PETROBRAS` (`N = 64,935`), `5.0%` radial-extreme admissions generate `40.47%` of `R$ 2.880B` billing. Residualized EVT lift achieved `ΔAUC > 0` in **6/6** cohorts (`+0.0105` to `+0.0987`): within-CNU LOS `+0.0167 [+0.0012, +0.0326]` (`p = 0.0600`), within-Petrobras billing `+0.0987 [-0.0061, +0.2080]` (`p = 0.0400`, `62.7%` weight on residualized JEPA channels); zero-shot targets were positive (`+0.0105` to `+0.0240`) with 95% CIs crossing zero (`p = 0.111–0.327`). Source: [`docs/fat-tail-multidimensional-audit.md`](../fat-tail-multidimensional-audit.md) (`lines 30–85, 162–186`) & [`docs/benchmarks/hospital-fat-tail-audit.json`](../benchmarks/hospital-fat-tail-audit.json).

### `HYP-007`
- **Hypothesis:** *We believe that* causal rolling EVT (`jcube_rolling_evt`, `W=500`, `stride=64`) *will result in* calibrated ~5% alarm budgets under non-stationary telemetry drift where static EVT explodes, while maintaining high incident recall. *We will know this is true when* mean flag rate stays near 5% (`<10%`) and incident recall exceeds `95%` on the SMD 6-machine non-point-adjusted benchmark.
- **Status / Verdict:** `Validated (Calibration & Recall) / Open Limitation (Sustained Plateaus)`
- **Empirical Evidence & Citation:** On SMD 6-machine non-point-adjusted benchmark ([`examples/public_anomaly_benchmark.py`](../../examples/public_anomaly_benchmark.py)): `jcube_rolling_evt` held **`6.30%`** mean flag rate (`5.14%–9.28%`) with **`98.3%`** incident recall (`55/56`) at **`6,405.6 ev/s`**, whereas `jcube_static_evt` spiked to `17.28%` mean (`52.64%` on `machine-1-1`) and `pca_static_evt` spiked to `26.66%` (`65.97%` on `machine-1-1`, `48.49%` on `machine-3-1`). Limitation discovered: sustained anomaly plateaus (`machine-2-2`, `11.95%` anomalies) contaminate the ring buffer, pulling point-wise AUC down (`0.4702` vs `0.6015` static) — motivating `CUR-001`. Source: [`docs/public-anomaly-benchmark.md`](../public-anomaly-benchmark.md) (`lines 16–48`).

### `HYP-008`
- **Hypothesis:** *We believe that* Empirical-Bayes James–Stein `ConditionalGPDHead` *will result in* stronger small-sample heavy-tail exceedance ranking across unseen hospitals than GBDT (`LightGBM`). *We will know this is true when* `gpd_raw_bow_p90` beats `lgbm_raw_bow_p90` on PhysioNet `eICU-CRD Demo 2.0.1` (`59` unseen test hospitals).
- **Status / Verdict:** `Closed` — **Validated (Supervised Tail Head) / Falsified (Tiny-Sample Unsupervised JEPA)**
- **Empirical Evidence & Citation:** On `eicu-crd-demo` (`n_probe = 192`, `test = 476` across 59 unseen US hospitals, `34` extreme ICU LOS `> 6.16d`): `gpd_raw_bow_p90` achieved **`0.6894 ± 0.0140`** AUC vs `lgbm_raw_bow_p90` `0.6077` (**`+0.0817`** gain). Conversely, `HyperPlatonicEncoder` (`n_enc = 681`) + 5-channel `fit_evt_ensemble` diluted `baseline_raw_event_count` (`ΔAUC = -0.0985` LOS, `-0.1897` mortality), establishing a clear empirical sample-size floor. Source: [`docs/public-anomaly-benchmark.md`](../public-anomaly-benchmark.md) (`lines 51–80`).

---

## 3. Timeboxed Spikes & Validated Discoveries

### Spike Rules (Mandatory)

1. **Single Question:** State one binary or quantitative question before writing a line of throwaway code.
2. **Strict Timebox:** Cap spikes at `2–8 hours` (or `<$5` on GPU via `--action smoke`).
3. **Throwaway Isolation:** Never merge spike code directly into `event_jepa_cube/` or `rust/src/`; promote only after clean re-implementation with tests and invariants.
4. **Mandatory Closeout:** Record every spike's outcome — positive OR negative — in this file before closing the session.

### Validated Discoveries Ledger

1. **V5 Data-Pipeline Dominance Discovery ([`docs/V5_POSTMORTEM.md`](../V5_POSTMORTEM.md), `lines 25–29, 50–76, 185–204`):** `source_db/` scoping eliminated `971` phantom cross-hospital edges on admission `#117926` and boosted anomaly top z-score by `+38%` (`20.54 → 28.34`); PyArrow C++ `pc.unique()`/`pc.index_in()` cut 165M-edge vocab dedup from `19 min` to `80s` (`14×`); `BGE-M3` cut 54K ontology encoding from `15 min` (Qwen 0.8B) to `30s`.
2. **V6.3 Pre-Flight Silent Bug Audit ([`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md), `lines 8–23`):** Caught 11 silent GPU-waste traps before paid H100 runs — including missing DDP wrapper on encoder, `TGNMemory` running under `no_grad`, Python `set` iteration nondeterministically switching `VL_TOTAL`/`VL_GLOSA`, and a no-op "strict causality" mask (`delta_t >= 0` always).
3. **24h Hospital Multi-Modality Coverage Feasibility Spike ([`docs/platonic-representation.md`](../platonic-representation.md), `lines 84–112`):** Read-only DuckDB query run *before* fitting any model proved only `2` admissions had `>= 2` notes and `>= 2` coded exams within 24h (`0` had both notes and selected vitals) — preventing wasted modeling cycles and redirecting to the day-7 / 72h structured multi-stream pilots.
4. **Black Swan Angular Simplex Archetypes ([`docs/fat-tail-multidimensional-audit.md`](../fat-tail-multidimensional-audit.md), `lines 62–85`):** On `GHO-PETROBRAS` (`N = 64,935`), upper-tail dependence rises from p95 to p99 for materials (`0.734 → 0.764`) and medications (`0.690 → 0.743`) while decoupling for LOS (`0.491 → 0.357`) and room (`0.549 → 0.410`); medication/material tail clusters hit `98.46%–99.37%` glosa vs `55.81%` for bed-only long stays.
5. **Pure-Rust Zero-Copy Arrow Kernel Performance ([`docs/ontology-and-rust-kernels.md`](../ontology-and-rust-kernels.md), `lines 13–17`; [`CHANGELOG.md`](../../CHANGELOG.md), `lines 42, 58`):** Pure-Rust `tailflow_score_table` reaches `2.61M rows/sec` with zero `torch`; Rayon `table_column_signatures` runs `0.34 ms/col` (`33.82 ms` on 100×10k).

---

## 4. Explicit Negative Results Ledger

*Mandatory — Never Hide Dead Ends.* Preserving falsified hypotheses, withdrawn runs, and failure regimes prevents future contributors or agents from repeating failed experiments:

1. **V5 Epoch-2 Multi-Loss Collapse ([`docs/V5_POSTMORTEM.md`](../V5_POSTMORTEM.md), `lines 90–112, 119, 153`):** Adding `edge_type_pred` + `link_pred` degraded all 4 downstream metrics (Glosa AUC `0.690 → 0.674`, LOS MAE `6.86 → 6.93d`); VICReg variance hinge caused 6× loss spikes on frozen ontology anchors (`18.69 → 57.27`); `latent_dim=128` OOMed on A100-80GB.
2. **SG-JEPA InfoNCE & Spiking Encoder Rejected ([`docs/SOTA_2026.md`](../SOTA_2026.md), `lines 93–103`):** Deliberately rejected to avoid reintroducing V5's contrastive/reconstruction conflict and forking the encoder stack without neuromorphic hardware.
3. **v7 v1 Neighborhood-Alignment + SIGReg Withdrawn ([`docs/v7-design.md`](../v7-design.md), `lines 10–20`; [`docs/v7-log.md`](../v7-log.md), `lines 3–10, 35–59`; [`docs/v7-quality.md`](../v7-quality.md), `lines 3–6`):** Objective never named an edge; fixture link AUC fell `0.618 → 0.524`, 2048-edge hospital sample `0.527`, 12h cluster run `0.469` at epoch 100. Saved-tensor & torch-GEMM rounds explicitly withdrawn.
4. **v7 Attempt 1 Causal History-Before-$t$ Collapse ([`docs/v7-design.md`](../v7-design.md), `lines 149–177`):** Passed 10-node fixture (`0.3156 → 0.8311`, 15/16 seeds) but collapsed catastrophically on 20,550-node synthetic graph (`0.4900 → 0.0204` AUC, cosine margin `-1.4126`) because patients' edges clustered within 3h ("no history yet" shortcut leaked identity during training and went OOD at full-graph eval).
5. **v7 Attempt 2 Holdout Memorization & SIGReg–Link-AUC Conflict ([`docs/v7-design.md`](../v7-design.md), `lines 114–143, 342–359`):** Held-out 10-node fixture AUC stayed `0.0` (50 passes memorized 12 training edges); on 20,550-node graph, any $\lambda > 0$ SIGReg monotonically lowered link AUC (`0.7823 → 0.5582` at $\lambda = 0.05$).
6. **Platonic Cross-Modal / Cross-Hospital Transfer Failures on Real EHR ([`docs/platonic-hospital.md`](../platonic-hospital.md), `lines 77–96`; [`docs/platonic-hospital-jepa.md`](../platonic-hospital-jepa.md), `lines 107–138`; [`docs/hyper-platonic-encoder.md`](../hyper-platonic-encoder.md), `lines 101–119`):** Failed predeclared directional gates across 285-row linear pilot, 22,342-row GRU JEPA (`4/4 FAIL`), and HyperPlatonicEncoder (`6/6 FAIL`); missing-table schema shift (`0.0%` devices/interventions in `GHO-BRADESCO`) and short 72h sequences blocked zero-shot alignment, and `raw_bow_b` (`0.716` AUC) still beat learned encoders (`0.656`).
7. **eICU-CRD Demo Tiny-Sample Unsupervised EVT Dilution ([`docs/public-anomaly-benchmark.md`](../public-anomaly-benchmark.md), `lines 62–80`):** With `n_enc = 681` / `n_probe = 192` across 185 hospitals, `volume_augmented_evt_ensemble` underperformed `baseline_raw_event_count` (`ΔAUC = -0.0985` LOS, `p = 0.975`; `ΔAUC = -0.1897` mortality, `p = 0.954`).
8. **SMD Rolling EVT Plateau Adaptation ([`docs/public-anomaly-benchmark.md`](../public-anomaly-benchmark.md), `lines 41, 47`):** Ingesting flagged anomalies into the `W = 500` ring buffer dropped `machine-2-2` point-wise AUC (`0.4702` vs `0.6015` static) during prolonged `11.95%` anomaly plateaus.
