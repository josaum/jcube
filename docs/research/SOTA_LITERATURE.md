# State-of-the-Art (SOTA) Literature Protocol, Critique Hub & Bibliography Ledger

**Status:** Active Research Operating Protocol
**Snapshot Anchor:** `2026-12-13` · Commit `b1f7542`
**Bridges:** [`docs/SOTA_2026.md`](../SOTA_2026.md) · [`docs/v7-design.md`](../v7-design.md) · [`paper/references.bib`](../../paper/references.bib) · [`paper/streaming_evt_references.bib`](../../paper/streaming_evt_references.bib) · [`paper/tailflow_references.bib`](../../paper/tailflow_references.bib) · [`HYPOTHESES_AND_DISCOVERIES.md`](HYPOTHESES_AND_DISCOVERIES.md)

---

## 1. Reading & Critique Methodology (Keshav 3-Pass + JCube Provenance Standard)

### A. Keshav's 3-Pass Method + Five Cs

1. **Pass 1 (5–10 min — Bird's-Eye Triage):** Read title, abstract, introduction, section headings, conclusions, and glance at references. Answer the **Five Cs**:
   - **Category:** What type of paper is this (theory, systems, empirical benchmark, architecture)?
   - **Context:** Which prior papers/theorems does it build on (and where does it intersect JCube's JEPA / EVT / TailFlow / Ontology stack)?
   - **Correctness:** Do the core assumptions and evaluation protocols appear sound?
   - **Contributions:** What are the paper's concrete, load-bearing contributions?
   - **Clarity:** Is the notation and experimental protocol unambiguous enough to reproduce?
   *Decision Gate:* Reject/park irrelevant or weak papers after Pass 1; log why so they are not re-evaluated later.
2. **Pass 2 (≤1 hour — Evidence & Equations):** Read carefully excluding dense proofs; inspect every figure, table, error bar, and ablation; verify whether reported baselines and splits are fair.
3. **Pass 3 (Deep — Virtual Re-Implementation & Code Audit):** Virtually re-implement the core objective/algorithm from first principles, compare equations verbatim against the official repository (if public), and explicitly list hidden assumptions, scaling bottlenecks, and edge cases.

### B. JCube Verbatim-vs-Summary Reading Provenance Standard

Grounded directly in [`docs/v7-design.md`](../v7-design.md) (`lines 21–24, 33–38, 61–68, 181–183`) and [`docs/v7-log.md`](../v7-log.md) (`lines 3–10`), EVERY literature claim recorded in JCube MUST declare its exact reading provenance:

- **`Verbatim (sections X–Y / code path)`:** Primary paper text, equations, or official reference code inspected directly. Any discrepancy between paper text and official code MUST be flagged (e.g., LeJEPA's `epps_pulley.py` below).
- **`Summary / Secondary`:** Derived from an abstract, secondary blog, or prior summary. **NEVER** sufficient to justify a production architecture or invariant change without completing a Pass 2/3 verbatim read.
- **`Inferred / Author Hypothesis`:** Engineering deduction beyond what the paper explicitly proves — MUST be promoted to a falsifiable [`HYP-NNN`](HYPOTHESES_AND_DISCOVERIES.md) before claiming truth.

### C. Paper-to-Benchmark Spike Gate

No paper mechanism may be promoted into `event_jepa_cube/` or `rust/src/` solely on published benchmarks:
1. Author a **Paper Critique Card** (Section 2) after at least Pass 2 (Pass 3 for production losses/estimators).
2. Formulate a falsifiable **`HYP-NNN`** in [`HYPOTHESES_AND_DISCOVERIES.md`](HYPOTHESES_AND_DISCOVERIES.md).
3. Run a **seeded, timeboxed spike** against JCube's existing baseline (e.g., `examples/bijepa_ab_benchmark.py`, `examples/representation_gap_experiments.py`, `examples/public_anomaly_benchmark.py`).
4. **Scope Separation Rule:** Explicitly separate synthetic/sample validation from production healthcare/enterprise proof (`docs/SOTA_2026.md:88-91, 150-153`).

---

## 2. Reusable Paper Critique Card Template

```markdown
### <Short Name> — <Authors (Year)>
- **Identifier:** `<arXiv / DOI / BibTeX citekey>`
- **Reading Provenance:** `Pass 1 | Pass 2 | Pass 3` · `Verbatim (sections ...)` | `Summary / Secondary`
- **Five Cs:** Category · Context · Correctness · Contributions · Clarity
- **Paper-vs-Code Audit:** <Exact discrepancies or "No public code / Not audited">
- **JCube Disposition:** `Adopted` | `Sample-Validated` | `Design Guidance` | `Rejected` (with rationale)
- **Code / Benchmark / Hypothesis Link:** `<file path, HYP-NNN, or benchmark script>`
```

---

## 3. Active Paper Critique Cards (Seeded from Verified JCube Sources)

### `Platonic-JEPA` — Balestriero & LeCun (Oct 2026)
- **Identifier:** `arXiv:2610.39302v1` · BibTeX [`balestriero2026platonic`](../../paper/references.bib)
- **Reading Provenance:** `Pass 3` · `Verbatim (HTML §1–7, Theorems 1–4, Propositions 1–4, Eq. 1–7, Tables 1–4)`
- **Five Cs:** *Category:* Theory + empirical scaling law + cross-modal transfer. *Context:* Turns Huh et al.'s (2024) Platonic Representation Hypothesis into a theorem for whitened/spectral JEPAs and quantifies why next-token prediction aligns only inefficiently via scale. *Correctness:* Population theorems (injective renderings, shared positive kernel $\pi$, eigengap $\delta > 0$) are clean and empirically validated via Davis–Kahan perturbation bounds; finite-world limitations and Recap-DataComp captioner caveats are honestly disclosed (§7). *Contributions:* (1) Platonic Representation Theorem (Thm. 1 + Prop. 1: shared positives + whitened anti-collapse $\Rightarrow$ unique up to one $Q \in \mathrm{O}(k)$); (2) Kernel-mismatch bound (Thm. 2); (3) Good-view vs bad-view nuisance theorem ($\min_Q \mathbb{E}\|Qf_1 - f_2\|^2 \ge 2k(1-\rho)$, Thm. 3 + Prop. 3 + Thm. 4); (4) Next-token prediction shown to be a bad-view JEPA identified only up to $\mathrm{GL}(k)$ (Prop. 4); (5) Single orthogonal rotation + noise-matched decoding ($\sigma = \sqrt{c^{-2}-1}$, §5.1) and pair-free geometric alignment (§5.2). *Clarity:* High.
- **Paper-vs-Code Audit:** Audited directly against JCube's zero-`torch` core and PyTorch research stack:
  - **Adopted in full in zero-`torch` library:** [`event_jepa_cube/platonic.py`](../../event_jepa_cube/platonic.py) (`whiten_embeddings`, `fit_spectral_jepa`, `fit_multi_view_spectral_jepa`, `fit_orthogonal_procrustes`, `align_without_pairs` via Entropic Gromov-Wasserstein + Sinkhorn–Procrustes §5.2, `noise_matched_cross_modal_transfer` §5.1, `foscttm`, `mutual_knn`, `unbiased_linear_cka`, `scene_explained_fraction`, `audit_platonic_alignment`) + `EmbeddingCube.align_modalities(method="procrustes" | "pair_free")` / `query_cross_modal()` + live studio Platonic Scorecard.
  - **Direct architectural fixes driven by Thm. 2 / Fig. 3c / Thm. 3:** (1) High-frequency placeholder BLOBs ($\ge 25\%$ table share & $\ge 5$ rows, e.g. AdventureWorks `no_image_available_small.gif`) are excluded from `*.media_sha256` graph edges in [`event_jepa_cube/universal_materialize.py`](../../event_jepa_cube/universal_materialize.py) to prevent cross-scene kernel spill; (2) [`event_jepa_cube/media_embeddings.py`](../../event_jepa_cube/media_embeddings.py) implements full pure-Python pixel decoders for baseline/progressive JPEG (DC Huffman + DQT + BT.601 YCbCr$\to$RGB), GIF LZW, RFC 2083 PNG (all 5 unfilters + PLTE), and 8/24/32-bit BMP so visual descriptors are computed purely from RGB/HSV/HOG pixels without container-format nuisance.
  - **PyTorch Research Stack (`hyper_encoder.py`):** Added `good_view_lejepa_loss()` and `jepa_mode="good_view_lejepa"` in [`event_jepa_cube/hyper_encoder.py`](../../event_jepa_cube/hyper_encoder.py) implementing exact rotation-invariant multi-view centroid invariance + unwhitened Epps–Pulley `SIGReg` (`[0, 3]`, 17 knots, $\lambda=0.02$, zero next-token CE) alongside legacy `"mse"`/`"infonce"` modes (re-benchmarking hospital cohorts requires a dedicated `HYP-NNN` GPU run).
- **JCube Disposition:** `Adopted (Core Zero-Torch Library & Studio Scorecard)` · `Synthetic-Validated` ([`examples/platonic_views.py`](../../examples/platonic_views.py)).
- **Code / Benchmark / Hypothesis Link:** [`event_jepa_cube/platonic.py`](../../event_jepa_cube/platonic.py), [`event_jepa_cube/embedding_cube.py`](../../event_jepa_cube/embedding_cube.py), [`docs/platonic-representation.md`](../platonic-representation.md), [`examples/platonic_views.py`](../../examples/platonic_views.py), [`tests/test_platonic_views.py`](../../tests/test_platonic_views.py).

### `LeJEPA` — Balestriero & LeCun (Nov 2025)
- **Identifier:** `arXiv:2511.08544v3` · BibTeX [`balestriero2025lejepa`](../../paper/references.bib)
- **Reading Provenance:** `Pass 3` · `Verbatim (HTML §1–7 + official lejepa/univariate/epps_pulley.py; appendices not read)` ([`docs/v7-design.md`](../v7-design.md), `lines 23–51`)
- **Five Cs:** *Category:* Theory + SSL regularizer. *Context:* Collapse prevention for JEPA without stop-gradient heuristics. *Correctness:* Mathematically sound Epps–Pulley isotropic Gaussian test, with an important empirical trade-off against cosine link-ranking on graphs (`HYP-004`). *Contributions:* `SIGReg` sliced characteristic-function isotropy regularizer. *Clarity:* High, except paper text and official code diverge on quadrature knots & weighting.
- **Paper-vs-Code Audit:** **Discrepancy caught verbatim:** paper text specifies integration over `[-5, 5]` with `exp(-t^2 / sigma^2)`, whereas official `lejepa/univariate/epps_pulley.py` integrates over `[0, 3]` with `17` knots, `exp(-t^2 / 2)`, multiplied by `N`, on **unwhitened** projections. Repo `regularizers.SIGReg` whitens inputs and therefore computes a different statistic.
- **JCube Disposition:** `Adopted (Library Regularizer)` with explicit scope caveat: `WeakSIGReg` (`arXiv:2603.05924`) is preferred for frozen-anchor hospital TKGs (`LL-002`), and `SIGReg` ($\lambda > 0$) conflicted with masked-edge cosine link ranking in v7 (`HYP-004`).
- **Code / Benchmark / Hypothesis Link:** [`event_jepa_cube/regularizers.py`](../../event_jepa_cube/regularizers.py), [`docs/v7-design.md`](../v7-design.md), [`HYP-003`](HYPOTHESES_AND_DISCOVERIES.md#hyp-003), [`HYP-004`](HYPOTHESES_AND_DISCOVERIES.md#hyp-004).

### `BiJEPA` — Bidirectional Cycle-Consistent JEPA (Mar 2026)
- **Identifier:** `arXiv:2603.00049` *(not yet in `paper/*.bib` — see Hygiene Audit §4)*
- **Reading Provenance:** `Pass 2` · Analyzed in [`docs/SOTA_2026.md`](../SOTA_2026.md) (`lines 30–91`)
- **Five Cs:** *Category:* Architecture + regularizer. *Context:* Extends JEPA with forward + mirrored backward prediction and representation-norm regularization (`NormReg`). *Correctness:* Sound cycle-consistency formulation closing norm-explosion and collapse-to-zero escapes. *Contributions:* `NormReg` penalizing $(\|z\|^2/d - 1)^2$ and bidirectional predictor cycle loss $g(f(\text{ctx})) \approx \text{ctx}$. *Clarity:* Clean, directly implementable.
- **Paper-vs-Code Audit:** Implemented natively in JCube and verified via seeded CPU A/B (`examples/bijepa_ab_benchmark.py`).
- **JCube Disposition:** `Adopted (Library)` / `Open (Production V6.3 Probe Gate)` — Synthetic CPU A/B (5 seeds, dim 16) improved cross-system held-out dynamics MSE `0.1969 ± 0.1278` → `0.1852 ± 0.1243` (`5/5` wins) with same-system tie (`0.0141` vs `0.0143`); explicitly NOT yet proven on production healthcare probes.
- **Code / Benchmark / Hypothesis Link:** [`event_jepa_cube/regularizers.py`](../../event_jepa_cube/regularizers.py) (`NormReg`), [`event_jepa_cube/bijepa.py`](../../event_jepa_cube/bijepa.py) (`BiJEPATrainer`), [`examples/bijepa_ab_benchmark.py`](../../examples/bijepa_ab_benchmark.py), [`HYP-002`](HYPOTHESES_AND_DISCOVERIES.md#hyp-002).

### `SG-JEPA` — Spiking Graph JEPA (Jul 2026)
- **Identifier:** `arXiv:2607.18412`
- **Reading Provenance:** `Pass 1–2` · Evaluated in [`docs/SOTA_2026.md`](../SOTA_2026.md) (`lines 93–103`)
- **Five Cs:** *Category:* Graph SSL architecture. *Context:* Applies InfoNCE alignment and spiking (PLIF) context encoders for graph efficiency. *Correctness:* Efficiency claims depend on neuromorphic/spiking assumptions outside JCube's target hardware. *Contributions:* `2.8–5.2×` speedup over reconstruction-heavy GNN baselines. *Clarity:* Clear enough to falsify fit on Pass 2.
- **Paper-vs-Code Audit:** Not re-implemented; architecture rejected on architectural & empirical grounds.
- **JCube Disposition:** **`Rejected` (Deliberate)** — (1) InfoNCE alignment risks reintroducing V5's contrastive/reconstruction interference with temporal prediction (`LL-001`), while V6.2 already captured the speedup by dropping edge reconstruction; (2) PLIF spiking encoders have no neuromorphic deployment target and would fork V6.2's warm-start encoder stack.
- **Code / Benchmark / Hypothesis Link:** [`docs/SOTA_2026.md`](../SOTA_2026.md) (`lines 93–103`), [`HYP-001`](HYPOTHESES_AND_DISCOVERIES.md#hyp-001), Negative Result #2 in [`HYPOTHESES_AND_DISCOVERIES.md`](HYPOTHESES_AND_DISCOVERIES.md#4-explicit-negative-results-ledger).

### `TNTComplEx` — Lacroix, Obozinski & Usunier (2020)
- **Identifier:** `arXiv:2004.04926`
- **Reading Provenance:** `Pass 3` · `Verbatim (ar5iv §2–5)` ([`docs/v7-design.md`](../v7-design.md), `lines 82–89`; `TGN` contrast at `lines 70–80`)
- **Five Cs:** *Category:* Temporal knowledge graph completion. *Context:* Extends ComplEx tensor factorization to timestamps $(s, r, o, t)$ with reciprocal relations. *Correctness:* Clean typed temporal scoring (Eq. 6) and reciprocal completion objective (Eq. 2 / §3). *Contributions:* Factorized typed temporal link scoring avoiding $O(N)$ per-node RNN state (unlike TGN `arXiv:2006.10637v3`, whose $O(N)$ memory was deliberately rejected in v7). *Clarity:* High.
- **Paper-vs-Code Audit:** Adapted in v7 Attempt 2 to real positive weights, Fourier time features, unit-norm embeddings, and sampled type-matched negatives; tested on both 10-node fixture and 20,550-node synthetic graph.
- **JCube Disposition:** `Adapted (V7 Research Architecture)` — Validated in-sample and at 20,550 nodes (`0.7823` AUC at `λ=0`), with documented 10-node holdout overfitting caveat.
- **Code / Benchmark / Hypothesis Link:** [`docs/v7-design.md`](../v7-design.md), [`event_jepa_cube/scale_pipeline_v7.py`](../../event_jepa_cube/scale_pipeline_v7.py), [`HYP-004`](HYPOTHESES_AND_DISCOVERIES.md#hyp-004).

### `SPOT` — Siffer, Fouque, Termier & Largouët (KDD 2017)
- **Identifier:** DOI `10.1145/3097983.3098144` · BibTeX `siffer2017spot` ([`paper/references.bib`](../../paper/references.bib), [`paper/streaming_evt_references.bib`](../../paper/streaming_evt_references.bib)) / `siffer2017anomaly` ([`paper/tailflow_references.bib`](../../paper/tailflow_references.bib))
- **Reading Provenance:** `Pass 3` · Primary EVT algorithm basis for JCube's streaming POT/GPD anomaly detector ([`docs/public-anomaly-benchmark.md`](../public-anomaly-benchmark.md), [`paper/Agourakis_2026_Streaming_EVT_Anomaly_Detection_PDFA.pdf`](../../paper/Agourakis_2026_Streaming_EVT_Anomaly_Detection_PDFA.pdf))
- **Five Cs:** *Category:* Streaming anomaly detection / EVT. *Context:* Applies Pickands–Balkema–de Haan Peaks-Over-Threshold (GPD) online without distributional assumptions on the bulk. *Correctness:* Rigorous EVT foundations; standard SPOT excludes flagged anomalies from updating the background threshold. *Contributions:* Calibrated false-alarm probability thresholds in streaming telemetry. *Clarity:* High.
- **Paper-vs-Code Audit:** Implemented with pure-NumPy & pure-Rust Grimshaw MLE (`fit_gpd_mle`, `StreamingEVTDetector`, `rolling_evt_calibrate_scores`) plus `INV-004` negative-$\xi$/small-sample guards. SMD `machine-2-2` benchmark revealed that naive ring-buffer ingestion of sustained anomaly plateaus degrades point-wise AUC (`0.4702`), directly motivating SPOT-style anomaly exclusion (`CUR-001`).
- **JCube Disposition:** `Adopted (Core Production — Python & Rust)`.
- **Code / Benchmark / Hypothesis Link:** [`event_jepa_cube/tail_analytics.py`](../../event_jepa_cube/tail_analytics.py), [`rust/src/tail_analytics.rs`](../../rust/src/tail_analytics.rs), [`docs/public-anomaly-benchmark.md`](../public-anomaly-benchmark.md), [`HYP-007`](HYPOTHESES_AND_DISCOVERIES.md#hyp-007).

### `TailFlow` & `HyperTailFlow` — Agourakis (2026) *(JCube Flagship Preprint)*
- **Identifier:** DOI [`10.5281/zenodo.24993685`](https://doi.org/10.5281/zenodo.24993685) · [`paper/Agourakis_2026_TailFlow_Unified_Single_Pass_SOTA_PDFA.pdf`](../../paper/Agourakis_2026_TailFlow_Unified_Single_Pass_SOTA_PDFA.pdf) · Companion POT-JEPA DOI [`10.5281/zenodo.24989226`](https://doi.org/10.5281/zenodo.24989226)
- **Reading Provenance:** `Pass 3` · `Verbatim (Author manuscript + Lean 4 v4.36.0 proofs + Python/Rust code)`
- **Five Cs:** *Category:* Theory + formally verified heavy-tailed normalizing flows + zero-shot hypernetwork. *Context:* Resolves Gaussian tail collapse ($D_{\mathrm{KL}} = +\infty$, $\chi^2$ explosion) in standard normalizing flows while unifying density estimation, calibrated classification, forecasting, and EVT anomaly detection. *Correctness:* Machine-verified from first principles in Lean 4 (`0 sorry`, `0 admit`, standard axioms only; `INV-001`). *Contributions:* `GPDMarginalPIT` + linear-tail RQS coupling + Student-$t$ mixture base + zero-shot Perceiver hypernetwork + `2.61M rows/sec` pure-Rust scorer. *Clarity:* Full theorem-to-code mapping in [`docs/formal-verification.md`](../formal-verification.md).
- **Paper-vs-Code Audit:** Exact 1-to-1 theorem-to-implementation mapping audited across [`lean/TailFlow/`](../../lean/TailFlow.lean), [`event_jepa_cube/tail_flow.py`](../../event_jepa_cube/tail_flow.py), [`event_jepa_cube/hyper_tail_flow.py`](../../event_jepa_cube/hyper_tail_flow.py), and [`rust/src/tail_flow.rs`](../../rust/src/tail_flow.rs).
- **JCube Disposition:** `Core Production Flagship` (`INV-001`, `INV-002`, `INV-004`).
- **Code / Benchmark / Hypothesis Link:** [`docs/tailflow-guide.md`](../tailflow-guide.md), [`docs/formal-verification.md`](../formal-verification.md), [`docs/benchmarks/unified-sota-benchmark.json`](../benchmarks/unified-sota-benchmark.json).

---

## 4. Bibliography Ledger & BibTeX Hygiene Audit

### A. Preprints & `.bib` Files in [`paper/`](../../paper/)

| File | Verified Entries | Scope & Key Verified Citekeys / Identifiers |
| :--- | ---: | :--- |
| [`paper/references.bib`](../../paper/references.bib) | **19** | EVT & fat tails (`taleb2020scft`, `cirillo2016tailrisk`, `hill1975simple`, `pickands1975statistical`, `balkema1974residual`, `grimshaw1993computing`, `siffer2017spot`, `resnick2007heavy`), JEPA/SSL (`lecun2022path`, `assran2023ijepa`, `bardes2022vicreg`, `balestriero2025lejepa`, `balestriero2026platonic`, `huh2024platonic`), baselines/infra (`ke2017lightgbm`, `wang2024e5mistral`, `efron1973stein`, `raasveldt2019duckdb`, `delong1988comparing`) |
| [`paper/streaming_evt_references.bib`](../../paper/streaming_evt_references.bib) | **14** | 10 shared core EVT/stats entries + `su2019robust` (DOI `10.1145/3292500.3330672`), `kim2022towards` (AAAI 2022), `pollard2018eicu` (DOI `10.1038/sdata.2018.178`), `agourakis2026potjepa` (DOI `10.5281/zenodo.24989226`, ORCID `0009-0000-4863-9143`) |
| [`paper/tailflow_references.bib`](../../paper/tailflow_references.bib) | **28** | Normalizing flows & heavy tails (`durkan2019neural`, `kingma2018glow`, `jaini2020tails`, `laszkiewicz2022marginal`), OOD/calibration (`lelan2021perfect`, `nalisnick2019deep`, `theis2016note`, `guo2017calibration`, `gneiting2007strictly`), hypernetworks (`ha2017hypernetworks`, `jaegle2021perceiver`), tabular/anomaly/forecasting baselines (`li2022ecod`, `li2020copod`, `han2022adbench`, `zeng2023are`, `zhou2021informer`, `prokhorenkova2018catboost`, `nie2023patchtst`, `salinas2020deepar`, `liu2008isolation`, `ruff2018deepsvdd`, `su2019robust`, `ke2017lightgbm`, `pollard2018eicu`), EVT (`grimshaw1993computing`, `pickands1975statistical`, `balkema1974residual`, `siffer2017anomaly`) |

### B. Additional Tracked 2025–2026 Papers (In Docs, Pending `.bib` Consolidation)

- **From [`docs/SOTA_2026.md`](../SOTA_2026.md):** `Rectified LpJEPA / RDMReg` (`arXiv:2602.01456`), `Weak-SIGReg` (`arXiv:2603.05924`), `BiJEPA` (`arXiv:2603.00049`), `SG-JEPA` (`arXiv:2607.18412`, rejected), `TS-JEPA` (`arXiv:2509.25449`), `λ-JEPA / SACReg` (`arXiv:2609.35288`), `Sub-JEPA / SubSIGReg` (`arXiv:2605.09241`), `MotionJEPA` (`arXiv:2609.23881`), `MM-LeJEPA` (`arXiv:2610.24681`), `UR-JEPA` (`arXiv:2606.01443`), `World-as-Graph` (`arXiv:2609.38927`). Repro command for sample-validated Oct 2026 gaps: `python -m examples.representation_gap_experiments`.
- **From [`docs/v7-design.md`](../v7-design.md), [`docs/platonic-representation.md`](../platonic-representation.md) & [`docs/hyper-platonic-encoder.md`](../hyper-platonic-encoder.md):** `TGAT` (`arXiv:2002.07962`), `TGN` (`arXiv:2006.10637v3`), `TNTComplEx` (`arXiv:2004.04926`), `DistMult` (`arXiv:1412.6575`), Balestriero & LeCun Platonic alignment (`arXiv:2610.39302`), `Text-to-LoRA` (`arXiv:2506.06105`), `Doc-to-LoRA` (`arXiv:2602.15902`), `SHINE` (ICML 2026), `Infinite-Parameter LLMs` (`arXiv:2609.18842`), `MotherNet` (`arXiv:2312.08598`), `RT-v1` (`arXiv:2510.06377`), `RT-J` (`arXiv:2610.17867`), `LaCT / Test-Time Training` (`arXiv:2505.23884`).

### C. Verified BibTeX Hygiene Findings *(Non-Destructive Audit — Tracked for Next Paper Revision)*

1. **Citekey Drift:** Siffer et al. (KDD 2017) is keyed as `siffer2017spot` in [`paper/references.bib`](../../paper/references.bib) (`line 64`) and [`paper/streaming_evt_references.bib`](../../paper/streaming_evt_references.bib) (`line 18`), but as `siffer2017anomaly` in [`paper/tailflow_references.bib`](../../paper/tailflow_references.bib) (`line 49`). Unify on `siffer2017spot` on the next manuscript revision (do not mutate archived PDF/A source bundles retroactively).
2. **Missing DOIs in `paper/tailflow_references.bib`:** All `28` entries currently omit `doi` fields (whereas `paper/references.bib` and `paper/streaming_evt_references.bib` include explicit `doi=` fields for `7/18` entries [38.9%; `12/18` with DOI/arXiv/ISBN identifiers] and `5/14` entries [35.7%; `7/14` with DOI/arXiv/ISBN identifiers], respectively). Backfill canonical DOIs/arXiv IDs before future arXiv/journal submissions.
3. **Unconsolidated 2026 JEPA Citations:** Only `balestriero2025lejepa` currently appears in `paper/references.bib`; future manuscripts citing the 2026 JEPA family (`SOTA_2026.md`) should draw from one canonical BibTeX file with verified arXiv IDs and verbatim-read flags.
