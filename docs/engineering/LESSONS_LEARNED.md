# Compounding Lessons Learned & Blameless Postmortems — JCube (`event-jepa-cube`)

**Status:** Active Evergreen Knowledge Base
**Snapshot Anchor:** `2026-12-13` · Commit `b1f7542`
**Principle:** *"A lesson is not learned until it is graduated into a mechanical guardrail."*

---

## 1. Lesson Graduation Lifecycle

Every incident, failed run, withdrawn claim, or silent bug follows a 4-stage compounding loop so the repository never pays the same tuition twice:

```text
1. Incident / Failed Run / Surprise
        │
        ▼
2. Session Log (`SESSION_LOG.md`) or Blameless Postmortem
        │
        ▼
3. Evergreen Lesson Entry (`LL-NNN` in this file, grounded in exact evidence)
        │
        ▼
4. Mechanical Guardrail Graduation (highest feasible tier):
   Tier 1: Lean 4 Proof / Rust Type System
   Tier 2: Runtime DbC Guard / Assertion
   Tier 3: Mandatory Regression / Differential / Leakage Test
   Tier 4: CI Fitness Gate / `.agents/hooks.json` / `.agents/scripts/` Validator
   Tier 5: `.agents/rules/*.md` or Self-Critic Rubric (only when non-mechanizable)
```

---

## 2. Evergreen Lessons Learned Ledger (`LL-001`–`LL-009`)

Every entry below is anchored to exact repository sources and mapped to canonical [`INV-001`–`INV-015`](INVARIANTS.md) and [`TD-001`–`TD-012`](TECH_DEBT.md) IDs:

### `LL-001`
- **Lesson:** Auxiliary Graph-Reconstruction Losses Conflict with Temporal JEPA Prediction
- **Source Evidence:** [`docs/V5_POSTMORTEM.md`](../V5_POSTMORTEM.md) (`lines 17–20, 90–112, 165–170`)
- **Quantitative Fact:** When V5 Epoch 2 activated `edge_type_pred` and `link_pred`, every downstream hospital metric degraded simultaneously: Glosa AUC `0.690 → 0.674` (`-2.4%`), LOS MAE `6.86d → 6.93d`, Anomaly top-z `28.34 → 25.12` (`-11.3%`), and Semantic search `0.920 → 0.891`.
- **Graduated Guardrail:** Adopted 2-loss minimalism in V6 (`V5_POSTMORTEM.md:276-278`), rejected SG-JEPA's InfoNCE alignment ([`docs/SOTA_2026.md`](../SOTA_2026.md)), logged falsified hypothesis [`HYP-001`](../research/HYPOTHESES_AND_DISCOVERIES.md#hyp-001), and enforced probe-gated ablation rules in `.agents/rules/problem-solving-and-research.md`.

### `LL-002`
- **Lesson:** VICReg Variance Hinge Spikes on Frozen Ontology Anchors
- **Source Evidence:** [`docs/V5_POSTMORTEM.md`](../V5_POSTMORTEM.md) (`lines 113–126, 177–184`)
- **Quantitative Fact:** Batches dominated by frozen 54K BGE-M3 ontology anchors caused 6× loss spikes (`total = 18.69 → 57.27`, `vicreg_var = 0.058 → 0.368`) and covariance dominance (`19%` of total loss vs `1.6%` lookahead).
- **Graduated Guardrail:** Replaced VICReg variance hinge with covariance-only `WeakSIGReg` ([`event_jepa_cube/regularizers.py`](../../event_jepa_cube/regularizers.py), `tests/test_regularizers.py`).

### `LL-003`
- **Lesson:** Cross-Hospital Node ID Collisions Create Phantom Edges
- **Source Evidence:** [`docs/V5_POSTMORTEM.md`](../V5_POSTMORTEM.md) (`lines 50–56`)
- **Quantitative Fact:** Unscoped `INTERNACAO_117926` merged BRADESCO and CNU admissions, creating `971` spurious exam edges; prefixing with `source_db/` doubled the clean node count (`17.4M → 35.2M`) and boosted anomaly top-z by `+38%` (`20.54 → 28.34`).
- **Graduated Guardrail:** Graduated into [`INV-013`](INVARIANTS.md) (`event_jepa_cube/identity.py`: `IDENTITY_VERSION = "external-sha256-v1"`, delimiter-safe `entity_scope()`, `stable_node_key()`, collision `ValueError` tests in `tests/test_identity_and_cache.py` & `tests/test_native_graph.py`) and [`INV-005`](INVARIANTS.md) (`embedding_artifact.py`).

### `LL-004`
- **Lesson:** Silent Distributed Bugs & Missing Pre-Flight Verification Waste Paid GPU Budgets
- **Source Evidence:** [`docs/V5_POSTMORTEM.md`](../V5_POSTMORTEM.md) (`lines 127–140, 254–264`); [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md) (`lines 4–23, 44–58`)
- **Quantitative Fact:** V5 spent `~$35` of `~$78` on OOMs/restarts and suffered a 10× epoch-2 slowdown (`5.8 → 0.3 b/s`) from a missing `pyg-lib` wheel. The V6.3 audit uncovered 11 silent traps before paid runs: missing DDP wrapper (4 divergent encoders), TGN running under `no_grad` (frozen random init), 18 GB dense embedding gradients, Python `set` hash randomization silently switching `VL_TOTAL`/`VL_GLOSA`, and `90 GB/epoch` duplicate checkpoint writes.
- **Graduated Guardrail:** Graduated into [`INV-015`](INVARIANTS.md) (`NUMERIC_PRIORITY` tuple + `_pick_numeric_column()` tests in `tests/test_scale_pipeline_v6.py`), `train_local.py` `--check-image`/VRAM/disk preflight guards, `--action smoke`, and the mandatory Self-Critic / Pre-Mortem gate (`.agents/rules/self-critic-and-tech-debt.md`).

### `LL-005`
- **Lesson:** Edge-Blind Alignment Objectives & Small-Fixture Overfitting Mask Real Failure
- **Source Evidence:** [`docs/v7-design.md`](../v7-design.md) (`lines 10–20, 23–51, 149–178, 230–257, 342–359`); [`docs/v7-log.md`](../v7-log.md) (`lines 3–6, 35–59, 94–108`); [`docs/v7-quality.md`](../v7-quality.md) (`lines 3–6, 29–77`)
- **Quantitative Fact:**
  1. Withdrawn v7 `MSE(z1,z2)+SIGReg` never named an edge: link AUC dropped `0.618 → 0.524` (fixture), `0.527` (2048-edge sample), and `0.469` (12h run); headline `sigreg_statistic=3.171595` and `parameter_bytes=40960` were explicitly withdrawn ([`HYP-003`](../research/HYPOTHESES_AND_DISCOVERIES.md#hyp-003)).
  2. Attempt 1 (history-before-$t$) passed the 10-node fixture (`0.8314`) yet collapsed to **AUC `0.0204`** on a 20,550-node synthetic graph due to an empty-history shortcut.
  3. On a 20% holdout split of the 10-node fixture, in-sample AUC reached `0.8356` while held-out type-matched link AUC remained `0.0` ([`HYP-004`](../research/HYPOTHESES_AND_DISCOVERIES.md#hyp-004)).
- **Graduated Guardrail:** Graduated into `holdout_edge_index` + type-matched negative evaluation (`event_jepa_cube/v7_quality.py`, `tests/test_v7_quality.py`), verbatim paper-vs-code verification discipline ([`SOTA_LITERATURE.md`](../research/SOTA_LITERATURE.md), catching LeJEPA paper `[-5,5]` vs official code `[0,3]` unwhitened), and the explicit Negative Results Ledger in [`HYPOTHESES_AND_DISCOVERIES.md`](../research/HYPOTHESES_AND_DISCOVERIES.md).

### `LL-006`
- **Lesson:** Never Log Saved-Tensor or Mis-Scoped Metrics as Live Training Claims
- **Source Evidence:** [`docs/v7-log.md`](../v7-log.md) (`lines 35–59`)
- **Quantitative Fact:** Job `jcube-v7-smoke-20261112-174221` logged full-graph `hospital_epps_n = 1098.27` under `sigreg_statistic`; job `182418` printed a SIGReg value read from a saved tensor rather than live `train()`. Both rounds were transparently retracted.
- **Graduated Guardrail:** Graduated into the Evidence-Before-Completion rule (`.agents/rules/self-critic-and-tech-debt.md`) and [`SESSION_LOG.md`](SESSION_LOG.md) Field 4 (`Verification Commands & Outcomes`) requiring fresh post-edit live command outputs with exact metric scope.

### `LL-007`
- **Lesson:** Never Rely on Positional Truncation or `pickle` Execution for Embedding/Checkpoint Exchange
- **Source Evidence:** Commit `b093ea9` (`event_jepa_cube/embedding_artifact.py`, `event_jepa_cube/legacy_checkpoint.py`)
- **Quantitative Fact:** Reordered or mismatched keyed Arrow embedding tables risked silent positional corruption across ingestion/serving consumers (`twin_api.py`, `exploit_twin.py`, `code_ingestion.py`, `jcube_bridge.py`), while loading `.pt` matrices risked arbitrary `pickle` code execution and forced a hard `torch` dependency.
- **Graduated Guardrail:** Graduated into [`INV-005`](INVARIANTS.md) (exact `node_id` vocabulary validation & gather in `embedding_artifact.py`, constrained `pickletools.genops` ZIP metadata disassembly in `legacy_checkpoint.py`, and regression tests in `tests/test_embedding_artifact.py`).

### `LL-008`
- **Lesson:** Small-Sample EVT & Negative-$\xi$ Regimes Require Monotonic Exceedance Guards
- **Source Evidence:** Commits `3c0106d`, `766d889` ([`event_jepa_cube/tail_analytics.py`](../../event_jepa_cube/tail_analytics.py), [`rust/src/tail_analytics.rs`](../../rust/src/tail_analytics.rs))
- **Quantitative Fact:** Small samples could push GPD thresholds below the requested `gpd_quantile` or misclassify bounded-support negative-$\xi$ tails as infinite variance/mean.
- **Graduated Guardrail:** Graduated into [`INV-004`](INVARIANTS.md) (identical Python & Rust guards verified by `tests/test_tail_analytics.py:518-532` and `rust/src/tail_analytics.rs:1166-1207`) backed by [`INV-001`](INVARIANTS.md) (`lean/TailFlow/RegularVariation.lean`).

### `LL-009`
- **Lesson:** Probe Label Leakage Occurs When Embeddings Observe Full Admission Histories (and Mutable Row Columns / 2-Hop Sibling Edges)
- **Source Evidence:** [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md) (`lines 28–34`), [`docs/benchmarks/admission-truncated-hospital-probe.json`](../benchmarks/admission-truncated-hospital-probe.json), [`HYP-013`](../research/HYPOTHESES_AND_DISCOVERIES.md#hyp-013)
- **Quantitative Fact:** V5's `0.690` Glosa AUC and `6.86d` LOS MAE observed post-admission streams; on 3 live hospitals (`24,957` finalized admissions, `HYP-013`), leaked full-history graphs inflated extreme-LOS (`>p90`) AUC by `+0.1018` to `+0.2126` (all 95% paired bootstrap CIs `> 0`) and Glosa AUC by `+0.0803` to `+0.1325` on 2/3 stationary hospitals (while collapsing to `0.4704` under temporal regime shift on `GHO-MEDTOUR`), and 2-hop child sibling edges (`device -> patient`) leaked `916,724` post-admission edges at `t0` past endpoint-only filters (`439,984` `GHO-UNIMEDVITORIA2`, `411,259` `GHO-REALGRANDEZA`, `65,481` `GHO-MEDTOUR`).
- **Graduated Guardrail:** Fully graduated into [`INV-007`](INVARIANTS.md) (`truncate_sequence_at_time`, `temporal_probe_split`, `truncate_graph_at_cutoffs` with `scope_col` & `excluded_predicates`, and `chronological_entity_split` in `event_jepa_cube/evaluation.py`; `POST_ADMISSION_LEAK_PREDICATES` & `evaluate_admission_probe` in `event_jepa_cube/run_probe_hospital.py`; verified by `tests/test_evaluation.py` and `tests/test_run_probe_hospital.py`), closing [`TD-009`](TECH_DEBT.md#td-009) (`2026-12-17`).

---

## 3. Blameless Postmortem Index

Existing engineering postmortems and failure analyses preserved in `docs/`:

| Document | Date | Scope | Key Lessons Extracted |
| :--- | :--- | :--- | :--- |
| [`docs/V5_POSTMORTEM.md`](../V5_POSTMORTEM.md) | `2026-03-23` | V5 GraphGPS + VICReg + 8-loss hospital TKG run (`~$78` total, `~$35` lost to OOM/restarts) | `LL-001`, `LL-002`, `LL-003`, `LL-004` |
| [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md) | `2026-07-25` | 11 silent DDP/TGN/determinism/checkpoint bugs caught before paid H100 run + 2 debts (`TD-009`, `TD-010`, both resolved `2026-12-17`) | `LL-004`, `LL-009`, `TD-009`, `TD-010` |
| [`docs/v7-design.md`](../v7-design.md) | `2026-11-12`–`13` | V7 objective withdrawal, verbatim paper-vs-code audit, Attempt 1 collapse (`0.0204`), Attempt 2 SIGReg conflict | `LL-005`, `HYP-003`, `HYP-004` |
| [`docs/v7-log.md`](../v7-log.md) | `2026-11-12`–`13` | Chronological retraction of mis-scoped `sigreg_statistic` and saved-tensor runs | `LL-005`, `LL-006` |
| [`docs/v7-quality.md`](../v7-quality.md) | `2026-11-13` | Encoder quality verification exposing near-chance link AUC (`0.469–0.527`) under alignment+SIGReg | `LL-005` |

---

## 4. Google SRE Blameless Postmortem Template

Use this template for any production/training incident, wasted GPU run (`>$10` or `>1h`), data-integrity bug, or retracted benchmark claim. Focus strictly on **systems, incentives, missing guardrails, and observability** — never personal blame.

```markdown
# Blameless Postmortem: <Short Incident Title>

- **Date (UTC):** YYYY-MM-DD
- **Author:** <Name / Handle>
- **Status:** Draft | Reviewed | Action Items Closed
- **Severity / Impact:** <Exact quantified cost: GPU $, hours lost, corrupted metrics, affected artifacts>
- **Related IDs:** `LL-NNN`, `INV-NNN`, `TD-NNN`, `HYP-NNN`

## 1. Executive Summary
<2–4 sentences describing what happened, user/research impact, and immediate resolution.>

## 2. Timeline (UTC)
| Timestamp (UTC) | Event / Observation / Action |
| :--- | :--- |
| `YYYY-MM-DD HH:MM` | <Factual event grounded in logs/commits> |

## 3. Trigger & Contributing Root Causes
- **Immediate Trigger:** <What directly surfaced the failure>
- **Systemic Root Causes (5 Whys / Fault Tree):**
  1. <Missing invariant, preflight check, or observability gap>
  2. <Assumption that held on small fixture but broke at scale>

## 4. What Went Well / What Went Wrong / Where We Got Lucky
- **Went Well:** <Fast detection, preserved checkpoints, honest retraction>
- **Went Wrong:** <Silent fallback, missing gate, unverified assumption>
- **Got Lucky:** <Risks that did not trigger this time but require guardrails>

## 5. Tracked Action Items & Lesson Graduation
| Action | Type (Prevent / Detect / Mitigate) | Enforcement Tier (1–5) | Owner | Target Milestone / Ref |
| :--- | :--- | :--- | :--- | :--- |
| <Concrete mechanical guardrail> | Prevent | Tier 3 (Regression Test) | `@josaum` | `v0.X.0` / `LL-NNN` |
```
