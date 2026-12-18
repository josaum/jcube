---
trigger: model_decision
description: "Enforce JCube core architectural, mathematical, Arrow and Rust ABI, zero-torch, Lean proof, Mycelia Flight, and GPU preflight invariants across all work."
---

# Invariants & Architecture Standards (`josaum/jcube`)

This rule codifies the non-negotiable architectural, packaging, identity, mathematical, transport, and GPU-operational invariants of `event-jepa-cube`. Full canonical entries live in `docs/engineering/INVARIANTS.md` (`INV-001`..`INV-015`).

## 1. Five-Tier Enforcement Hierarchy

Enforce every invariant at the strongest feasible tier (strongest → weakest):

1. **Formal Proof & Type System** — Lean 4 theorems (`lean/TailFlow/*.lean`), Rust type/ownership boundaries (`rust/src/`), and strict Python typing (`mypy --disallow-untyped-defs`).
2. **Design-by-Contract Runtime Checks** — Explicit finite, bounds, null, duplicate, and ABI version checks at Python, Rust FFI, and Arrow IPC boundaries.
3. **Differential, Property-Based & Unit Tests** — `cargo test --locked`, `JCUBE_REQUIRE_NATIVE=1 pytest`, Rust-vs-Python parity suites, and property-based checks.
4. **Automated Fitness Functions & Hooks** — `JCUBE_REQUIRE_NATIVE=1` CI enforcement (`INV-008`), `ruff check .` / `ruff format --check .` / `mypy` (`INV-009`), `cargo fmt` / `--locked` test / `clippy -- -D warnings` (`INV-010`), clean `event_jepa_cube*` wheels (`INV-011`), and `.agents/hooks.json`, `.githooks/commit-msg`, and `python3 .agents/scripts/validate_customizations.py --strict` (`INV-012`).
5. **Human/Agent Review Gate** — Only when unautomatable; MUST be tagged `[REVIEW-ONLY]` in `docs/engineering/INVARIANTS.md`.

Relaxing or modifying any registered `INV-NNN` invariant is **prohibited** without an accepted MADR 4.0.0 ADR in `docs/adr/` and an explicit update to `docs/engineering/INVARIANTS.md`.

## 2. Packaging & Layered Module Architecture

- **Zero-`torch` Default Runtime (`INV-002`):** Required runtime deps in `pyproject.toml` are strictly `pyarrow>=23.0.1` and `duckdb>=2.0`. Every optional extra — including `train` (`event-jepa-cube[native]`) and `all` — MUST resolve without PyTorch.
- **Strict PEP 562 Lazy Isolation (`INV-002`):** `import event_jepa_cube` MUST NEVER import `torch`. Keep `hyper_tail_flow.py` native/zero-torch (`CalibratedTailFlow` wrapper) and keep all PyTorch reference code (`tail_flow.py`, `reference_hyper_tail_flow.py`, `hyper_encoder.py`, `regularizers.py`, `predictors.py`, `bijepa.py`) strictly behind `_LAZY_TORCH_EXPORTS` (NOT in `__all__`) and `__getattr__` in `event_jepa_cube/__init__.py`.
- **Acyclic Layering & Modular Boundaries:** Dependencies flow strictly downward:
  `Deployment/API/GPU Scripts` → `Training/PyTorch Reference` → `DuckDB/Orchestration` → `Core Arrow/Identity/Native FFI/Ontology`.
  Core modules MUST NEVER import CLI, FastAPI (`twin_api.py`), or GPU pipeline (`scale_pipeline_v6.py`, `scale_pipeline_v7.py`, `train_local.py`) modules.
- **No Dumping Grounds:** Never introduce catch-all modules named `utils.py`, `helpers.py`, `misc.py`, or `common/`. Place shared logic in cohesive domain modules (`identity.py`, `arrow_bridge.py`, `embedding_artifact.py`).
- **Pure-Rust C ABI (`INV-003`):** `rust/` (`jcube-arrow-ipc`) MUST stay a pure C ABI (`cdylib` + `rlib`) over Arrow IPC and Arrow C Data Interface. Never add `pyo3`, NumPy C ABI, or CUDA crates to `rust/Cargo.toml`.

## 3. Data Identity, Safe Artifacts & Transport Invariants

- **Stable External Node Identity (`INV-013`):** Preserve `IDENTITY_VERSION = "external-sha256-v1"` (`identity.py`), 63-bit signed-int64-safe SHA-256 `stable_node_key()`, and delimiter-safe `entity_scope()` (`urn:jcube:entity:v1:<json>:`). Reject empty, null, or duplicate external node IDs at ingestion and artifact boundaries (`embedding_artifact.py`).
- **Strict Alignment, Exclusive Arrow IPC Artifacts & Zero Unpickling (`INV-005`):** Keyed Arrow embeddings MUST match `node_vocab` via non-null unique `node_id` (no silent positional fallback). Persist canonical embeddings solely as Arrow IPC (`.arrow`, `.ipc`, `.feather`) with exclusive creation (`"xb"` in Python, `create_new(true)` in Rust `jcube-fit`). Historical `.pt`/`.pth` files MUST NEVER be unpickled; inspect them solely via `legacy_checkpoint.py` (`pickletools.genops`).
- **Flight-First Mycelia Writes (`INV-006`):** Bulk vector ingestion via `MyceliaStore.store_vectors()`, `jcube_bridge.py`, and `Pipeline` (`orchestrator.py`) MUST default to Arrow Flight `do_exchange("vectors:{collection}")`, preserving scope (`tenant_id`, `repo`, `rev`), `filter_tag`, and `metadata` while folding extra columns into `metadata`. HTTP/JSON serves search and collection lifecycle.

## 4. Mathematical, Causal & GPU Pre-Flight Invariants

- **Lean 4 Mathematical Parity (`INV-001`):** Any change to `GPDMarginalPIT`, linear-tail RQS coupling, `_ActNorm`, `_LULinear`, Householder mixing, Student-$t$ regular variation, or `FastWeightTemporalMemory` MUST preserve `lean/TailFlow/{MarginalPIT,Bijections,RegularVariation,TemporalMemory}.lean` (`0 sorry`, `0 admit`, standard axioms only, zero-axiom `causal_fold_zero_lookahead`).
- **EVT & Bounded-Memory Numerical Guards (`INV-004`, `INV-014`):** Validate finite inputs and guard `NaN`/`Inf` across Python (`tail_analytics.py`) and Rust (`learning.rs` `32_000_000` element cap, `tail_analytics.rs`, `tail_flow.rs`). GPD MLE requires ≥5 positive finite exceedances and distinguishes bounded tails (`xi < 0`) from heavy-tail regimes (`xi >= 0.5`, `xi >= 1.0`).
- **Causal Zero-Lookahead & Determinism (`INV-007`, `INV-015`):** Use `temporal_probe_split` / `truncate_sequence_at_time` (`evaluation.py`), `rolling_evt_calibrate_scores`, and `residualize_against_covariate` to block lookahead leakage (`INV-007`); select numeric columns via deterministic `NUMERIC_PRIORITY` tuples (never iterating a `set`) and escape Unity Catalog names via `quote_uc_identifier()` (`INV-015`); keep rank-0-only ontology cache writes behind a DDP barrier, and enforce `emb_momentum=0` / `emb_weight_decay=0` when `sparse=True`.
- **Mandatory 4-Step Paid GPU Gate (`docs/V63_PREFLIGHT.md`):** Execute strictly in order before ANY paid GPU run: (1) `--action smoke` (`with_pyg_lib: True`, `sampler_ok: True`), (2) single-hospital 2-epoch smoke train (`GHO-BRADESCO`), (3) `same_entity` A/B probe comparison, (4) full run + `verify_v62_epoch1.py` before promotion.

## 5. Cross-References & Governance

- Update `docs/engineering/INVARIANTS.md` for new invariants; use `/adr-and-evolution` (`docs/adr/`) for any breaking change and `/self-critic-and-debt` (`docs/engineering/TECH_DEBT.md`, `TODO(TD-NNN)`) for tracked debt.
