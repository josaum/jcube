# Project Charter — JCube (`event-jepa-cube`)

**Status:** Active (Living Single Source of Truth)
**Snapshot Anchor:** `2026-12-30` · Package and Git tag `v0.9.0`
**Governance Meta-ADR:** [ADR-0000: Adopt MADR 4.0.0 and 3-Tier Antigravity Engineering OS](../adr/0000-use-madr-and-engineering-os.md)

---

## 1. Canonical Project Identity

- **Canonical Project Title:** `JCube: TailFlow, HyperTailFlow & Event-JEPA-Cube`
- **Python Distribution / Package Name:** `event-jepa-cube` (import root `event_jepa_cube`)
- **Short Name / Repository:** `jcube` ([`https://github.com/josaum/jcube`](https://github.com/josaum/jcube))
- **Rust Native Crate:** `jcube-arrow-ipc` (`lib` target `jcube_arrow_ipc`, standalone CLI `jcube-fit`)
- **Formal Verification Package:** `tailflow-proofs` (`lean/lakefile.toml`, Lean `v4.36.0` + Mathlib `v4.36.0`)
- **License:** MIT (`Copyright (c) 2025 Dionisio Chiuratto Agourakis`) for code; `cc-by-4.0` in [`.zenodo.json`](../../.zenodo.json) for the archived companion preprint metadata.

### North-Star Vision

Deliver a single-pass, mathematically verified, Arrow-native foundation for heavy-tailed tabular density estimation, calibrated classification, probabilistic forecasting, Extreme Value Theory (EVT) anomaly detection, ontology verification, and temporal graph learning — running zero-`torch` on commodity CPUs via pure-Rust Arrow kernels while remaining machine-verified from first principles in Lean 4 (`0 sorry`).

### Unambiguous Description

**JCube (`event-jepa-cube`)** unites:
1. **TailFlow & HyperTailFlow** — single-pass heavy-tailed normalizing flows and zero-shot schema-agnostic Perceiver hypernetworks with machine-checked Lean 4 proofs (`0 sorry`, `0 admit`, standard axioms only) covering global bijectivity, exact regular-variation tail preservation, calibration invariance, and continuous-time BIBO causality.
2. **Pure-Rust Arrow Kernels & TBox+ABox Ontology Engine** — zero-PyO3, zero-NumPy-ABI Rust `cdylib`/`rlib` kernels communicating via the Arrow C Data Interface and Arrow IPC streams for tail analytics, EVT calibration, zero-shot TailFlow scoring (`2.61M rows/sec`), RDF/Turtle/JSON-LD TBox+ABox invariant checks, edge discovery/inheritance, and CPU graph embedding training (`train_graph`, standalone `jcube-fit`).
3. **Arrow-First Enterprise Connectors & Event-JEPA-Cube** — universal Arrow-first database connectors (`ADBC` → `DuckDB-Arrow` → `Flight SQL` → `ConnectorX` → `arrow-odbc` → ODBC/DB-API fallback), 7-tier Databricks Unity Catalog integration, hierarchical temporal JEPA processors, Mycelia Flight bulk vector transport, and FastAPI Digital Twin serving.

### Explicit Non-Goals

JCube explicitly **will NOT**:
1. **Require PyTorch in the default runtime or any published package extra.** Every extra in [`pyproject.toml`](../../pyproject.toml) (including `[train]` and `[all]`) stays torchless (`INV-002`); neural reference modules load strictly via PEP 562 lazy `__getattr__`.
2. **Couple native Rust wheels to PyO3 or the NumPy C ABI.** Native interop uses C ABI (`cdylib`) + Arrow C Data Interface / Arrow IPC streams so a single `py3-none-<platform>` wheel serves every Python 3.11+ interpreter (`INV-003`, [Y-004](../adr/DECISION_LOG.md#y-004)).
3. **Execute arbitrary `pickle` bytecode when reading legacy checkpoints.** Historical `.pt`/`.pth` artifacts are read via constrained protocol-2 ZIP metadata disassembly (`pickletools.genops`) only (`INV-005`).
4. **Silently fall back to positional matrix alignment when `node_id` keys mismatch.** All keyed Arrow embedding artifacts require exact non-null, unique vocabulary alignment (`INV-005`, `INV-013`).
5. **Ship unverified formal proof claims (`sorry` / `admit` / custom axioms).** Every Lean 4 theorem under [`lean/`](../../lean/TailFlow.lean) compiles with `0 sorry` and standard axioms only (`INV-001`).
6. **Impose artificial multi-team bureaucracy while solo-authored.** Governance scales conditionally by actual contributor count (Section 3 below), not cargo-culted enterprise ceremony.

---

## 2. Canonical Metadata Sync Table

All release and identity metadata MUST stay synchronized across the following authoritative repository manifests (mechanically enforced in CI via `.agents/scripts/validate_customizations.py --strict`; [`TD-002`](TECH_DEBT.md#td-002) and [`TD-008`](TECH_DEBT.md#td-008) repaid in `v0.7.0`):

| Manifest | Exact Verified Value (Snapshot `2026-12-30`, `v0.9.0`) | Role |
| :--- | :--- | :--- |
| [`README.md`](../../README.md) | Title `JCube: TailFlow, HyperTailFlow & Event-JEPA-Cube`; Flagship DOI `10.5281/zenodo.24993685`; Companion DOI `10.5281/zenodo.24989226` | Public landing page & quickstart |
| [`pyproject.toml`](../../pyproject.toml) | `name = "event-jepa-cube"`, `version = "0.9.0"`, `requires-python = ">=3.11"`, `dependencies = ["pyarrow>=23.0.1", "duckdb>=2.0"]`, CLI `digital-twin = "event_jepa_cube.twin_api:main"` | Python packaging, extras & tool config |
| [`event_jepa_cube/__init__.py`](../../event_jepa_cube/__init__.py) | `__version__ = "0.9.0"`, PEP 562 `_LAZY_TORCH_EXPORTS` | Runtime version & public API surface |
| [`rust/Cargo.toml`](../../rust/Cargo.toml) | `name = "jcube-arrow-ipc"`, `lib.name = "jcube_arrow_ipc"`, `version = "0.3.0"` (independent ABI v1 semver per [`Y-008`](../adr/DECISION_LOG.md#y-008), synced to `lib.rs` via `env!("CARGO_PKG_VERSION")`), `edition = "2021"`, `crate-type = ["cdylib", "rlib"]`, binary `jcube-fit` | Native Arrow C Data / IPC / learning / distillation crate |
| [`lean/lakefile.toml`](../../lean/lakefile.toml) & [`lean/lean-toolchain`](../../lean/lean-toolchain) | `name = "tailflow-proofs"`, `defaultTargets = ["TailFlow"]`, `leanprover/lean4:v4.36.0`, `mathlib` `v4.36.0` | Machine-checked formal proof package |
| [`CITATION.cff`](../../CITATION.cff) | Version `0.9.0`, date `2026-12-30`, MIT, author `Dionisio Chiuratto Agourakis` (ORCID `0009-0000-4863-9143`), both Zenodo DOIs | Academic citation metadata |
| [`.zenodo.json`](../../.zenodo.json) | Companion preprint metadata (`HyperPlatonic POT-JEPA`, `v1.0.0`, `2026-12-08`, `cc-by-4.0`, ORCID `0009-0000-4863-9143`) | Zenodo archive descriptor |
| [`.well-known/agent-card.json`](../../.well-known/agent-card.json) | `name = "JCube (event-jepa-cube)"`, `version = "0.9.0"`, MIT, author metadata, DOIs | A2A / agent discovery card |
| [`llms.txt`](../../llms.txt) & [`llms-full.txt`](../../llms-full.txt) | Canonical title, repo URL, author, API & docs summary | LLM retrieval index |
| `AGENTS.md` | Always-on Antigravity root instruction anchor (≤8,000 bytes, target <6 KB, plain Markdown) | Agent engineering entry point |

---

## 3. Project Nature & Attribution Policy

### Verified Current State: Solo-Authored + AI-Assisted Provenance

Live repository history confirms `josaum/jcube` is **solo-authored**:
- **Sole Human Author & Maintainer:** **Dionisio Chiuratto Agourakis** (GitHub `@josaum`, ORCID [`0009-0000-4863-9143`](https://orcid.org/0009-0000-4863-9143), manifest email `dionisio.ca@gmail.com`; git commit identities `dionisio@jquant.com.br` [70 commits] and `dionisio@josaum.com` [52 commits] = **122 / 122 human commits** through `b1f7542`).
- **AI-Assisted Provenance:** AI coding assistants (`Claude`, `Codex`) have assisted across engineering sessions (20 `Claude`-authored commits, 31 `Co-Authored-By` trailers, plus `claude/*` and `codex/*` branches).
- **Current Attribution Mechanics (Active):**
  1. Legal copyright and licensing live in [`LICENSE`](../../LICENSE) and [`CITATION.cff`](../../CITATION.cff).
  2. AI-assisted commits preserve transparent provenance via standard Git `Co-Authored-By:` trailers.
  3. The human maintainer holds sole accountability for architectural decisions (`ADR-NNNN`), invariant changes (`INV-NNN`), technical debt acceptance (`TD-NNN`), and release sign-off.

### Conditional Scaling Policy (Do Not Over-Engineer Prematurely)

Per [Y-003](../adr/DECISION_LOG.md#y-003), JCube deliberately avoids artificial multi-team governance overhead today and defines exact, objective triggers for adopting heavier attribution and ownership models if the contributor topology changes:

| Stage | Objective Trigger | Attribution & Ownership Mechanisms to Activate |
| :--- | :--- | :--- |
| **Stage 1: Solo + AI-Provenance** *(Current)* | 1 human maintainer (`@josaum`) + AI assistants | `LICENSE`, `CITATION.cff`, `Co-Authored-By` trailers on AI-assisted commits, single-decider MADR 4.0.0 ADRs. No `CODEOWNERS` self-blocking gates. |
| **Stage 2: Small Team** *(Dormant)* | `>= 2` sustained human maintainers (each with `>= 5` merged non-trivial PRs across `>= 2` months) | Introduce `.github/CODEOWNERS` per subsystem (`event_jepa_cube/`, `rust/`, `lean/`, `docs/`), assign a Directly Responsible Individual (DRI) per milestone charter, and require peer review on invariant/ABI PRs. |
| **Stage 3: Multi-Team / Research Consortium** *(Dormant)* | `>= 5` recurring contributors across multiple labs/teams or co-authored academic preprints | Adopt [All Contributors](https://allcontributors.org/) spec for code/docs/benchmarks/proofs, **CRediT (`ANSI/NISO Z39.104-2022`)** contributor roles in `CITATION.cff` and paper manuscripts, and a lightweight RACI matrix per subsystem. |

---

## 4. Repository Organization & Module Architecture

### Verified Directory & File Layout (Snapshot `2026-12-30`, `v0.9.0`)

JCube enforces clean domain boundaries, explicit public exports (`__all__` / `pub`), and bans catch-all dumping grounds (`utils/`, `misc/`, `helpers/`).

| Directory | Verified Inventory | Role & Boundary Rules |
| :--- | :--- | :--- |
| [`event_jepa_cube/`](../../event_jepa_cube/__init__.py) | **69 `.py` files**: **100% (`69/69`)** checked under strict `ruff` (`py311`) + `mypy` (zero-`torch` core, universal DB-agnostic graph materializer, pure-Python media pixel decoders, Platonic PRH suite, latent distillation, extensional ontology alignment bridge, typed embedding measure algebra, W3C JSON-LD 1.1 API, Rust FFI, connectors, and optional PyTorch reference modules; `TD-001` repaid) | Production Python package (`py.typed` PEP 561). Default import path MUST remain zero-`torch` (`INV-002`). Only `event_jepa_cube*` ships in wheels (`INV-011`). |
| [`rust/src/`](../../rust/src/lib.rs) | **13 `.rs` files**: 12 library modules (`lib.rs`, `c_data.rs`, `composition.rs`, `decision.rs`, `edges.rs`, `graph.rs`, `latent_distill.rs`, `learning.rs`, `ontology.rs`, `platonic.rs`, `tail_analytics.rs`, `tail_flow.rs`) + 1 standalone CLI (`bin/jcube-fit.rs`) | Pure-Rust `cdylib`/`rlib` Arrow C Data & IPC kernels (`INV-003`, `INV-010`, `INV-014`). Zero PyO3/NumPy C ABI dependencies. |
| [`lean/`](../../lean/TailFlow.lean) | **19 files** (15 `.lean` + 4 config): `TailFlow.lean`, `TailFlow/{Calculus,MarginalPIT,Bijections,RegularVariation,TemporalMemory,LatentDistillation,Platonic,MeasureAlgebra,JsonLd,Alignment,RollingEVT,GraphDiscovery,EndToEnd,Theorems}.lean`, `lakefile.toml`, `lake-manifest.json`, `lean-toolchain`, `.gitignore` | Machine-checked first-principles formal proofs (`v4.36.0`, `0 sorry`, 125 live audited theorems including 39 zero-axiom, CI-gated via `.github/workflows/lean.yml`, `INV-001`). |
| [`docs/`](../README.md) | Developer guides, benchmarks (`docs/benchmarks/`), and additive Engineering OS docs in `docs/{engineering,adr,research}/` | Documentation hub organized along Diátaxis quadrants without relocating any legacy path ([Y-005](../adr/DECISION_LOG.md#y-005)). |
| `tests/` | `conftest.py` (shared fixtures + `--strict-markers` routing), 63 `test_*.py` suites, and 5-tier Antigravity E2E suite (`tests/e2e_antigravity/`) | Unit, native Rust/FFI, differential Python↔Rust, and causal-leakage regression suites (`INV-002`..`INV-008`). |
| [`examples/`](../../examples/) | **36 `.py` files** | Runnable quickstarts, A/B experiments, and reproducible benchmark harnesses. |
| [`scripts/`](../../scripts/) | **8 files** (`audit_lean_proofs.py`, `build_wheels.py`, `eval_atlas_amazon_benchmark.py`, `benchmark_hash_embedding.py`, `benchmark_joint_alignment.py`, `benchmark_native_graph.py`, `hospital_rust_pilots.py`, `send_lan_gpu_job.sh`) | Packaging, Lean axiom auditing, wheel builders, and standalone benchmark drivers. |
| [`paper/`](../../paper/) | **16 files**: 4 PDF/A preprints (incl. Sedenion Latent Distillation v2), 1 arXiv tarball, 4 `.tex`, 4 `.bib`, 3 `.xmpdata` | Archived manuscripts and BibTeX bibliographies indexed in [SOTA Literature](../research/SOTA_LITERATURE.md). |
| `reports/` | Historical analysis scripts, `.tex` sources, and 3 historical `.pdf` deliverables (zero tracked `.aux/.log/.out/.toc` artifacts; `TD-006` repaid) | Historical ad-hoc analysis scripts; excluded from wheel packaging (`INV-011`) and lint. |
| `deploy/` | **2 `.yaml` files** (`k8s-gpu-job.yaml`, `k8s-lan-r770-job.yaml`) | Kubernetes/Kueue GPU job specs for local cluster training. |
| `.well-known/` | **2 files** (`agent-card.json`, `llms.txt`) | Machine-readable agent & LLM discovery endpoints. |
| `.github/` | **3 workflow files** (`workflows/ci.yml`, `workflows/lean.yml`, `workflows/wheels.yml`) + PR template (`.github/PULL_REQUEST_TEMPLATE.md`) | CI quality gates, path-filtered Lean 4 proof audit, multi-target wheel builds, and PR hygiene. |
| `.agents/` | Tracked Antigravity customizations (`rules/`, `skills/`, `agents/`, `scripts/`, `hooks.json`) + gitignored `.agents/teamwork/` (`INV-012`) | 3-tier Antigravity Engineering Operating System. |

---

## 5. Diátaxis 4-Quadrant Documentation Map

JCube maps both its 32 pre-existing Markdown documents and its 11 additive Engineering OS documents onto the [Diátaxis](https://diataxis.fr/) framework so every document has one clear reader intent:

| Diátaxis Quadrant | Reader Intent | Pre-Existing JCube Docs | Engineering OS Docs (`docs/{engineering,adr,research}/`) |
| :--- | :--- | :--- | :--- |
| **Tutorials** *(Learning-oriented)* | Guided onboarding & first end-to-end run | [TailFlow Guide](../tailflow-guide.md), [Digital Twin](../DIGITAL_TWIN.md), [`examples/basic_usage.py`](../../examples/basic_usage.py) | [Documentation Hub](../README.md) |
| **How-To Guides** *(Task-oriented)* | Concrete operational procedures & integrations | [Database Connectors](../database-connectors.md), [Databricks](../databricks.md), [Multi-Target Wheels & Atlas](../MULTI_TARGET_WHEELS_AND_ATLAS_INTEGRATION.md), [Cluster Training](../CLUSTER_TRAINING.md), [Lab SOTA Training](../LAB_SOTA_TRAINING.md), [V6.3 Pre-flight](../V63_PREFLIGHT.md) | [Session Log](SESSION_LOG.md) |
| **Reference** *(Information-oriented)* | Authoritative specs, contracts, ledgers & benchmarks | [Ontology & Rust Kernels](../ontology-and-rust-kernels.md), [Formal Verification](../formal-verification.md), [Arrow-First Pipeline](../arrow-first-pipeline.md), [Data Identity & Pilots](../DATA_IDENTITY_AND_HOSPITAL_PILOTS.md), [Full Training & Fused Hash](../FULL_TRAINING_AND_FUSED_HASH.md), [Hospital Rust E2E](../HOSPITAL_RUST_E2E.md), [Rust Training Efficiency](../RUST_TRAINING_EFFICIENCY.md), [Public Anomaly Benchmark](../public-anomaly-benchmark.md), [Hospital Next-Token](../hospital-next-token.md), [v7 A/B](../v7-ab.md), [v7 Quality](../v7-quality.md), [`docs/benchmarks/`](../benchmarks/) | [Charter](CHARTER.md), [Invariants](INVARIANTS.md), [Roadmap & Milestones](ROADMAP_AND_MILESTONES.md), [Tech Debt Register](TECH_DEBT.md), [ADR Index](../adr/README.md), [Decision Log](../adr/DECISION_LOG.md) |
| **Explanation** *(Understanding-oriented)* | Rationale, trade-offs, research, postmortems & history | [HyperPlatonic Encoder](../hyper-platonic-encoder.md), [Fat-Tail Audit](../fat-tail-multidimensional-audit.md), [SOTA 2026](../SOTA_2026.md), [Platonic Representation](../platonic-representation.md), [Platonic Hospital](../platonic-hospital.md), [Platonic Hospital JEPA](../platonic-hospital-jepa.md), [v7 Design](../v7-design.md), [v7 Log](../v7-log.md), [V5 Postmortem](../V5_POSTMORTEM.md), [Implementation Plan](../PLAN.md), [Project Assessment](../PROJECT_ASSESSMENT.md), [Data Investigation](../investigation_jcube_data_report.md) | [ADR-0000](../adr/0000-use-madr-and-engineering-os.md), [Lessons Learned](LESSONS_LEARNED.md), [Hypotheses & Discoveries](../research/HYPOTHESES_AND_DISCOVERIES.md), [SOTA Literature](../research/SOTA_LITERATURE.md) |
