# JCube Documentation (`v0.9.0`)

Welcome to the documentation hub for **JCube (`event-jepa-cube`)** — uniting **Pure-Rust Arrow Kernels & Ontology Engine (TBox + ABox)**, **TailFlow**, **HyperTailFlow**, **Arrow-First Database Connectors**, **Ultracompatible Databricks Integration**, **Lean 4 Formal Proofs (`0 sorry`)**, and **Event-JEPA-Cube**.

- **AI & Agent Indexes:** [`llms.txt`](../llms.txt) · [`llms-full.txt`](../llms-full.txt) · [`.well-known/agent-card.json`](../.well-known/agent-card.json) · Antigravity customizations in `AGENTS.md` & `.agents/`
- **Project Root:** [`README.md`](../README.md) · [`CHANGELOG.md`](../CHANGELOG.md) · [`CONTRIBUTING.md`](../CONTRIBUTING.md) · [`CITATION.cff`](../CITATION.cff)

---

## Engineering Governance, ADRs & Research (Engineering OS)

Living governance, architecture evolution, and empirical research ledgers for the 3-tier Antigravity Engineering Operating System (`AGENTS.md`, `.agents/rules/`, `.agents/skills/`, `.agents/agents/`, `.agents/hooks.json`):

| Document | Scope |
| :--- | :--- |
| **[Project Charter](engineering/CHARTER.md)** | Canonical project title, North-Star vision, description, explicit non-goals, metadata sync table, Solo + AI-Provenance attribution (with conditional team scaling), and folder/Diátaxis layout. |
| **[Living Invariant Registry](engineering/INVARIANTS.md)** | Canonical invariants (`INV-001`–`INV-015`) across formal proofs, zero-`torch` runtime, Rust C ABI, EVT guards, node-ID alignment, and CI gates under the 5-Tier Enforcement Hierarchy. |
| **[Roadmap & Major Milestones](engineering/ROADMAP_AND_MILESTONES.md)** | Verified historical releases (`V0`–`v0.7.2`), 5-era architecture evolution, Milestone Charters (`v0.6.0`, `v0.7.0`, `v0.8.0+`), and Release Readiness Gate. |
| **[Session Deliverables Log](engineering/SESSION_LOG.md)** | Standardized 5-field reverse-chronological engineering session handoff ledger. |
| **[Lessons Learned & Postmortems](engineering/LESSONS_LEARNED.md)** | Compounding evergreen lessons (`LL-001`–`LL-009`), graduation pipeline to mechanical guardrails, Blameless Postmortem Index, and Google SRE template. |
| **[Technical Debt Register](engineering/TECH_DEBT.md)** | Point-in-time (`2026-12-30`, `v0.9.0`) register (`TD-001`–`TD-012` repaid · `1` open: `TD-013`) classified on Martin Fowler's Quadrant with all 8 mandatory fields and `TODO(TD-NNN)` policy. |
| **[ADR Index & Policy](adr/README.md)** · **[ADR-0000](adr/0000-use-madr-and-engineering-os.md)** · **[ADR-0001](adr/0001-ecosystem-integration-jcube-atlas-leio-leanbc.md)** · **[ADR-0002](adr/0002-always-stable-rust-toolchain.md)** · **[Decision Log](adr/DECISION_LOG.md)** | MADR 4.0.0 Minimal immutable Architecture Decision Records (Nygard immutability) and Olaf Zimmermann Y-Statements (`Y-001`–`Y-017`). |
| **[Hypotheses & Discoveries](research/HYPOTHESES_AND_DISCOVERIES.md)** | Engineering Lab Notebook separating Ideas Inbox, falsifiable hypotheses (`HYP-001`–`HYP-015`), timeboxed spikes, validated discoveries, and explicit Negative Results Ledger. |
| **[SOTA Literature Hub](research/SOTA_LITERATURE.md)** | Keshav 3-Pass + Five Cs protocol, JCube Verbatim-vs-Summary provenance standard, Paper Critique Cards, Paper-to-Benchmark Spike Gate, and `paper/*.bib` hygiene audit. |
| **[Cayley–Dickson Latent Spike](research/sedenion-jepa-spike.md)** | CPU tests of latent products, JEPA regularizers, keyed Arrow exchange and downstream token loss. |
| **[Mixed-Domain Latent Study](research/sedenion-mixed-sed15.md)** | Matched latent topologies and objectives, held-out language transfer, an exploratory JCube MLP control and Arrow-backed training checks. |
| **[Sedenion Latent Distillation v2](research/sedenion-distillation-v2.md)** | End-to-end resolution of metric misalignment (Expected-Teacher-Fisher + Eq. 8 trust region), 3-bit $\lambda_{\text{tr}}$ sweep, 12-arm 5-seed 4-bit controls, Lean 4 proofs, and pure-Rust serving (`v0.7.0`). |

### Diátaxis 4-Quadrant Navigation Map

| Quadrant | Intent | Key JCube Entry Points |
| :--- | :--- | :--- |
| **Tutorials** | Learning-oriented onboarding | [Interactive Visual Capabilities Tutorial](capabilities-tutorial.md) ([HTML](capabilities-tutorial.html)), [README](../README.md), [TailFlow Guide](tailflow-guide.md), [Digital Twin](DIGITAL_TWIN.md), [`examples/`](../examples/) |
| **How-To Guides** | Task-oriented operational procedures | [Database Connectors](database-connectors.md), [Databricks](databricks.md), [Multi-Target Wheels & Atlas](MULTI_TARGET_WHEELS_AND_ATLAS_INTEGRATION.md), [Cluster Training](CLUSTER_TRAINING.md), [V6.3 Pre-flight](V63_PREFLIGHT.md), [Session Log](engineering/SESSION_LOG.md) |
| **Reference** | Information-oriented specs & ledgers | [Ontology & Rust Kernels](ontology-and-rust-kernels.md), [Typed Measure Algebra](ontology-measure-algebra.md), [Relation Encoders](relation-encoders.md), [Formal Verification](formal-verification.md), [Charter](engineering/CHARTER.md), [Invariants](engineering/INVARIANTS.md), [Roadmap](engineering/ROADMAP_AND_MILESTONES.md), [Tech Debt](engineering/TECH_DEBT.md), [Decision Log](adr/DECISION_LOG.md), [`benchmarks/`](benchmarks/) |
| **Explanation** | Understanding-oriented rationale & research | [Arrow-First Pipeline](arrow-first-pipeline.md), [HyperPlatonic Encoder](hyper-platonic-encoder.md), [Fat-Tail Audit](fat-tail-multidimensional-audit.md), [SOTA 2026](SOTA_2026.md), [ADR-0000](adr/0000-use-madr-and-engineering-os.md), [Lessons Learned](engineering/LESSONS_LEARNED.md), [Hypotheses & Discoveries](research/HYPOTHESES_AND_DISCOVERIES.md), [SOTA Literature](research/SOTA_LITERATURE.md), [V5 Postmortem](V5_POSTMORTEM.md), [v7 Design](v7-design.md) |

---

## 1. Developer Guides (Start Here)

| Guide | What You Will Learn |
| :--- | :--- |
| **[Pure-Rust Arrow Kernels & Ontology Engine](ontology-and-rust-kernels.md)** | Zero-torch Rust Arrow C Data Interface signatures, TBox/ABox `OntologyModel` invariant checks, pure-Rust tail/EVT/burst-SPOT (`rolling_evt_calibrate_native`)/TailFlow scoring, Arrow IPC edge/decision/relation kernels, and the JCube ↔ O-Laya ontology alignment bridge (`olaya-align-v1`). |
| **[Joint Ontology Alignment Benchmark (JCube + O-Laya)](benchmarks/joint-ontology-alignment.md)** | Reproducible 5-track benchmark (`scripts/benchmark_joint_alignment.py`) covering cryptic ERP schemas, mixed ABox+TBox migrations, 5,000-row shuffled stress tests, `<`/`n:1` subsumption, adversarial coherence/decision-erasure traps, and official OAEI Conference (`ra1`, 21 pairs). |
| **[Relational Embeddings & Decision Preservation](relation-encoders.md)** | Pure-Rust `jcube_arrow_ipc` `RelationEncoder` (disjoint-fold conditional path embeddings) and independent finite-support `decision::DecisionAudit` with deterministic collision witnesses. |
| **[Typed Measure Algebra & Ontology Graph](ontology-measure-algebra.md)** | Embeddings as first-class typed `Space`/`Atom`/`Measure`/`Morphism` objects, generalized table values as probability measures, and ontology-graph compilation with Holland / Shannon / von Neumann engineering links. |
| **[Multi-Target Native Wheels & Atlas Integration](MULTI_TARGET_WHEELS_AND_ATLAS_INTEGRATION.md)** | Precompiled `py3-none-<platform>` native wheels across macOS/Linux/Windows, strict monotonic tail regime guards, and Atlas 1P/3P evaluation harness. |
| **[Database Connectors (Arrow-First + ODBC Fallback)](database-connectors.md)** | Connect to DuckDB, PostgreSQL, SQLite, MySQL, Arrow Flight SQL, Snowflake, BigQuery, Parquet/CSV/IPC, and ODBC DSNs with Arrow-native priority and automatic `pyodbc` fallback. |
| **[Ultracompatible Databricks Integration](databricks.md)** | 7-tier Arrow-first Databricks connector (Spark, Cloud Fetch SQL, SDK/REST Arrow IPC, Simba ODBC fallback), Unity Catalog Volumes, Delta write-back, distributed Spark `mapInArrow` scoring, MLflow UC Registry, and Lakebase. |
| **[TailFlow & HyperTailFlow Guide](tailflow-guide.md)** | Single-pass density estimation, calibrated classification, probabilistic forecasting, EVT/SPOT anomaly detection, `.fit()` / `.predict()` / `.transform()` / `.inverse_transform()` verbs, and zero-shot schema compilation. |
| **[Lean 4 Formal Verification Guide](formal-verification.md)** | Machine-checked first-principles proofs (`Lean v4.36.0`, `0 sorry`, standard axioms only) across all 13 `TailFlow` modules (`125` live audited theorems, `39` zero-axiom), plus sibling zero-Mathlib `lean-cert/` (`JCubeCert`, Lean `v4.37.1`, `10` zero-axiom DDP sharding roots, `leanbc`-verified). |

---

## 2. Core Event-JEPA-Cube Architecture & Pipelines

| Document | Topic |
| :--- | :--- |
| **[Arrow-First Pipeline](arrow-first-pipeline.md)** | Zero-copy DuckDB/Arrow IPC buffers, C++ tokenization, CSR sequence slicing, and memory-mapped `ArrowBatchLoader`. |
| **[Arrow Temporal Latent Loss](temporal-latent-loss.md)** | PyTorch-free state and sequence-change loss with an explicit prediction gradient. |
| **[HyperPlatonic Encoder](hyper-platonic-encoder.md)** | Schema-to-weight hypernetwork, Perceiver LoRA adapters, and surprise-gated `FastWeightTemporalMemory`. |
| **[Fat-Tail Multidimensional Audit](fat-tail-multidimensional-audit.md)** | Taleb SCFT diagnostics, Grimshaw GPD MLE, Empirical-Bayes `ConditionalGPDHead`, and causal rolling EVT calibration. |
| **[Public Anomaly Benchmark](public-anomaly-benchmark.md)** | SMD (38D) non-point-adjusted and PhysioNet eICU-CRD anomaly detection methodology and results. |
| **[Digital Twin](DIGITAL_TWIN.md)** | Automatic database introspection, schema profiling, and FastAPI Digital Twin server (`digital-twin` CLI). |
| **[SOTA 2026 Regularizers](SOTA_2026.md)** | SIGReg, WeakSIGReg, RDMReg, NormReg, SACReg, SubSIGReg, TemporalDifferenceReg, CorrelatedSIGReg, and BiJEPA. |

---

## 3. Training, Rust Kernels & Hospital Experiments

| Document | Scope |
| :--- | :--- |
| **[Cluster Training](CLUSTER_TRAINING.md)** | Local GPU cluster runbook (K8s/Kueue, Slurm, bare box) and sizing math for V6/V6.3 training. |
| **[Lab SOTA Training](LAB_SOTA_TRAINING.md)** | Assessment and isolated lab training protocol for multi-hospital graph workloads. |
| **[Rust Training Efficiency](RUST_TRAINING_EFFICIENCY.md)** | Native Rust setup kernels, memory layout benchmarks, and CUDA parity verification. |
| **[Hospital Rust E2E](HOSPITAL_RUST_E2E.md)** | End-to-end Rust vs. Python hospital training comparison and graph setup optimization. |
| **[Full Training & Fused Hash](FULL_TRAINING_AND_FUSED_HASH.md)** | Full L4 training completion report and fused hash embedding lookup benchmarks. |
| **[Data Identity & Hospital Pilots](DATA_IDENTITY_AND_HOSPITAL_PILOTS.md)** | Cross-hospital entity identity governance, ontology caching, and bounded pilot results. |
| **[Platonic Representation](platonic-representation.md)** | Synthetic Platonic representation alignment and downstream transfer tests. |
| **[HYP-015: Platonic JEPA & Pure-Rust Transfer](research/hyp015-platonic-jepa-gpu-to-rust.md)** | Full 29k Karpathy Flickr30k replication of `arXiv:2610.39302v1` (2× NVIDIA GB10, Triton 12.5× Epps–Pulley SIGReg, Theorem 3 audit, scaling sweep, & pure-Rust CPU codecs beating the 33M GPU teacher). |
| **[Platonic Hospital](platonic-hospital.md)** | Platonic representation probes over the hospital DuckDB warehouse. |
| **[Platonic Hospital JEPA](platonic-hospital-jepa.md)** | Multi-view JCube JEPA benchmark on hospital timelines. |
| **[Hospital Next-Token](hospital-next-token.md)** | Next-event token prediction benchmarks on the hospital DuckDB warehouse. |

---

## 4. Historical Engineering Notes & Design Records

| Document | Scope |
| :--- | :--- |
| **[v7 Design](v7-design.md)** · **[v7 A/B](v7-ab.md)** · **[v7 Log](v7-log.md)** · **[v7 Quality](v7-quality.md)** | V7 typed temporal link objective architecture, ablations, engineering log, and encoder quality evaluation. |
| **[V6.3 Pre-flight](V63_PREFLIGHT.md)** | Operational gate and pre-flight checks before paid GPU runs. |
| **[V5 Postmortem](V5_POSTMORTEM.md)** | Historical postmortem on the V5 GraphGPS + VICReg + 8-loss architecture. |
| **[Implementation Plan](PLAN.md)** | Historical foundation roadmap (completed). |
| **[Project Assessment](PROJECT_ASSESSMENT.md)** | Historical baseline assessment of the original stub. |
| **[Data Investigation Report](investigation_jcube_data_report.md)** | Historical investigation of the local healthcare DuckDB/Parquet snapshot. |

---

## Preprints & Reproducibility Artifacts

- **Flagship Paper (`TailFlow` & `HyperTailFlow`):** [DOI `10.5281/zenodo.24993685`](https://doi.org/10.5281/zenodo.24993685) · [PDF/A-2b](../paper/Agourakis_2026_TailFlow_Unified_Single_Pass_SOTA_PDFA.pdf) · [arXiv LaTeX Source](../paper/Agourakis_2026_TailFlow_arXiv_source.tar.gz)
- **Companion Paper (`HyperPlatonic POT-JEPA`):** [DOI `10.5281/zenodo.24989226`](https://doi.org/10.5281/zenodo.24989226)
- **Formal Proofs:** [`lean/TailFlow.lean`](../lean/TailFlow.lean)
- **Benchmarks & Raw Results:** [`docs/benchmarks/`](benchmarks/)
- **Runnable Examples:** [`examples/`](../examples/)
