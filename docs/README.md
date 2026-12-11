# JCube Documentation (`v0.5.1`)

Welcome to the documentation hub for **JCube (`event-jepa-cube`)** — uniting **Pure-Rust Arrow Kernels & Ontology Engine (TBox + ABox)**, **TailFlow**, **HyperTailFlow**, **Arrow-First Database Connectors**, **Ultracompatible Databricks Integration**, **Lean 4 Formal Proofs (`0 sorry`)**, and **Event-JEPA-Cube**.

- **AI & Agent Indexes:** [`llms.txt`](../llms.txt) · [`llms-full.txt`](../llms-full.txt) · [`.well-known/agent-card.json`](../.well-known/agent-card.json)
- **Project Root:** [`README.md`](../README.md) · [`CHANGELOG.md`](../CHANGELOG.md) · [`CONTRIBUTING.md`](../CONTRIBUTING.md) · [`CITATION.cff`](../CITATION.cff)

---

## 1. Developer Guides (Start Here)

| Guide | What You Will Learn |
| :--- | :--- |
| **[Pure-Rust Arrow Kernels & Ontology Engine](ontology-and-rust-kernels.md)** | Zero-torch Rust Arrow C Data Interface signatures, TBox/ABox `OntologyModel` invariant checks, pure-Rust tail/EVT/TailFlow scoring, and `v0.5.1` Arrow IPC edge discovery, level-split, placeholder, and inherited-read kernels. |
| **[Multi-Target Native Wheels & Atlas Integration](MULTI_TARGET_WHEELS_AND_ATLAS_INTEGRATION.md)** | Precompiled `py3-none-<platform>` native wheels across macOS/Linux/Windows, strict monotonic tail regime guards, and Atlas 1P/3P evaluation harness. |
| **[Database Connectors (Arrow-First + ODBC Fallback)](database-connectors.md)** | Connect to DuckDB, PostgreSQL, SQLite, MySQL, Arrow Flight SQL, Snowflake, BigQuery, Parquet/CSV/IPC, and ODBC DSNs with Arrow-native priority and automatic `pyodbc` fallback. |
| **[Ultracompatible Databricks Integration](databricks.md)** | 7-tier Arrow-first Databricks connector (Spark, Cloud Fetch SQL, SDK/REST Arrow IPC, Simba ODBC fallback), Unity Catalog Volumes, Delta write-back, distributed Spark `mapInArrow` scoring, MLflow UC Registry, and Lakebase. |
| **[TailFlow & HyperTailFlow Guide](tailflow-guide.md)** | Single-pass density estimation, calibrated classification, probabilistic forecasting, EVT/SPOT anomaly detection, `.fit()` / `.predict()` / `.transform()` / `.inverse_transform()` verbs, and zero-shot schema compilation. |
| **[Lean 4 Formal Verification Guide](formal-verification.md)** | Machine-checked first-principles proofs (`Lean v4.36.0`, `0 sorry`, standard axioms only) for Proposition 1 and Theorems 1–3, theorem-to-code mapping, and axiom audit instructions. |

---

## 2. Core Event-JEPA-Cube Architecture & Pipelines

| Document | Topic |
| :--- | :--- |
| **[Arrow-First Pipeline](arrow-first-pipeline.md)** | Zero-copy DuckDB/Arrow IPC buffers, C++ tokenization, CSR sequence slicing, and memory-mapped `ArrowBatchLoader`. |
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
