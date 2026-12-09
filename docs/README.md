# JCube Documentation

Welcome to the documentation for **JCube (`event-jepa-cube`)** — uniting **TailFlow**, **HyperTailFlow**, **Arrow-First Database Connectors**, **Lean 4 Formal Proofs**, and **Event-JEPA-Cube**.

---

## Developer Guides (Start Here)

| Guide | What You Will Learn |
| :--- | :--- |
| **[Database Connectors (Arrow-First + ODBC Fallback)](database-connectors.md)** | Connect to DuckDB, PostgreSQL, SQLite, MySQL, Arrow Flight SQL, Snowflake, BigQuery, Parquet/CSV/IPC, and ODBC DSNs with Arrow-native priority and automatic `pyodbc` fallback. |
| **[Ultracompatible Databricks Integration](databricks.md)** | 7-tier Arrow-first Databricks connector (Spark, Cloud Fetch SQL, SDK/REST Arrow IPC, Simba ODBC fallback), Unity Catalog Volumes, Delta write-back, distributed Spark `mapInArrow` scoring, MLflow UC Registry, and Lakebase. |
| **[TailFlow & HyperTailFlow Guide](tailflow-guide.md)** | Single-pass density estimation, calibrated classification, probabilistic forecasting, EVT/SPOT anomaly detection, `.fit()` / `.predict()` / `.transform()` / `.inverse_transform()` verbs, and zero-shot schema compilation. |
| **[Lean 4 Formal Verification Guide](formal-verification.md)** | Machine-checked first-principles proofs (`Lean v4.36.0`, `0 sorry`) for Proposition 1 and Theorems 1–3, theorem-to-code mapping, and axiom audit instructions. |

---

## Core Event-JEPA-Cube Architecture & Pipelines

| Document | Topic |
| :--- | :--- |
| **[Arrow-First Pipeline](arrow-first-pipeline.md)** | Zero-copy DuckDB/Arrow IPC buffers, C++ tokenization, CSR sequence slicing, and memory-mapped `ArrowBatchLoader`. |
| **[HyperPlatonic Encoder](hyper-platonic-encoder.md)** | Schema-to-weight hypernetwork, Perceiver LoRA adapters, and surprise-gated `FastWeightTemporalMemory`. |
| **[Fat-Tail Multidimensional Audit](fat-tail-multidimensional-audit.md)** | Taleb SCFT diagnostics, Grimshaw GPD MLE, Empirical-Bayes `ConditionalGPDHead`, and causal rolling EVT calibration. |
| **[Public Anomaly Benchmark](public-anomaly-benchmark.md)** | ADBench-16 and SMD-28 (38D) non-point-adjusted anomaly detection methodology and results. |
| **[Digital Twin](DIGITAL_TWIN.md)** | Automatic database introspection, schema profiling, and FastAPI Digital Twin server (`digital-twin` CLI). |
| **[SOTA 2026 Regularizers](SOTA_2026.md)** | SIGReg, WeakSIGReg, RDMReg, NormReg, SACReg, SubSIGReg, TemporalDifferenceReg, CorrelatedSIGReg, and BiJEPA. |

---

## Preprints & Reproducibility Artifacts

- **Flagship Paper (`TailFlow` & `HyperTailFlow`):** [DOI `10.5281/zenodo.24993685`](https://doi.org/10.5281/zenodo.24993685) · [PDF/A-2b](../paper/Agourakis_2026_TailFlow_Unified_Single_Pass_SOTA_PDFA.pdf) · [arXiv LaTeX Source](../paper/Agourakis_2026_TailFlow_arXiv_source.tar.gz)
- **Companion Paper (`HyperPlatonic POT-JEPA`):** [DOI `10.5281/zenodo.24989226`](https://doi.org/10.5281/zenodo.24989226)
- **Formal Proofs:** [`lean/TailFlow.lean`](../lean/TailFlow.lean)
- **Benchmarks & Raw Results:** [`docs/benchmarks/`](benchmarks/)
- **Runnable Examples:** [`examples/`](../examples/)
