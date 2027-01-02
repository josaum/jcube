# JCube Capabilities Visual Tutorial (`v0.8.0`)

> **Live Interactive Business & Data Studio:** Run `python examples/visual_workbench.py --port 8765 --open` (zero PyTorch, stdlib HTTP server) to explore 4 real business scenarios (**Grid Asset Operations** `< 1s` default, **Clinical Hospital DB**, **Product Quality Grading**, **Cross-Site Transfer**) or drag-and-drop **any database** (`.duckdb`, `.sqlite`, `.db`), **dataset** (`.parquet`, `.csv`, `.csv.gz`, `.tsv`, `.json`, `.jsonl`, `.arrow`), or **multi-table folder**. Includes a live plain-English **Executive Summary** (*What Just Happened & Why It Matters*), interactive **0-shot density estimation**, **0-shot classification**, **0-shot probabilistic forecasting** (P05–P95 risk cones), optional lazy-PyTorch **exact neural `TailFlow` bijections** (isolated subprocess), pure-Rust graph embeddings, Burst-SPOT outage alerts, causal auditing, and one-click JSON export.  
> **Offline Static HTML:** Open [`docs/capabilities-tutorial.html`](capabilities-tutorial.html) directly in any browser (zero external CDNs, live-computed data + interactive SVG charts).  
> **Regenerate Static HTML:** Run `python examples/visual_capabilities_tutorial.py` (`< 1s`, zero PyTorch loaded, `INV-002`).

---

## 1. End-to-End Architecture Overview

JCube runs deterministically from a single SQLite/Parquet file on CPU to multi-GPU clusters over an **Apache Arrow** zero-copy backbone with a **pure-Rust C ABI v1** (`jcube-arrow-ipc`, zero PyO3/NumPy-ABI) and **Lean 4 (`v4.36.0`, `0 sorry`)** formal proofs.

```mermaid
flowchart LR
    subgraph Sources["1. Any Database / File / Arrow"]
        DB["DuckDB / SQLite / Postgres / MySQL\nSnowflake / BigQuery / Databricks / ODBC\nParquet / CSV / Arrow Tables"]
    end

    subgraph Connect["2. Arrow-First Connectors & Materializer"]
        CONN["jc.connect() + sql_table_ref()\nquote_identifier() + cast_as_text_sql()"]
        MAT["discover_database_schema()\nmaterialize_database_graph()\nparse_node_id() / entity_scope()"]
    end

    subgraph Kernels["3. Pure-Rust C ABI v1 (Zero Torch)"]
        RUST["jcube-arrow-ipc (cdylib / rlib)\ntrain_graph · jcube-fit · column_signature\ntail_profile · rolling_evt · score_edge\nRelationEncoder · DecisionAudit · NativeDistill"]
    end

    subgraph Models["4. Heavy-Tail, Causal, JEPA & Ontology"]
        EVT["HyperTailFlow & TailFlow\nBurst-SPOT Streaming EVT (HYP-012)"]
        CAUSAL["truncate_graph_at_cutoffs(scope_col)\nevaluate_temporal_probe() (INV-007)"]
        JEPA["DigitalTwin · Materializer\nEventJEPA · StreamingJEPA · EmbeddingCube"]
        ONTO["load_tbox() · bind_ontology()\nCalibratedLatentAdapter (Thm 5-6)"]
    end

    subgraph Proof["5. Enterprise Scale & Machine-Checked Proofs"]
        SCALE["Mycelia Arrow Flight (INV-006)\nSharedGraphStore DDP (INV-014)\n5-Platform Wheels (INV-011)"]
        LEAN["Lean 4 v4.36.0 + v4.37.1 Cert (0 sorry)\n125 TailFlow (39 zero-axiom) + 10 JCubeCert (INV-001)"]
    end

    DB --> CONN --> MAT --> RUST
    RUST --> EVT
    RUST --> CAUSAL
    CONN --> JEPA
    RUST --> ONTO
    EVT --> SCALE
    CAUSAL --> SCALE
    JEPA --> SCALE
    ONTO --> LEAN
    EVT --> LEAN
```

---

## 2. Capability Matrix & Live Tutorial Walkthrough

| Chapter | Capability | Primary Zero-`torch` APIs | Hard Invariants |
| :--- | :--- | :--- | :--- |
| **01** | **Any DB & Domain &rarr; Temporal Knowledge Graph** | `jc.connect()`, `discover_database_schema()`, `materialize_database_graph()`, `parse_node_id()` | `INV-002`, `INV-007`, `INV-013`, `INV-015` |
| **02** | **Pure-Rust Arrow C-Data & IPC Kernels** | `train_graph()`, `jcube-fit`, `table_column_signatures()`, `tail_profile_native()`, `score_edge_native()`, `detect_placeholders_native()` | `INV-003`, `INV-005`, `INV-008`, `INV-010`, `INV-014` |
| **03** | **Heavy-Tail EVT, Burst-SPOT & `HyperTailFlow`** | `HyperTailFlow`, `StreamingEVTDetector.burst_spot()`, `rolling_evt_calibrate_native()` | `INV-004`, `INV-007` |
| **03b** | **0-Shot Density, Classification & Probabilistic Forecasting** | `HyperTailFlow`, `representation_health()`, `predict_sequence()`, `roc_auc_exact()`, `pr_auc_exact()`, `TailFlow` *(lazy `torch`)* | `INV-002`, `INV-004`, `INV-007` |
| **04** | **Zero-Lookahead Causal Truncation & Probes** | `truncate_graph_at_cutoffs(..., scope_col=...)`, `chronological_entity_split()`, `evaluate_temporal_probe()`, `paired_bootstrap_ci()` | `INV-007` |
| **05** | **Event-JEPA-Cube, Digital Twin & Streaming** | `DigitalTwin`, `Materializer`, `EventJEPA`, `StreamingJEPA`, `EmbeddingCube`, `twin_api` | `INV-005`, `INV-013` |
| **06** | **TBox/ABox Ontology & `RelationEncoder`** | `load_tbox()`, `bind_ontology()`, `parse_tbox_native()`, Rust `RelationEncoder`, `decision::DecisionAudit` | `INV-003`, `INV-014` |
| **07** | **Sedenion Latent Distillation (Thm 5–6)** | `VocabularyMetric`, `CalibratedLatentAdapter`, `NativeDistillAdapter`, `apply_margin_trust_region()`, `certify_logit_margin()` | `INV-001`, `INV-003` |
| **08** | **Enterprise Lakehouse, Flight & Lean 4 Proofs** | `connect_databricks()`, `quote_uc_identifier()`, `MyceliaStore(flight)`, `SharedGraphStore`, `lean/TailFlow/*.lean` | `INV-001`, `INV-006`, `INV-011`, `INV-014`, `INV-015` |

---

## 3. Causal Truncation & Multi-Tenant Graph Flow (`INV-007`, `INV-013`)

```mermaid
flowchart TD
    A["Any Relational DB\n(SQLite / DuckDB / Postgres / MySQL / BigQuery / Arrow)"]
    B["discover_database_schema()\nDeclared + schema-aware inferred PKs/FKs\nISO-8601 & Arrow temporal detection (excludes time64)"]
    C["materialize_database_graph()\n- tenant_column + SQL-pushed scope_filter\n- include_unscoped_tables aligns fact FKs -> shared dims\n- scope_columns tags 2-hop sibling rows with parent scope_id\n- null_timestamp_policy='drop'|'nan' (never forges 0.0)"]
    D["truncate_graph_at_cutoffs(edges, cutoffs, scope_col='scope_id')\nBlocks BOTH direct post-cutoff edges AND 2-hop sibling leaks"]
    E["train_graph() (Pure Rust) / V6Trainer (SharedGraphStore DDP)\nKeyed Arrow embeddings: ['node_id', 'embedding']"]
    F["evaluate_temporal_probe() + paired_bootstrap_ci()\nChronological split, zero sklearn, exact ROC/PR-AUC"]

    A --> B --> C --> D --> E --> F
```

---

## 4. Quick-Start Recipes (All Zero-`torch`)

### Universal Any-DB Graph Materialization & Rust Training

```python
import event_jepa_cube as jc

# Works on SQLite, DuckDB, Postgres, MySQL, Snowflake, BigQuery, ODBC, Parquet, CSV, or dict[str, pa.Table]
mat = jc.materialize_database_graph(
    "ecommerce.sqlite",
    id_format="scoped",
    tenant_column="tenant_id",
    scope_filter="acme",
    scope_columns={"support_tickets": "order_id"},
    include_unscoped_tables=True,
    null_timestamp_policy="drop",
)
causal_edges = jc.truncate_graph_at_cutoffs(
    mat.edges, cutoffs={"acme/orders:101": order_101_epoch}, scope_col="scope_id"
)
fit = jc.train_graph(causal_edges, dim=32, epochs=5, seed=42)
```

### Pure-Rust Burst-SPOT Streaming EVT (`HYP-012`) & `HyperTailFlow`

```python
import event_jepa_cube as jc

# Pure-Rust causal Burst-SPOT (823k ev/s, 45.8x faster than Python, 100% alarm agreement)
res = jc.rolling_evt_calibrate_native(
    warmup_scores,
    stream_scores,
    window_size=180,
    refit_stride=16,
    threshold_quantile=0.95,
    alarm_alpha=0.05,
    exclude_anomalies=True,
    exclude_alpha=0.02,
    min_consecutive_to_exclude=3,
    winsorize_alpha=0.01,
    max_consecutive_exclusions=75,
)

# Zero-torch schema-agnostic heavy-tail scoring
htf = jc.HyperTailFlow().meta_fit(synthetic_steps=200, seed=42)
anomaly_scores = htf.score_table(arrow_table)
```

### Regenerating the Interactive HTML Tutorial

```bash
python examples/visual_capabilities_tutorial.py --out docs/capabilities-tutorial.html
open docs/capabilities-tutorial.html
```

---

## 5. Related Deep-Dive Guides

- [Interactive HTML Visual Tutorial](capabilities-tutorial.html) — Offline, single-file interactive visualizations backed by live JCube execution
- [Database Connectors Guide](database-connectors.md) — Arrow-first `jc.connect()` & automatic ODBC/DB-API fallback
- [Pure-Rust Arrow Kernels & Ontology Engine](ontology-and-rust-kernels.md) — C Data Interface, TBox/ABox governance, and edge kernels
- [TailFlow & HyperTailFlow Guide](tailflow-guide.md) — Heavy-tailed normalizing flows & Burst-SPOT EVT
- [Relational Embeddings & Decision Preservation](relation-encoders.md) — Pure-Rust `RelationEncoder` & `DecisionAudit`
- [Lean 4 Formal Verification](formal-verification.md) — `v4.36.0` `TailFlow` (`125` audited, `39` zero-axiom) + `v4.37.1` `lean-cert/` (`JCubeCert`, `10` zero-axiom DDP sharding roots)
- [Living Invariant Registry](engineering/INVARIANTS.md) — 5-Tier `INV-001`–`INV-015` enforcement map
