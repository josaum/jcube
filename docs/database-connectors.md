# Database Connectors (Arrow-First with Automatic ODBC Fallback)

> **Navigation:** [Docs Hub](README.md) · [Databricks Integration](databricks.md) · [TailFlow Guide](tailflow-guide.md) · [Formal Verification](formal-verification.md)

JCube provides a universal, zero-boilerplate database layer in [`event_jepa_cube/db_connectors.py`](../event_jepa_cube/db_connectors.py) that **always selects Apache Arrow native transports first** and **falls back seamlessly to plain ODBC / DB-API 2.0** whenever native Arrow drivers are unavailable.

Every query, stream, and lazy `TableRef` returns Apache Arrow (`pyarrow.Table` or `pyarrow.RecordBatchReader`) and plugs directly into `TailFlow.fit()`, `.predict()`, `.transform()`, `.score()`, `.predict_arrow()`, and `HyperTailFlow.compile_table()`.

---

## Transport Priority Architecture

```mermaid
flowchart LR
    U["jc.connect(uri)"] --> T1["Tier 1: Arrow-Native<br/>(ADBC · DuckDB-Arrow · FlightSQL · ConnectorX)"]
    T1 -- "available" --> A["Zero-Copy pyarrow.Table / RecordBatchReader"]
    T1 -- "missing or unavailable" --> T2A["Tier 2a: Arrow-over-ODBC<br/>(arrow-odbc)"]
    T2A -- "available" --> A
    T2A -- "missing or unavailable" --> T2B["Tier 2b: Plain ODBC / DB-API<br/>(pyodbc · sqlite3 · custom DB-API)"]
    T2B -- "chunked fetchmany" --> A
    A --> M["TailFlow / HyperTailFlow<br/>.fit() · .predict() · .transform() · .predict_arrow()"]
    M -- "db.write()" --> DB["Database Write-Back"]
```

### Installation Extras

DuckDB + PyArrow are already installed with the core package. Add optional drivers as needed:

```bash
pip install -e ".[torch,numpy]"   # Core + TailFlow / HyperTailFlow + DuckDB-Arrow (default)
pip install -e ".[db-arrow]"      # ADBC native drivers (PostgreSQL, SQLite, Arrow Flight SQL)
pip install -e ".[db-odbc]"       # Plain ODBC fallback (pyodbc)
pip install -e ".[db]"            # Both Arrow ADBC drivers and pyodbc fallback
```

Inspect what is installed in your current Python environment at any time:

```python
import event_jepa_cube as jc

for name, info in jc.available_db_drivers().items():
    print(f"{name:18s} available={info['available']!s:5s} arrow_native={info['arrow_native']!s:5s} ({info['install']})")
```

---

## Supported Databases & Transport Resolution Order

| Target / URI Pattern | Tier 1 (Arrow-Native, First Choice) | Tier 2a (Arrow-over-ODBC) | Tier 2b (Plain ODBC / Fallback) |
| :--- | :--- | :--- | :--- |
| `":memory:"`, `"warehouse.duckdb"`, `"duckdb:///path.duckdb"` | `duckdb-arrow` | — | — |
| `"data.parquet"`, `"events.csv"`, `"batch.arrow"`, `"s3://..."` | `duckdb-arrow` (exposed as table `"data"`) | — | — |
| `"postgresql://user:pass@host:5432/db"` | `adbc-postgresql` → `duckdb-postgres` → `connectorx` | `arrow-odbc` | `pyodbc` |
| `"sqlite:///app.db"`, `"app.sqlite"` | `adbc-sqlite` → `duckdb-sqlite` | `arrow-odbc` | `sqlite3` (stdlib) → `pyodbc` |
| `"mysql://user:pass@host:3306/db"` | `duckdb-mysql` → `connectorx` | `arrow-odbc` | `pyodbc` |
| `"flightsql://host:8815"`, `"grpc+tls://host:443"` | `adbc-flightsql` → `duckdb-airport` | — | — |
| `"snowflake://..."`, `"bigquery://..."` | `adbc-snowflake` / `adbc-bigquery` | `arrow-odbc` | `pyodbc` |
| `"mssql://..."`, `"oracle://..."`, `"clickhouse://..."` | `connectorx` | `arrow-odbc` | `pyodbc` |
| `"odbc://DSN=ERP"` or `"Driver={...};Server=...;"` | — | `arrow-odbc` | `pyodbc` |
| `connect(dbapi_connection=raw_con)` | Auto-detected if cursor exposes `fetch_arrow_table` | — | Chunked DB-API 2.0 `fetchmany` |

### Controlling Transport Selection & Inspecting Fallbacks

```python
import event_jepa_cube as jc

# Default: try Arrow-native first, automatically fall back to plain ODBC if unavailable
db = jc.connect("postgresql://alice:secret@db.internal:5432/prod")
print(db.transport)  # e.g. "adbc-postgresql", "duckdb-postgres", or "pyodbc"
print(db.is_arrow_native)  # True for ADBC / DuckDB / ConnectorX / arrow-odbc
print(db.attempted_transports)  # exact ordered chain tried
print(db.fallback_reason)  # None if Tier 1 succeeded, otherwise exact diagnostic reason
print(db.info())

# Strict Arrow-only mode (raise error instead of falling back to plain ODBC)
db_strict = jc.connect("postgresql://...", allow_odbc_fallback=False)

# Force plain ODBC explicitly (with an optional custom ODBC connection string)
db_odbc = jc.connect(
    "postgresql://...",
    driver="pyodbc",
    odbc_connection_string="Driver={PostgreSQL Unicode};Server=db.internal;Database=prod;",
)

# Wrap an existing enterprise DB-API 2.0 connection (pyodbc, oracledb, ibm_db, turbodbc, etc.)
db_wrapped = jc.connect(dbapi_connection=existing_conn)
```

---

## Lazy `TableRef` Composition & Arrow Streaming

Use `db.table(...)` or `db.sql(...)` to build lazy, composable query handles without materializing rows until needed:

```python
import event_jepa_cube as jc

with jc.connect("prod.duckdb") as db:
    # Inspect catalog and Arrow schema without scanning rows
    print(db.tables())
    print(db.schema("telemetry"))

    # Chain SQL projections, filters, ordering, and limits lazily
    train_ref = (
        db.table("telemetry")
        .select("ts", "temp", "pressure", "vibration", "fault")
        .where("ts < '2026-11-01'")
        .order_by("ts ASC")
    )
    live_ref = db.table("telemetry").where("ts >= '2026-11-01'").limit(10_000)

    # Preview top 5 rows or stream in Arrow RecordBatches
    print(train_ref.head(5))
    reader = live_ref.stream(batch_size=32_768)
    for batch in reader:
        print(batch.num_rows, batch.num_columns)
```

`TableRef` also implements `__arrow_c_stream__`, so it can be passed directly into PyArrow, DuckDB, Polars, or any Arrow C Data Interface consumer.

---

## End-to-End Database → Model → Write-Back Workflow

When you pass a `TableRef`, `pyarrow.Table`, or DataFrame to `TailFlow` or `HyperTailFlow`, `TabularArrowAdapter` handles schema bookkeeping automatically with **zero test leakage**:

1. **Feature Selection:** Automatically picks all numeric columns (excluding `target`, `time_col`, and `exclude=[...]`), or uses explicit `features=[...]`.
2. **Column-Name Alignment:** On `.predict()` / `.transform()`, columns are aligned strictly by name even if the live SQL query returns columns in a different order or includes extra ID columns. Missing required features raise a clear `ValueError` listing missing vs. available columns.
3. **Training-Only Imputation:** Missing/null/NaN numeric entries are imputed using per-column medians computed **strictly on the training split** and saved inside `model.save(...)`.
4. **Typed Arrow Write-Back:** `.predict_arrow(...)` appends `prediction`, `log_prob`, `anomaly_score`, `prob_<class>`, and optional `evt_p_value` / `evt_surprise_bits` columns directly to the source table for instant `db.write(...)`.

```python
import event_jepa_cube as jc

with jc.connect("prod.duckdb") as db:
    # Fit directly on a table (in_dim and num_classes are inferred automatically)
    model = jc.TailFlow(num_blocks=4, max_epochs=50).fit(
        db.table("train_events"),
        target="status",
        exclude=["row_id"],
    )

    # Standard scikit-learn verbs over any live query or table
    live = db.table("live_events")
    preds = model.predict(live)
    probs = model.predict_proba(live)
    latent = model.transform(live)
    reconstructed = model.inverse_transform(latent)
    accuracy = model.score(live)

    # Single-pass Arrow scoring -> persist straight back into the database
    scored = model.predict_arrow(live)
    db.write("scored_events", scored, mode="replace")
```
