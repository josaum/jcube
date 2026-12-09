# Ultracompatible Databricks Integration

> **Navigation:** [Docs Hub](README.md) · [Database Connectors](database-connectors.md) · [TailFlow Guide](tailflow-guide.md) · [Formal Verification](formal-verification.md)

JCube's Databricks integration ([`event_jepa_cube/databricks.py`](../event_jepa_cube/databricks.py)) runs seamlessly across **every** Databricks compute and client surface — Databricks Notebooks, Serverless Compute, Lakeflow Jobs, Spark Declarative Pipelines, Databricks Connect, local laptops, CI runners, and enterprise ODBC environments — while **always selecting Apache Arrow native transports first** and falling back automatically down to zero-dependency REST Arrow IPC and plain Simba Spark ODBC.

---

## 7-Tier Transport Resolution (Arrow-Native First → Plain ODBC Fallback)

```mermaid
flowchart LR
    C["jc.connect_databricks(...) / jc.connect('databricks://...')"] --> T1["1. Spark / Databricks Connect Arrow<br/>(df.toArrow())"]
    T1 --> T2["2. databricks-sql-connector<br/>(Cloud Fetch fetchall_arrow)"]
    T2 --> T3["3. databricks-sdk Statement Execution<br/>(ARROW_STREAM + EXTERNAL_LINKS)"]
    T3 --> T4["4. Zero-Dep Pure REST Arrow IPC<br/>(/api/2.0/sql/statements)"]
    T4 --> T5["5. arrow-odbc (Simba Spark ODBC)"]
    T5 --> T6["6. pyodbc Plain ODBC Fallback"]
```

| Tier | Transport | Arrow Native | Requirements |
| :--- | :--- | :--- | :--- |
| 1 | `databricks-spark-arrow` | Yes | Built-in on Databricks Notebooks/Jobs or `databricks-connect` |
| 2 | `databricks-sql-arrow` | Yes | `pip install event-jepa-cube[databricks]` (`databricks-sql-connector`) |
| 3 | `databricks-sdk-arrow` | Yes | `pip install event-jepa-cube[databricks]` (`databricks-sdk`) |
| 4 | `databricks-rest-arrow` | Yes | **None** (Python stdlib + `pyarrow`, uses `DATABRICKS_HOST` + `DATABRICKS_TOKEN` + `DATABRICKS_WAREHOUSE_ID`) |
| 5 | `arrow-odbc` | Yes | `pip install arrow-odbc` + Simba Spark ODBC Driver |
| 6 | `pyodbc` | Fallback (chunked → Arrow) | `pip install event-jepa-cube[db-odbc]` + Simba Spark ODBC Driver |

### Installation

```bash
pip install -e ".[torch,numpy]"              # Includes zero-dependency REST Arrow IPC + Spark Arrow
pip install -e ".[databricks]"               # Adds databricks-sdk + databricks-sql-connector
pip install -e ".[databricks-mlflow]"        # Adds MLflow Unity Catalog pyfunc registry support
```

---

## Quick Start: Unity Catalog → `.fit()` / `.predict()` / `.transform()` → Delta

### Inside a Databricks Notebook or Serverless Job (Zero Credentials Needed)

```python
import event_jepa_cube as jc

# Automatically detects the active SparkSession and uses Arrow-native transport
with jc.connect_databricks(catalog="my-catalog", schema="telemetry") as db:
    model = jc.TailFlow(num_blocks=4, max_epochs=50).fit(
        db.table("train_sensors"),
        target="fault",
        exclude=["device_id"],
    )

    live = db.table("live_sensors").where("event_date >= '2026-12-01'")
    preds = model.predict(live)
    latent = model.transform(live)
    scored = model.predict_arrow(live)

    # Write predictions straight back as a managed Unity Catalog Delta table
    db.write("scored_sensors", scored, mode="replace")

    # Persist checkpoint to a Unity Catalog Volume (POSIX FUSE or Files API)
    db.save_model(model, "/Volumes/my-catalog/ml/artifacts/tailflow_v1.pt")
```

### From a Laptop, CI Runner, or Container (Unified Auth: Env Vars, OAuth M2M, or `~/.databrickscfg`)

```python
import event_jepa_cube as jc

# Resolves DATABRICKS_HOST, DATABRICKS_TOKEN (or OAuth M2M), DATABRICKS_WAREHOUSE_ID, or profile
with jc.connect("databricks://adb-123.azuredatabricks.net/main/iot?warehouse_id=wh01") as db:
    print(db.transport, db.is_arrow_native)
    model = jc.TailFlow().fit(db.table("train_sensors"), target="fault")
    scored = model.predict_arrow(db.table("live_sensors"))
    db.write("scored_sensors", scored, mode="replace")
```

---

## Distributed Spark Scoring (`mapInArrow`)

Score 100M+ row Unity Catalog tables in parallel across all Databricks executors using zero-copy Apache Arrow batches:

```python
import event_jepa_cube as jc

df = spark.table("main.iot.live_sensors")  # noqa: F821
scored_df = jc.score_spark_dataframe(model, df, keep_columns=True)
scored_df.write.mode("overwrite").format("delta").saveAsTable("main.iot.scored_sensors")
```

---

## MLflow Unity Catalog Model Registry & Model Serving

Register any fitted `TailFlow` model directly into Unity Catalog (`databricks-uc`) with auto-inferred input/output signatures ready for Databricks Model Serving:

```python
import event_jepa_cube as jc

jc.log_tailflow_to_mlflow(
    model,
    registered_model_name="main.ml.tailflow_sensor_v1",
    input_example=sample_table,
)
```

---

## Databricks Lakebase (Managed Postgres)

Connect to Lakebase Postgres using our Arrow-first PostgreSQL chain (`adbc-postgresql` → `duckdb-postgres` → `connectorx` → `arrow-odbc` → `pyodbc`), with optional automatic Databricks OAuth token minting:

```python
from databricks.sdk import WorkspaceClient
import event_jepa_cube as jc

w = WorkspaceClient()
with jc.connect_lakebase(
    "ep-prod.database.cloud.databricks.com",
    "app_db",
    instance_name="prod-lakebase",
    workspace_client=w,
) as lb:
    model = jc.TailFlow().fit(lb.table("orders"), target="is_fraud")
```
