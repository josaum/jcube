# Pure-Rust Arrow Kernels & Ontology Engine (`v0.5.0`–`v0.5.1`)

> **Navigation:** [Docs Hub](README.md) · [Multi-Target Wheels](MULTI_TARGET_WHEELS_AND_ATLAS_INTEGRATION.md) · [Database Connectors](database-connectors.md) · [Databricks Integration](databricks.md) · [TailFlow Guide](tailflow-guide.md)

Starting in `v0.4.2`–`v0.5.1`, every core data-profiling, tail-risk, ontology-parsing, and relational edge-discovery kernel in JCube ships compiled in **pure Rust** inside `libjcube_arrow_ipc` (`cdylib`, zero PyO3/NumPy ABI coupling, zero `torch` dependency). All PyTorch modules in `event_jepa_cube` are resolved lazily via **PEP 562 `__getattr__`**, so production runtimes stay lightweight and never import `torch` unless a neural model is invoked.

---

## 1. Pure-Rust Kernel Suite (`event_jepa_cube.native_graph` & `rust/src/`)

| Python API | Rust Source | Transport | Purpose |
| :--- | :--- | :--- | :--- |
| `column_signature(col)` | `rust/src/c_data.rs`, `tail_analytics.rs` | Zero-copy Arrow C Data Interface (`FFI_ArrowArray`) | 12-feature column signature with full Int, Float, String, Date, Timestamp, Binary, and Decimal parity. |
| `table_column_signatures(table)` | `rust/src/tail_analytics.rs` | Arrow IPC + Rayon parallel | Batch 12-feature profiling across all columns of an Arrow table in parallel (`0.34 ms/col` on 100×10k). |
| `tail_profile_native(values)` | `rust/src/tail_analytics.rs` | Arrow IPC | Full Taleb SCFT + Grimshaw GPD MLE + Hill estimators + strict monotonic tail-sample & negative-$\xi$ guards. |
| `evt_calibrate_native(cal, test)` | `rust/src/tail_analytics.rs` | Arrow IPC | Pure-Rust Grimshaw GPD EVT calibration returning exceedance probabilities, surprise bits, and alarm thresholds. |
| `rolling_evt_calibrate_native(warmup, stream, ...)` | `rust/src/tail_analytics.rs` | Arrow IPC | Strictly causal pure-Rust rolling & burst-SPOT EVT (`jcube_rolling_evt_calibrate`, **823k ev/s**, **45.8×** faster than Python, Smith 1985 pole & tie-preserving guards, `MAX_ROLLING_EVT_ELEMENTS = 32_000_000`). |
| `tailflow_score_table(table, nu=4.0)` | `rust/src/tail_flow.rs` | Arrow IPC | Zero-shot correlated shrinkage-Cholesky Student-$t_\nu$ anomaly scoring over any numeric Arrow table (**2.61M rows/sec**, zero `torch`). |
| `parse_tbox_native(content, fmt=...)` | `rust/src/ontology.rs` | Arrow IPC | Zero-dependency Rust parser for Turtle (`.ttl`), JSON-LD (`.jsonld`), and N-Quads/N-Triples (`.nq`/`.nt`) returning an Arrow quad table `(subject, predicate, object, graph)`. |
| `score_edge_native(from_tbl, to_tbl)` | `rust/src/edges.rs` | Arrow IPC | Candidate many-to-one edge scoring: containment, target uniqueness, self-loops, cycle depth, and partition purity. |
| `level_split_native(child_tbl, parent_tbl)` | `rust/src/edges.rs` | Arrow IPC + Rayon | Parallel complementary fill-rate analysis separating child-owned vs. parent-inherited attributes. |
| `detect_placeholders_native(group, target)` | `rust/src/edges.rs` | Arrow IPC | Cross-group recurring sentinel/placeholder and lexical-variant detection. |
| `inherited_walk_native(child_tbl, parent_tbl)` | `rust/src/edges.rs` | Arrow IPC | Multi-hop inherited attribute walk with strict fan-out guard (raises `ValueError` on duplicate non-blank parent keys). |
| `decision_audit_native(required, observed)` | `rust/src/decision.rs` | Arrow IPC (`jcube_decision_audit_ipc`) | Pure-Rust finite-support decision-preservation audit returning deterministic collision witnesses (`Finding::Collision(Witness)` vs `PreservedOnSupport` / `Incomplete`). |
| `relation_encode_native(train, query, obs)` | `rust/src/composition.rs` | Arrow IPC (`jcube_relation_encode_ipc`) | Pure-Rust renaming-invariant conditional path embeddings (`RelationEncoder`) over `(anchor, path, value)` UInt64 batches (`MAX_WORK = 32M`, see [Relation Encoders](relation-encoders.md)). |
| `fit_multi_view_spectral_jepa(views_by_state, ...)` | `rust/src/platonic.rs` | Arrow IPC (`jcube_platonic_spectral_fit_ipc`) | Pure-Rust exact $O(D^2)$ streaming all-pairs multi-view Spectral JEPA + Jacobi symmetric eigensolver (`500×` less RAM than pair stacking; see [`HYP-015`](research/hyp015-platonic-jepa-gpu-to-rust.md)). |
| `PlatonicStaticEncoder.fit_distill(tokens, targets, ...)` | `rust/src/platonic.rs` | Arrow IPC (`jcube_platonic_static_distill_ipc`) | Rayon-parallel batched sparse-CG Ridge distiller mapping GPU/CPU Good-View JEPA teachers onto static TF-IDF/Hellinger unigram+bigram Arrow tables (+ optional 1-layer `tanh`-GELU residual). |
| `PlatonicStaticEncoder.encode_csr_arrow(tokens, ...)` | `rust/src/platonic.rs` | Arrow IPC (`jcube_platonic_static_encode_ipc`) | Zero-`torch` pure-Rust CSR runtime codec (`316k seq/s` linear 384D; `38k seq/s` 1L-GELU on Apple Silicon CPU; matches/beats 33M GPU BERT-S on Flickr30k `HYP-015`). |
| `epps_pulley_sigreg_native(embeddings, ...)` | `rust/src/platonic.rs` | Arrow IPC (`jcube_platonic_epps_pulley_sigreg_ipc`) | Deterministic sliced Epps–Pulley SIGReg using uniform-knot angle-addition recurrence (`1 cos/sin + (K-2) FMAs`, zero `(N, M, K)` allocation). |

---

## 2. Ontology-Native TBox + ABox Binding (`event_jepa_cube.ontology`)

`load_tbox(...)` compiles RDF/OWL/SKOS governance contracts (`.ttl`, `.jsonld`, `.nq`/`.nt`, or Arrow quads) into a `TBoxContract`, and `bind_ontology(tbox, abox)` binds it directly to any standard ABox connection (`jc.connect(...)`, `jc.connect_databricks(...)`, DuckDB, or `dict[str, pa.Table]`):

```python
import event_jepa_cube as jc

with jc.connect("prod.duckdb") as db:
    ont = jc.bind_ontology(tbox="commerce_tbox.ttl", abox=db)

    # 1. Profile every column in parallel (Rayon) and bind ABox columns to TBox properties
    signatures = ont.profile_table("daily_sales")
    bindings = ont.bind_columns("daily_sales")

    # 2. Deterministically audit governance invariants + zero-shot Rust tail anomalies
    audit = ont.verify_invariants(
        "daily_sales",
        period_col="period_label",
        expected_periods=["Sep 2026", "Oct 2026", "Dec 1-7 2026"],
        value_col="reported_sales_usd",
    )
    print("Non-additive basis guards:", audit["non_additive_guards"])
    print("Freshness skews:", audit["freshness_skews"])
    print("Vocabulary violations:", audit["vocabulary_violations"])
    print("Unobserved periods (empty != 0):", audit["missing_periods"])
    print("Sentinel bucket conservation:", audit["sentinel_buckets"])
    print("Top anomaly row indices:", audit["top_anomaly_rows"])
```

---

## 3. Arrow IPC Edge Discovery, Level-Split, Placeholder & Inherited-Read Kernels (`v0.5.1`)

All four relational-discovery kernels in `rust/src/edges.rs` accept standard `pyarrow.Table` / `pyarrow.Array` inputs and return typed Arrow tables or dictionaries:

```python
import pyarrow as pa
import event_jepa_cube as jc

# 1. Score a candidate many-to-one foreign-key edge (with placeholder filtering)
from_tbl = pa.table({"ref": ["P1", "P2", "N/A"], "self_key": ["C1", "C2", "C3"]})
to_tbl = pa.table({"key": ["P1", "P2"]})
edge = jc.score_edge_native(from_tbl, to_tbl, placeholders=["N/A"])

# 2. Detect recurring cross-group placeholder/sentinel strings & lexical variants
pl_tbl = jc.detect_placeholders_native(
    group_col=["g1", "g1", "g2", "g2", "g3", "g3"],
    target_col=["UNKNOWN", "A", "UNKNOWN", "B", "UNKNWN", "C"],
)

# 3. Complementary fill-rate level split (child vs. parent owned fields)
split_tbl = jc.level_split_native(child_tbl, parent_tbl)

# 4. Multi-hop inherited attribute walk (raises ValueError on duplicate parent keys)
resolved_tbl = jc.inherited_walk_native(child_tbl, parent_tbl, max_depth=2)
```

---

## 4. JCube ↔ O-Laya Ontology Alignment Bridge (`event_jepa_cube.alignment`, `olaya-align-v1`)

`event_jepa_cube.alignment` bridges JCube's pure-Rust extensional discovery and operational certification kernels to O-Laya (`leio-decision`)'s public `olaya.align.align_ontologies` engine over a typed Apache Arrow IPC contract (`olaya-align-v1`, zero hard dependency on `olaya`, zero `torch`):

1. **Stage 1 (JCube Rust):** `extract_extensional_profile(...)` + `build_extensional_priors_to_tbox(...)` compute 12-D Rayon column signatures, placeholder stripping, name-free FK discovery (`score_edge_native`), Taleb SCFT tail regimes, asymmetric value containment (`<` subsumption), and optional pair-free Gromov-Wasserstein geometry (`align_without_pairs`), emitting a typed Arrow IPC priors stream.
2. **Stage 2 (O-Laya):** `olaya.align.align_ontologies(...)` fuses intensional + extensional signals before graph structural propagation (`ppr` / `flooding_relative` / `neighbour` / `wavelet`), supports `=` and `<`/`>` subsumptions plus `1:1` / `n:1` cardinality, runs **merged-TBox OWL 2 RL coherence repair** (catching multi-hop class and property domain/range unsatisfiability), and assigns **Mirabilis Abbreviatio** warrants (`●` `SEALED`, `○` `OPEN`, `◐` `CONFLICT`, `◌` `HOLE`).
3. **Stage 3 (JCube Rust):** `audit_alignment_decisions(...)` (`jcube_decision_audit_ipc`) verifies finite-support downstream decision preservation with deterministic collision witnesses (downgrading colliding mappings to `conflict`), and `certify_aligned_abox(...)` runs TBox governance + `TailFlow` anomaly audits on the projected ABox.

```python
import event_jepa_cube as jc

report = jc.align_abox_to_ontology(
    source_abox=legacy_erp_tables,
    target_ontology="canonical_commerce.ttl",
    target_abox=reference_warehouse_tables,
    allow_subsumption=True,
    verify_tbox_invariants=True,
    decision_origins=origin_ids,
    decision_source_entities=source_cols,
    decision_required=downstream_policy_labels,
)
print(report.backend, report.axioms_verified, report.decision_preserved)
arrow_tbl = report.to_arrow()
```

See the reproducible 5-track benchmark report in [docs/benchmarks/joint-ontology-alignment.md](benchmarks/joint-ontology-alignment.md) (`scripts/benchmark_joint_alignment.py`).

---

## 5. Building & Installing Multi-Target Native Wheels

Precompiled `py3-none-<platform>` wheels (bundling `libjcube_arrow_ipc`) are published for every release across macOS (`arm64`, `x86_64`), Linux (`x86_64`, `aarch64`), and Windows (`amd64`), built in CI via [`.github/workflows/wheels.yml`](../.github/workflows/wheels.yml) (`macos-15`, `ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest`) and [`scripts/build_wheels.py`](../scripts/build_wheels.py). See [MULTI_TARGET_WHEELS_AND_ATLAS_INTEGRATION.md](MULTI_TARGET_WHEELS_AND_ATLAS_INTEGRATION.md) for wheel tags and verification details.
