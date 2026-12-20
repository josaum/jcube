"""Extensional ontology alignment engine and Arrow IPC bridge to O-Laya (zero-torch).

Unites JCube's pure-Rust extensional/data-driven discovery and certification kernels
with O-Laya's intensional, structural, OWL 2 RL, and Mirabilis Abbreviatio engine:

1. **Stage 1 — JCube Extensional Discovery (`extract_extensional_profile`,
   `build_extensional_priors_to_tbox`, `build_extensional_priors_abox_to_abox`):**
   Profiles raw databases / Arrow tables via pure-Rust Rayon column signatures
   (:func:`~event_jepa_cube.native_graph.table_column_signatures`), placeholder detection
   (:func:`~event_jepa_cube.native_graph.detect_placeholders_native`), name-free foreign-key
   containment (:func:`~event_jepa_cube.native_graph.score_edge_native`), Taleb SCFT / GPD
   tail regimes (:func:`~event_jepa_cube.native_graph.tail_profile_native`), renaming-invariant
   relational embeddings (:func:`~event_jepa_cube.native_graph.relation_encode_native`), and
   optional pair-free Gromov-Wasserstein alignment (:func:`~event_jepa_cube.platonic.align_without_pairs`).
   Emits typed Arrow IPC priors conforming to ``olaya-align-v1``.
2. **Stage 2 — O-Laya Intensional + Structural + Merged OWL 2 RL + Abbreviatio Engine:**
   Dynamically delegates to ``olaya.align.align_ontologies`` when ``leio-decision`` is
   installed (zero hard dependency on ``olaya``; degrades cleanly to a deterministic
   JCube extensional+lexical solver when ``olaya`` is absent).
3. **Stage 3 — JCube Operational & Statistical Certification (`audit_alignment_decisions`,
   `certify_aligned_abox`):**
   Verifies finite-support downstream decision preservation in pure Rust via
   :func:`~event_jepa_cube.native_graph.decision_audit_native` (downgrading colliding
   correspondences to ``conflict`` with concrete minimal witnesses) and runs TBox
   governance + zero-shot ``TailFlow`` anomaly checks via :class:`~event_jepa_cube.ontology.OntologyModel`.
"""

from __future__ import annotations

import hashlib
import heapq
import importlib
import json
import math
import os
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape
from xml.sax.saxutils import quoteattr as _xml_quoteattr

import pyarrow as pa
import pyarrow.ipc as pa_ipc

from .native_graph import (
    column_signature,
    decision_audit_native,
    detect_placeholders_native,
    relation_encode_native,
    score_edge_native,
    table_column_signatures,
    tail_profile_native,
)
from .ontology import OntologyModel, PropertyContract, TBoxContract, load_tbox

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - bare Arrow+DuckDB install
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

ALIGNMENT_WIRE_VERSION = "olaya-align-v1"
_MAX_VALUE_SKETCH = 2048
# Omit bare "na" (conflicts with North America / Namibia ISO codes); Rust cross-table
# placeholder detection still catches recurring "na" sentinels dynamically when warranted.
_STANDARD_SENTINELS = frozenset({"", "n/a", "#n/a", "null", "none", "unknown", "unk", "-", "--", "-1", "999999"})


def _require_native() -> bool:
    return os.environ.get("JCUBE_REQUIRE_NATIVE") == "1"


def _local_name(iri: str) -> str:
    if "#" in iri:
        return iri.rsplit("#", 1)[1]
    if "/" in iri:
        return iri.rsplit("/", 1)[1]
    if ":" in iri:
        return iri.rsplit(":", 1)[1]
    return iri


def _arrow_dtype_family(arrow_type: pa.DataType) -> str:
    if pa.types.is_dictionary(arrow_type):
        return _arrow_dtype_family(arrow_type.value_type)
    if pa.types.is_boolean(arrow_type):
        return "boolean"
    if pa.types.is_integer(arrow_type):
        return "integer"
    if pa.types.is_floating(arrow_type) or pa.types.is_decimal(arrow_type):
        return "float"
    if pa.types.is_date(arrow_type) or pa.types.is_timestamp(arrow_type) or pa.types.is_time(arrow_type):
        return "temporal"
    if (
        pa.types.is_binary(arrow_type)
        or pa.types.is_large_binary(arrow_type)
        or pa.types.is_fixed_size_binary(arrow_type)
    ):
        return "binary"
    return "string"


_OWL_OBJECT_PROPERTY_TYPES = frozenset(
    {
        "objectproperty",
        "transitiveproperty",
        "symmetricproperty",
        "asymmetricproperty",
        "reflexiveproperty",
        "irreflexiveproperty",
        "inversefunctionalproperty",
    }
)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _identifier_tokens(text: str) -> set[str]:
    spaced = _CAMEL_BOUNDARY_RE.sub(" ", text)
    return {tok for tok in _TOKEN_SPLIT_RE.split(spaced.lower()) if tok}


def _is_tbox_object_property(pc: PropertyContract, class_names: set[str]) -> bool:
    """Determine whether a ``PropertyContract`` is an OWL object property (vs. datatype property)."""
    local_types = {_local_name(t).lower() for t in pc.types}
    if local_types & _OWL_OBJECT_PROPERTY_TYPES:
        return True
    if any(_local_name(r) in class_names for r in pc.ranges):
        return True
    return False


def _range_dtype_family(ranges: Sequence[str]) -> str | None:
    raw_names: set[str] = set()
    tokens: set[str] = set()
    for r in ranges:
        loc = _local_name(r)
        raw_names.add(loc.lower())
        tokens.update(_identifier_tokens(loc))
    if not tokens and not raw_names:
        return None
    if tokens & {"bool", "boolean"} or raw_names & {"bool", "boolean"}:
        return "boolean"
    if tokens & {"decimal", "double", "float", "numeric", "monetary", "amount", "rate", "ratio"}:
        return "float"
    if tokens & {"integer", "int", "long", "short", "byte", "count", "quantity"} or raw_names & {
        "nonnegativeinteger",
        "positiveinteger",
        "nonpositiveinteger",
        "negativeinteger",
        "unsignedint",
        "unsignedlong",
        "unsignedshort",
        "unsignedbyte",
    }:
        return "integer"
    if tokens & {"date", "time", "timestamp", "datetime", "duration"} or raw_names & {
        "gyear",
        "gyearmonth",
        "gmonthday",
        "gday",
        "gmonth",
        "datetime",
        "datetimestamp",
    }:
        return "temporal"
    if tokens & {"string", "literal", "token", "text", "language"} or raw_names & {
        "anyuri",
        "normalizedstring",
        "nmtoken",
        "ncname",
        "qname",
    }:
        return "string"
    return None


def _dtype_compatibility(src_family: str, tgt_family: str | None) -> float:
    if tgt_family is None:
        return 0.5
    if src_family == tgt_family:
        return 1.0
    if {src_family, tgt_family} == {"integer", "float"}:
        return 0.72
    if {src_family, tgt_family} == {"string", "temporal"}:
        return 0.35
    return 0.0


def _signature_similarity(sig_a: Sequence[float], sig_b: Sequence[float]) -> float:
    """Bounded [0, 1] similarity between two 12-D pure-Rust column signatures.

    Compares active profile coordinates only: for non-numeric columns (`sig[2] == 0`),
    coordinates `3..11` are zero-padded in `rust/src/tail_analytics.rs`, so only the
    active null-fraction (`0`) and uniqueness-ratio (`1`) coordinates are scored.
    """
    if len(sig_a) != len(sig_b) or len(sig_a) < 3:
        return 0.0
    # Hard mismatch on numeric vs non-numeric flag (index 2)
    if math.isfinite(sig_a[2]) and math.isfinite(sig_b[2]) and abs(sig_a[2] - sig_b[2]) > 0.5:
        return 0.0

    is_numeric = math.isfinite(sig_a[2]) and sig_a[2] >= 0.5
    active_indices: tuple[int, ...]
    weights: tuple[float, ...]
    if not is_numeric:
        active_indices = (0, 1)
        weights = (1.2, 1.8)
    else:
        # Layout from rust/src/tail_analytics.rs (12-D column signature):
        # 0: null_rate, 1: uniq_ratio, 2: is_numeric, 3: slog_min, 4: slog_max, 5: slog_mean,
        # 6: tail_ok, 7: kappa_100, 8: hill_alpha, 9: gpd_xi, 10: top1_share, 11: mean_max_to_sum.
        # When tail profiling failed on both columns (sig[6] < 0.5), omit zero-padded slots 6..11.
        both_tail_unavailable = (
            len(sig_a) > 6 and math.isfinite(sig_a[6]) and math.isfinite(sig_b[6]) and sig_a[6] < 0.5 and sig_b[6] < 0.5
        )
        if both_tail_unavailable:
            active_indices = (0, 1, 2, 3, 4, 5)
            weights = (1.2, 1.5, 2.0, 1.2, 1.2, 1.0)
        else:
            active_indices = tuple(range(len(sig_a)))
            weights = (1.2, 1.5, 2.0, 1.2, 1.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

    num = 0.0
    den = 0.0
    for pos, idx in enumerate(active_indices):
        a = sig_a[idx]
        b = sig_b[idx]
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        w = weights[pos] if pos < len(weights) else 1.0
        scale = max(1.0, abs(a), abs(b))
        sim_i = max(0.0, 1.0 - abs(a - b) / scale)
        num += w * sim_i
        den += w
    return num / den if den > 0.0 else 0.0


def _tail_regime_compatibility(reg_a: str | None, reg_b: str | None) -> float:
    if reg_a is None or reg_b is None:
        return 0.5
    if reg_a == "insufficient_tail_sample" or reg_b == "insufficient_tail_sample":
        return 0.5
    if reg_a == reg_b:
        return 1.0
    heavy = {"extremistan_infinite_variance", "extremistan_infinite_mean"}
    if reg_a in heavy and reg_b in heavy:
        return 0.85
    if (reg_a in heavy) != (reg_b in heavy):
        return 0.15
    return 0.65


# ---------------------------------------------------------------------------
# Arrow IPC Wire Contract (matches olaya.align v1)
# ---------------------------------------------------------------------------


def extensional_priors_schema() -> pa.Schema:
    """Canonical Apache Arrow schema for extensional alignment priors (JCube -> O-Laya)."""
    return pa.schema(
        [
            pa.field("source_entity", pa.string(), nullable=False),
            pa.field("target_entity", pa.string(), nullable=False),
            pa.field("entity_kind", pa.string(), nullable=False),
            pa.field("relation", pa.string(), nullable=False),
            pa.field("prior_score", pa.float64(), nullable=False),
            pa.field("distributional_sim", pa.float64(), nullable=False),
            pa.field("structural_sim", pa.float64(), nullable=False),
            pa.field("value_containment", pa.float64(), nullable=False),
            pa.field("evidence_rows", pa.int64(), nullable=False),
            pa.field("signal_source", pa.string(), nullable=False),
        ],
        metadata={b"olaya.wire_version": ALIGNMENT_WIRE_VERSION.encode("utf-8")},
    )


@dataclass(frozen=True)
class ExtensionalPriorRecord:
    """One data-derived alignment prior between a source and target ontology entity."""

    source_entity: str
    target_entity: str
    entity_kind: str
    relation: str
    prior_score: float
    distributional_sim: float
    structural_sim: float
    value_containment: float
    evidence_rows: int
    signal_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_entity": self.source_entity,
            "target_entity": self.target_entity,
            "entity_kind": self.entity_kind,
            "relation": self.relation,
            "prior_score": round(float(self.prior_score), 6),
            "distributional_sim": round(float(self.distributional_sim), 6),
            "structural_sim": round(float(self.structural_sim), 6),
            "value_containment": round(float(self.value_containment), 6),
            "evidence_rows": int(self.evidence_rows),
            "signal_source": self.signal_source,
        }


def pack_extensional_priors(priors: Sequence[ExtensionalPriorRecord]) -> pa.Table:
    """Pack extensional prior records into a typed Arrow table matching ``olaya-align-v1``."""
    return pa.table(
        {
            "source_entity": pa.array([p.source_entity for p in priors], type=pa.string()),
            "target_entity": pa.array([p.target_entity for p in priors], type=pa.string()),
            "entity_kind": pa.array([p.entity_kind for p in priors], type=pa.string()),
            "relation": pa.array([p.relation for p in priors], type=pa.string()),
            "prior_score": pa.array([float(p.prior_score) for p in priors], type=pa.float64()),
            "distributional_sim": pa.array([float(p.distributional_sim) for p in priors], type=pa.float64()),
            "structural_sim": pa.array([float(p.structural_sim) for p in priors], type=pa.float64()),
            "value_containment": pa.array([float(p.value_containment) for p in priors], type=pa.float64()),
            "evidence_rows": pa.array([int(p.evidence_rows) for p in priors], type=pa.int64()),
            "signal_source": pa.array([p.signal_source for p in priors], type=pa.string()),
        },
        schema=extensional_priors_schema(),
    )


def priors_to_ipc(table: pa.Table) -> bytes:
    """Serialize an extensional priors Arrow table into an Arrow IPC stream byte buffer."""
    sink = pa.BufferOutputStream()
    with pa_ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return bytes(sink.getvalue().to_pybytes())


# ---------------------------------------------------------------------------
# Stage 1: Pure-Rust Extensional Profiling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnProfile:
    """Pure-Rust distributional, placeholder, and tail profile of one ABox column."""

    table: str
    column: str
    qualified_name: str
    arrow_type: str
    dtype_family: str
    signature: tuple[float, ...]
    row_count: int
    non_null_count: int
    distinct_count: int
    uniqueness_ratio: float
    placeholders: tuple[str, ...]
    sample_values: frozenset[str]
    tail_regime: str | None
    is_key_candidate: bool
    sketch_hash_bound: int | None = None


@dataclass(frozen=True)
class DiscoveredForeignKey:
    """Name-free many-to-one or inheritance edge discovered via Rust ``score_edge_native``."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str
    containment: float
    target_unique: bool
    from_unique: bool
    cycle_depth: int
    is_self_ref: bool


@dataclass
class ExtensionalProfile:
    """Complete name-free extensional profile of a relational / Arrow ABox."""

    name: str
    tables: dict[str, int]
    columns: dict[str, ColumnProfile]
    foreign_keys: list[DiscoveredForeignKey] = field(default_factory=list)
    placeholders: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def fk_by_column(self) -> dict[str, DiscoveredForeignKey]:
        return {f"{fk.from_table}.{fk.from_column}": fk for fk in self.foreign_keys}

    def fk_target_columns(self) -> set[str]:
        """Return qualified ``table.column`` names referenced as primary keys by discovered FKs."""
        return {f"{fk.to_table}.{fk.to_column}" for fk in self.foreign_keys if not fk.is_self_ref}

    def summary(self, *, max_columns: int = 20) -> str:
        """Render a concise human-readable summary of profiled tables, FKs, placeholders, and tails."""
        lines = [
            f"ExtensionalProfile({self.name}): tables={len(self.tables)} columns={len(self.columns)} "
            f"fks={len(self.foreign_keys)} placeholder_cols={len(self.placeholders)}",
        ]
        for tname in sorted(self.tables):
            t_cols = [c for c in self.columns.values() if c.table == tname]
            lines.append(f"  table {tname}: {self.tables[tname]} rows, {len(t_cols)} cols")
        for fk in self.foreign_keys:
            lines.append(
                f"  fk {fk.from_table}.{fk.from_column} -> {fk.to_table}.{fk.to_column} "
                f"(containment={fk.containment:.3f}, target_unique={fk.target_unique})"
            )
        shown = sorted(self.columns.values(), key=lambda c: c.qualified_name)[: max(0, max_columns)]
        for cp in shown:
            tags: list[str] = [cp.dtype_family, f"distinct={cp.distinct_count}"]
            if cp.is_key_candidate:
                tags.append("key")
            if cp.tail_regime:
                tags.append(f"tail={cp.tail_regime}")
            if cp.placeholders:
                tags.append(f"placeholders={list(cp.placeholders)}")
            lines.append(f"  col {cp.qualified_name} [{', '.join(tags)}]")
        if len(self.columns) > len(shown):
            lines.append(f"  ... (+{len(self.columns) - len(shown)} more columns)")
        return "\n".join(lines)

    def to_candidate_tbox_dict(self) -> dict[str, Any]:
        """Synthesize an O-Laya-compatible ontology JSON dict from ABox tables & discovered FKs.

        Tables become OWL classes; columns become datatype properties (with ``rdfs:domain``
        set to their table); discovered foreign keys become object properties linking
        source tables to target tables (and 1:1 inheritance FKs add ``rdfs:subClassOf``).
        """
        fk_map = self.fk_by_column()
        fk_table_pairs = {(fk.from_table, fk.to_table) for fk in self.foreign_keys if fk.from_table != fk.to_table}
        unique_fk_col_pairs = {
            (fk.from_table, fk.from_column, fk.to_table, fk.to_column)
            for fk in self.foreign_keys
            if fk.from_table != fk.to_table and fk.from_unique and fk.target_unique
        }
        table_parents: dict[str, set[str]] = defaultdict(set)
        for fk in self.foreign_keys:
            if (
                fk.from_table != fk.to_table
                and fk.target_unique
                and fk.from_unique
                and fk.containment >= 0.90
                and (fk.to_table, fk.from_table) not in fk_table_pairs
            ):
                from_cp = self.columns.get(f"{fk.from_table}.{fk.from_column}")
                to_cp = self.columns.get(f"{fk.to_table}.{fk.to_column}")
                # Only infer Table-Per-Type IS-A inheritance for a clean, non-null shared primary key
                # with strict subset cardinality (distinct_count < target distinct_count) and no mutual FK cycle.
                other_keys = [
                    c
                    for c in self.columns.values()
                    if c.table == fk.from_table and c.column != fk.from_column and c.is_key_candidate
                ]
                if (
                    from_cp is not None
                    and to_cp is not None
                    and from_cp.distinct_count < to_cp.distinct_count
                    and from_cp.non_null_count == from_cp.row_count
                    and not from_cp.placeholders
                    and not other_keys
                ):
                    table_parents[fk.from_table].add(fk.to_table)

        # Guarantee emitted rdfs:subClassOf graph is strictly acyclic (remove any edge participating in a cycle).
        def _can_reach(start: str, goal: str) -> bool:
            seen: set[str] = set()
            stack = [start]
            while stack:
                node = stack.pop()
                if node == goal:
                    return True
                if node in seen:
                    continue
                seen.add(node)
                stack.extend(table_parents.get(node, ()))
            return False

        cyclic_edges = [
            (child, parent)
            for child, parents in table_parents.items()
            for parent in parents
            if _can_reach(parent, child)
        ]
        for child, parent in cyclic_edges:
            table_parents[child].discard(parent)

        concepts: list[dict[str, Any]] = []
        for tname in sorted(self.tables):
            concepts.append(
                {
                    "curie": tname,
                    "label": tname,
                    "description": f"Relational table {tname} ({self.tables[tname]} rows)",
                    "parents": sorted(table_parents.get(tname, set())),
                    "disjoint_with": [],
                    "synonyms": [],
                    "metadata": {"source": "jcube_extensional", "row_count": self.tables[tname]},
                }
            )

        properties: list[dict[str, Any]] = []
        for qname in sorted(self.columns):
            cp = self.columns[qname]
            col_fk = fk_map.get(qname)
            # Mutual 1:1 unique FKs between sole primary keys (e.g., auto-increment 1..N PKs)
            # must remain datatype primary keys rather than turning into spurious object properties.
            if col_fk is not None and (
                (col_fk.to_table, col_fk.to_column, col_fk.from_table, col_fk.from_column) in unique_fk_col_pairs
            ):
                other_src_keys = [
                    c
                    for c in self.columns.values()
                    if c.table == cp.table and c.column != cp.column and c.is_key_candidate
                ]
                if not other_src_keys:
                    col_fk = None
            if col_fk is not None:
                properties.append(
                    {
                        "curie": qname,
                        "label": cp.column,
                        "description": f"Foreign key {qname} -> {col_fk.to_table}.{col_fk.to_column}",
                        "parents": [],
                        "domains": [cp.table],
                        "ranges": [col_fk.to_table],
                        "inverses": [],
                        "is_functional": True,
                        "metadata": {
                            "kind": "object",
                            "column": cp.column,
                            "table": cp.table,
                            "containment": col_fk.containment,
                        },
                    }
                )
            else:
                properties.append(
                    {
                        "curie": qname,
                        "label": cp.column,
                        "description": f"Column {qname} ({cp.dtype_family})",
                        "parents": [],
                        "domains": [cp.table],
                        "ranges": [],
                        "inverses": [],
                        "is_functional": cp.is_key_candidate,
                        "metadata": {
                            "kind": "datatype",
                            "datatype": cp.dtype_family,
                            "column": cp.column,
                            "table": cp.table,
                            "tail_regime": cp.tail_regime,
                        },
                    }
                )
        return {"name": self.name, "concepts": concepts, "properties": properties}


def _load_abox_tables(abox: Any, *, sample_limit: int | None = None) -> dict[str, pa.Table]:
    """Read tables from any JCube ABox source (Arrow dict, pa.Table, DuckDB, or jc.connect)."""
    if isinstance(abox, pa.Table):
        tbl = abox.slice(0, sample_limit) if sample_limit is not None else abox
        return {"table": tbl}
    if isinstance(abox, Mapping):
        out: dict[str, pa.Table] = {}
        for name in sorted(abox):
            t = abox[name]
            if not isinstance(t, pa.Table):
                raise TypeError(f"ABox mapping value for {name!r} must be pyarrow.Table, got {type(t).__name__}")
            out[str(name)] = t.slice(0, sample_limit) if sample_limit is not None else t
        return out
    # JCube DatabaseConnector / DatabricksConnector
    if hasattr(abox, "tables") and callable(abox.tables) and hasattr(abox, "table"):
        out = {}
        for tname in sorted(str(x) for x in abox.tables()):
            ref = abox.table(tname)
            if sample_limit is not None and hasattr(ref, "limit"):
                ref = ref.limit(sample_limit)
            out[tname] = ref.to_arrow()
        return out
    # DuckDB connection
    if hasattr(abox, "sql") and callable(abox.sql):
        names = [str(r[0]) for r in abox.sql("SHOW TABLES").fetchall()]
        out = {}
        lim = f" LIMIT {int(sample_limit)}" if sample_limit is not None else ""
        for tname in sorted(names):
            escaped = tname.replace('"', '""')
            out[tname] = abox.sql(f'SELECT * FROM "{escaped}"{lim}').to_arrow_table()
        return out
    raise TypeError(f"Unsupported ABox source type: {type(abox).__name__}")


def _decode_dict_col(col: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """Decode top-level Arrow dictionary-encoded columns to their value type before native FFI."""
    if pa.types.is_dictionary(col.type):
        return col.cast(col.type.value_type)
    return col


def _stable_sketch_hash(value: str) -> int:
    """Deterministic case-insensitive 64-bit SHA-256 prefix for order-invariant bottom-k sketches."""
    return int.from_bytes(hashlib.sha256(value.lower().encode("utf-8")).digest()[:8], "big")


def _extract_column_strings_clean(
    col: pa.Array | pa.ChunkedArray,
    placeholders: set[str],
    *,
    max_sketch: int = _MAX_VALUE_SKETCH,
) -> tuple[int, int, frozenset[str], set[str], int | None]:
    """Extract exact non-null/distinct counts and an order-invariant bottom-k value sketch.

    Returns ``(non_null_count, exact_distinct_count, bottom_k_sketch, found_placeholders, max_sketch_hash)``.
    Computing exact distinct count prevents key-uniqueness collapse on tables with ``> max_sketch`` rows,
    while the bottom-k hash sketch guarantees identical representatives regardless of row ordering.
    """
    raw = col.to_pylist()
    non_null = 0
    all_distinct: set[str] = set()
    found_placeholders: set[str] = set()
    for val in raw:
        if val is None:
            continue
        s = str(val).strip()
        low = s.lower()
        if low in placeholders or low in _STANDARD_SENTINELS:
            found_placeholders.add(s)
            continue
        non_null += 1
        all_distinct.add(s)

    exact_distinct = len(all_distinct)
    if exact_distinct <= max_sketch:
        return non_null, exact_distinct, frozenset(all_distinct), found_placeholders, None

    # Deterministic bottom-k sketch (smallest SHA-256 digests)
    smallest = heapq.nsmallest(max_sketch, ((_stable_sketch_hash(v), v) for v in all_distinct))
    max_h = smallest[-1][0] if smallest else None
    sketch = frozenset(v for _, v in smallest)
    return non_null, exact_distinct, sketch, found_placeholders, max_h


def _numeric_values_for_tail(col: pa.Array | pa.ChunkedArray) -> list[float]:
    out: list[float] = []
    for val in col.to_pylist():
        if val is None:
            continue
        try:
            f = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def extract_extensional_profile(
    abox: Any,
    *,
    name: str = "abox",
    sample_limit: int | None = 20_000,
    fk_min_containment: float = 0.80,
    seed: int = 42,
) -> ExtensionalProfile:
    """Profile an ABox database or Arrow table dict using JCube's pure-Rust kernels."""
    tables = _load_abox_tables(abox, sample_limit=sample_limit)
    table_counts: dict[str, int] = {}
    columns: dict[str, ColumnProfile] = {}
    col_ordinal: dict[str, int] = {}
    detected_placeholders: dict[str, tuple[str, ...]] = {}
    sketch_hash_bound: dict[str, int | None] = {}

    # 1. Cross-table string placeholder detection (grouped by table, excluding integers so 0/1 stay intact)
    group_labels: list[str] = []
    target_vals: list[str] = []
    for tname in sorted(tables):
        tbl = tables[tname]
        for cname in tbl.column_names:
            fam = _arrow_dtype_family(tbl.schema.field(cname).type)
            if fam == "string":
                sample_col = tbl.column(cname).slice(0, min(tbl.num_rows, 1024)).to_pylist()
                non_empty = [str(v).strip() for v in sample_col if v is not None and str(v).strip()]
                n_distinct = len(set(non_empty))
                # Only feed non-key medium-cardinality string columns so neither small shared enums
                # nor unique primary-key / shared-FK entity-ID domains are mistaken for placeholders.
                if n_distinct >= 6 and (float(n_distinct) / float(len(non_empty))) < 0.90:
                    for v in non_empty:
                        group_labels.append(tname)
                        target_vals.append(v)

    global_placeholders: set[str] = set()
    if len(set(group_labels)) >= 3 and group_labels:
        pl_tbl = detect_placeholders_native(group_labels, target_vals, min_groups=3, min_group_share=0.5)
        if pl_tbl is None and _require_native():
            raise RuntimeError("JCUBE_REQUIRE_NATIVE=1 set, but jcube_detect_placeholders_ipc is unavailable")
        # True global sentinels are sparse (<= 5 recurring tokens); larger intersections across
        # >= 3 tables indicate shared foreign-key / lookup vocabularies rather than placeholders.
        if pl_tbl is not None and 0 < pl_tbl.num_rows <= 5:
            val_col = "value" if "value" in pl_tbl.column_names else pl_tbl.column_names[0]
            for v in pl_tbl.column(val_col).to_pylist():
                if v is not None:
                    global_placeholders.add(str(v).strip().lower())

    for tname in sorted(tables):
        tbl = tables[tname]
        table_counts[tname] = int(tbl.num_rows)
        sigs = table_column_signatures(tbl, seed=seed)
        if sigs is None:
            if _require_native():
                raise RuntimeError("JCUBE_REQUIRE_NATIVE=1 set, but jcube_table_column_signatures is unavailable")
            sigs = {
                c: column_signature(_decode_dict_col(tbl.column(c)), seed=seed) or [0.0] * 12 for c in tbl.column_names
            }
        for col_idx, cname in enumerate(tbl.column_names):
            qname = f"{tname}.{cname}"
            col_ordinal[qname] = col_idx
            field_type = tbl.schema.field(cname).type
            fam = _arrow_dtype_family(field_type)
            non_null, distinct, sketch, found_pl, max_h = _extract_column_strings_clean(
                tbl.column(cname),
                global_placeholders,
            )
            sketch_hash_bound[qname] = max_h
            uniq_ratio = float(distinct) / float(max(non_null, 1)) if non_null > 0 else 0.0
            tail_reg: str | None = None
            if fam in ("integer", "float") and non_null >= 30:
                nums = _numeric_values_for_tail(tbl.column(cname))
                pos = [v for v in nums if v > 0.0]
                if len(pos) >= 30:
                    try:
                        # Respect INV-004 defaults (gpd_quantile=0.95, min_tail_exceedances=20)
                        tp = tail_profile_native(pos, gpd_quantile=0.95, min_tail_exceedances=20)
                        if tp is not None and "regime" in tp:
                            tail_reg = str(tp["regime"])
                    except (RuntimeError, ValueError):
                        tail_reg = "insufficient_tail_sample"
                else:
                    tail_reg = "insufficient_tail_sample"
            non_null_ratio = float(non_null) / float(max(int(tbl.num_rows), 1)) if tbl.num_rows > 0 else 0.0
            is_key = fam in ("integer", "string") and non_null >= 2 and uniq_ratio >= 0.90 and non_null_ratio >= 0.90
            pl_tuple = tuple(sorted(found_pl))
            if pl_tuple:
                detected_placeholders[qname] = pl_tuple
            raw_sig = sigs.get(cname, [])
            sig_vec = tuple(float(x) for x in raw_sig) if len(raw_sig) == 12 else (0.0,) * 12
            columns[qname] = ColumnProfile(
                table=tname,
                column=cname,
                qualified_name=qname,
                arrow_type=str(field_type),
                dtype_family=fam,
                signature=sig_vec,
                row_count=int(tbl.num_rows),
                non_null_count=non_null,
                distinct_count=distinct,
                uniqueness_ratio=uniq_ratio,
                placeholders=pl_tuple,
                sample_values=sketch,
                tail_regime=tail_reg,
                is_key_candidate=is_key,
                sketch_hash_bound=max_h,
            )

    # 2. Name-free foreign key discovery via pure-Rust score_edge_native
    key_candidates = [cp for cp in columns.values() if cp.is_key_candidate]
    pk_by_table: dict[str, ColumnProfile] = {}
    for kp in sorted(
        key_candidates, key=lambda c: (-c.uniqueness_ratio, col_ordinal.get(c.qualified_name, 0), c.qualified_name)
    ):
        if kp.table not in pk_by_table:
            pk_by_table[kp.table] = kp
    foreign_keys: list[DiscoveredForeignKey] = []
    pl_list = sorted(global_placeholders | _STANDARD_SENTINELS)

    for src_cp in sorted(columns.values(), key=lambda c: c.qualified_name):
        if src_cp.dtype_family not in ("integer", "string") or src_cp.non_null_count < 2:
            continue
        best_fk: DiscoveredForeignKey | None = None
        best_rank: tuple[float, int, int, int, int] | None = None
        for tgt_cp in key_candidates:
            if src_cp.qualified_name == tgt_cp.qualified_name:
                continue
            if src_cp.dtype_family != tgt_cp.dtype_family:
                continue
            if not src_cp.sample_values or not tgt_cp.sample_values:
                continue
            # Windowed bottom-k containment pre-filter (scale-invariant above _MAX_VALUE_SKETCH rows)
            tgt_bound = sketch_hash_bound.get(tgt_cp.qualified_name)
            if tgt_bound is None:
                eval_src = src_cp.sample_values
            else:
                eval_src = frozenset(v for v in src_cp.sample_values if _stable_sketch_hash(v) <= tgt_bound)
            if eval_src:
                quick_overlap = len(eval_src & tgt_cp.sample_values) / float(len(eval_src))
                if quick_overlap < fk_min_containment * 0.65:
                    continue
            else:
                quick_overlap = 0.0

            is_self = src_cp.table == tgt_cp.table
            ref_col = _decode_dict_col(tables[src_cp.table].column(src_cp.column))
            key_col = _decode_dict_col(tables[tgt_cp.table].column(tgt_cp.column))
            if is_self:
                # For self-referential FKs, each row's own key must be the referenced column tgt_cp
                # (never an unrelated earlier unique column) so self-loops and multi-hop cycles are exact.
                from_tbl = pa.table(
                    {
                        "ref": ref_col,
                        "self_key": key_col,
                    }
                )
            else:
                from_tbl = pa.table({"ref": ref_col})
            to_tbl = pa.table({"key": key_col})
            edge = score_edge_native(
                from_tbl,
                to_tbl,
                placeholders=pl_list,
                is_self_ref=is_self,
            )
            if edge is None:
                if _require_native():
                    raise RuntimeError("JCUBE_REQUIRE_NATIVE=1 set, but jcube_score_edge_ipc is unavailable")
                # Pure-Python fallback when JCUBE_NO_RUST=1 (mirrors Rust key_blank_rows == 0)
                cont = quick_overlap
                t_uniq = (
                    tgt_cp.uniqueness_ratio >= 0.99
                    and tgt_cp.non_null_count == tgt_cp.row_count
                    and not tgt_cp.placeholders
                )
                c_depth = 0
            else:
                cont = float(edge.get("row_containment", edge.get("value_containment", 0.0)))
                t_uniq = bool(edge.get("key_unique", False))
                c_depth = 1 if float(edge.get("cycle_rate", 0.0)) > 0.0 else 0
            if t_uniq and cont >= fk_min_containment:
                cand = DiscoveredForeignKey(
                    from_table=src_cp.table,
                    from_column=src_cp.column,
                    to_table=tgt_cp.table,
                    to_column=tgt_cp.column,
                    containment=cont,
                    target_unique=t_uniq,
                    from_unique=src_cp.is_key_candidate,
                    cycle_depth=c_depth,
                    is_self_ref=is_self,
                )
                is_tgt_pk = int(
                    tgt_cp.table in pk_by_table and pk_by_table[tgt_cp.table].qualified_name == tgt_cp.qualified_name
                )
                cand_rank = (
                    round(cand.containment, 6),
                    int(not cand.is_self_ref),
                    is_tgt_pk,
                    -col_ordinal.get(tgt_cp.qualified_name, 0),
                    -len(tables[tgt_cp.table].column_names),
                )
                if best_rank is None or cand_rank > best_rank:
                    best_fk = cand
                    best_rank = cand_rank
        if best_fk is not None:
            foreign_keys.append(best_fk)

    return ExtensionalProfile(
        name=name,
        tables=table_counts,
        columns=columns,
        foreign_keys=foreign_keys,
        placeholders=detected_placeholders,
    )


# ---------------------------------------------------------------------------
# Stage 1b: Extensional Prior Generation (Column Signatures, Containment, GW, RelationEncoder)
# ---------------------------------------------------------------------------


def _pair_free_gw_column_bonus(
    src_cols: Sequence[ColumnProfile],
    tgt_cols: Sequence[ColumnProfile],
    *,
    seed: int = 42,
) -> dict[tuple[str, str], float]:
    """Optional zero-pair Gromov-Wasserstein geometric similarity over 12-D column signatures."""
    if not _HAS_NUMPY or len(src_cols) < 4 or len(tgt_cols) < 4:
        return {}
    from .platonic import align_without_pairs

    def _clean_mat(cols: Sequence[ColumnProfile]) -> Any:
        rows = []
        for c in cols:
            sig = c.signature if len(c.signature) == 12 else (0.0,) * 12
            vec = [float(x) if math.isfinite(x) else 0.0 for x in sig]
            # Log-compress extreme magnitude coordinates for stable Euclidean geometry
            rows.append([math.copysign(math.log1p(abs(v)), v) for v in vec])
        return np.asarray(rows, dtype=np.float64)

    try:
        xs = _clean_mat(src_cols)
        xt = _clean_mat(tgt_cols)
        # Require non-degenerate variance on both clouds
        if xs.ndim != 2 or xt.ndim != 2 or float(np.std(xs)) < 1e-8 or float(np.std(xt)) < 1e-8:
            return {}
        res = align_without_pairs(
            xs,
            xt,
            max_dim=min(4, len(src_cols) - 1, len(tgt_cols) - 1),
            max_landmarks=min(32, len(src_cols), len(tgt_cols)),
            n_restarts=3,
            seed=seed,
        )
        s_proj = res.map_source(xs)
        t_proj = res.project_target(xt)
    except Exception:
        return {}

    sn = np.linalg.norm(s_proj, axis=1, keepdims=True)
    tn = np.linalg.norm(t_proj, axis=1, keepdims=True)
    s_unit = s_proj / np.where(sn > 1e-12, sn, 1.0)
    t_unit = t_proj / np.where(tn > 1e-12, tn, 1.0)
    sim = s_unit @ t_unit.T
    out: dict[tuple[str, str], float] = {}
    for i, sc in enumerate(src_cols):
        for j, tc in enumerate(tgt_cols):
            val = max(0.0, float(sim[i, j]))
            if val > 0.0:
                out[(sc.qualified_name, tc.qualified_name)] = val
    return out


def align_views_via_relation_encoder(
    train_anchors: Sequence[int],
    query_anchors: Sequence[int],
    source_observations: pa.Table,
    target_observations: pa.Table,
) -> dict[str, Any]:
    """Align two anonymous relational views over shared entity anchors using Rust ``RelationEncoder``.

    Both observation tables must have UInt64 columns ``(anchor, path, value)`` and are
    invariant to renaming columns, paths, or vocabularies.
    """
    src_res = relation_encode_native(train_anchors, query_anchors, source_observations)
    tgt_res = relation_encode_native(train_anchors, query_anchors, target_observations)
    if src_res is None or tgt_res is None:
        raise RuntimeError("Native Rust jcube_relation_encode_ipc kernel unavailable")
    src_tbl, src_meta = src_res
    tgt_tbl, tgt_meta = tgt_res

    src_anchors = [int(a) for a in src_tbl.column("anchor").to_pylist()]
    src_is_train = [bool(x) for x in src_tbl.column("is_train").to_pylist()]
    src_vecs = [list(v) for v in src_tbl.column("embedding").to_pylist()]
    tgt_anchors = [int(a) for a in tgt_tbl.column("anchor").to_pylist()]
    tgt_vecs = [list(v) for v in tgt_tbl.column("embedding").to_pylist()]

    src_by_id = dict(zip(src_anchors, src_vecs, strict=True))
    tgt_by_id = dict(zip(tgt_anchors, tgt_vecs, strict=True))
    query_ids = [a for a, is_tr in zip(src_anchors, src_is_train, strict=True) if not is_tr and a in tgt_by_id]

    cosines: list[float] = []
    matched_top1 = 0
    for qid in query_ids:
        sv = src_by_id[qid]
        sn = math.sqrt(sum(x * x for x in sv))
        if sn <= 1e-12:
            cosines.append(0.0)
            continue
        best_id = -1
        best_cos = -2.0
        for cand_id in query_ids:
            tv = tgt_by_id[cand_id]
            tn = math.sqrt(sum(x * x for x in tv))
            if tn <= 1e-12:
                c = 0.0
            else:
                c = sum(a * b for a, b in zip(sv, tv, strict=True)) / (sn * tn)
            if cand_id == qid:
                cosines.append(c)
            if tn > 1e-12 and c > best_cos:
                best_cos = c
                best_id = cand_id
        if best_id == qid:
            matched_top1 += 1

    mean_cos = sum(cosines) / float(len(cosines)) if cosines else 0.0
    top1_acc = float(matched_top1) / float(len(query_ids)) if query_ids else 0.0
    return {
        "source_metadata": src_meta,
        "target_metadata": tgt_meta,
        "query_count": len(query_ids),
        "query_top1_accuracy": round(top1_acc, 4),
        "mean_query_cosine": round(mean_cos, 4),
        "source_embeddings": src_tbl,
        "target_embeddings": tgt_tbl,
    }


def _tbox_property_descriptors(target_tbox: TBoxContract | Any) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Extract normalized class/property metadata from either JCube ``TBoxContract`` or O-Laya ``Ontology``."""
    if isinstance(target_tbox, TBoxContract):
        classes = sorted({_local_name(c) for c in target_tbox.classes})
        class_set = set(classes)
        props: dict[str, dict[str, Any]] = {}
        for pname, pc in sorted(target_tbox.properties.items()):
            is_obj = _is_tbox_object_property(pc, class_set)
            props[pname] = {
                "domains": sorted({_local_name(d) for d in pc.domains}),
                "ranges": list(pc.ranges),
                "dtype_family": None if is_obj else _range_dtype_family(pc.ranges),
                "allowed_values": set(pc.allowed_values),
                "sentinel_values": set(pc.sentinel_values),
                "aliases": set(pc.aliases),
                "is_functional": pc.is_functional,
                "is_non_additive": pc.is_non_additive,
                "is_freshness": pc.is_freshness,
                "unit": pc.unit,
                "kind": "object" if is_obj else "datatype",
            }
        return classes, props

    # O-Laya Ontology object duck-typing (zero hard import of olaya)
    if hasattr(target_tbox, "concepts") and hasattr(target_tbox, "properties"):
        classes = sorted(str(c) for c in target_tbox.concepts)
        props = {}
        for pname, p in sorted(target_tbox.properties.items()):
            meta = getattr(p, "metadata", {}) or {}
            ranges = list(getattr(p, "ranges", ()))
            dt = meta.get("datatype")
            if dt:
                ranges = ranges + [str(dt)]
            kind = str(meta.get("kind", "object" if getattr(p, "ranges", ()) else "datatype"))
            allowed = set(str(x) for x in meta.get("allowed_values", ()))
            sentinels = set(str(x) for x in meta.get("sentinel_values", ()))
            props[str(pname)] = {
                "domains": sorted(str(d) for d in getattr(p, "domains", ())),
                "ranges": ranges,
                "dtype_family": None if kind == "object" else _range_dtype_family(ranges),
                "allowed_values": allowed,
                "sentinel_values": sentinels,
                "aliases": set(str(x) for x in meta.get("aliases", ())),
                "is_functional": bool(getattr(p, "is_functional", False)),
                "is_non_additive": bool(meta.get("is_non_additive", False)),
                "is_freshness": bool(meta.get("is_freshness", False)),
                "unit": meta.get("unit"),
                "kind": kind,
            }
        return classes, props

    raise TypeError(f"Unsupported target TBox type: {type(target_tbox).__name__}")


def build_extensional_priors_to_tbox(
    source_profile: ExtensionalProfile,
    target_tbox: TBoxContract | Any,
    *,
    target_abox: Any | None = None,
    target_column_map: Mapping[str, str] | None = None,
    use_gw: bool = True,
    min_prior: float = 0.20,
    seed: int = 42,
) -> pa.Table:
    """Compute typed Arrow extensional alignment priors from a profiled ABox to a target TBox.

    When ``target_abox`` is provided (e.g., a reference warehouse sample already aligned to
    ``target_tbox``), computes full 12-D pure-Rust signature similarity, value-set Jaccard
    and asymmetric containment (emitting ``<`` subsumption priors), Taleb SCFT tail-regime
    compatibility, and pair-free Gromov-Wasserstein geometric similarity.
    """
    tgt_classes, tgt_props = _tbox_property_descriptors(target_tbox)
    tgt_profile: ExtensionalProfile | None = None
    tgt_col_by_prop: dict[str, ColumnProfile] = {}

    if target_abox is not None:
        tgt_profile = (
            target_abox
            if isinstance(target_abox, ExtensionalProfile)
            else extract_extensional_profile(target_abox, name="target_abox", seed=seed)
        )
        # Multi-pass priority binding from target ABox columns to target TBox properties:
        # 1) explicit target_column_map, 2) exact qualified name, 3) domain-matched local name,
        # 4) fallback unqualified local name — prevents alphabetically earlier unrelated tables
        # from stealing a domain-scoped or explicitly mapped property.
        sorted_tgt_cols = sorted(tgt_profile.columns.items())
        used_tgt_qnames: set[str] = set()

        # Pass 1: explicit target_column_map
        if target_column_map is not None:
            for qname, cp in sorted_tgt_cols:
                mapped_prop = target_column_map.get(qname) or target_column_map.get(cp.column)
                if mapped_prop is not None and mapped_prop not in tgt_col_by_prop:
                    tgt_col_by_prop[mapped_prop] = cp
                    used_tgt_qnames.add(qname)

        # Pass 2: exact qualified name match
        for qname, cp in sorted_tgt_cols:
            if qname in used_tgt_qnames:
                continue
            if qname in tgt_props and qname not in tgt_col_by_prop:
                tgt_col_by_prop[qname] = cp
                used_tgt_qnames.add(qname)

        # Pass 3: domain-matched local name
        for qname, cp in sorted_tgt_cols:
            if qname in used_tgt_qnames:
                continue
            for pname, pinfo in tgt_props.items():
                if pname in tgt_col_by_prop:
                    continue
                if _local_name(pname).lower() == cp.column.lower() and (
                    cp.table in pinfo["domains"]
                    or any(_local_name(d).lower() == cp.table.lower() for d in pinfo["domains"])
                ):
                    tgt_col_by_prop[pname] = cp
                    used_tgt_qnames.add(qname)
                    break

        # Pass 4: fallback unqualified local-name match
        for qname, cp in sorted_tgt_cols:
            if qname in used_tgt_qnames:
                continue
            if cp.column in tgt_props and cp.column not in tgt_col_by_prop:
                tgt_col_by_prop[cp.column] = cp
                used_tgt_qnames.add(qname)
                continue
            for pname in tgt_props:
                if pname not in tgt_col_by_prop and _local_name(pname).lower() == cp.column.lower():
                    tgt_col_by_prop[pname] = cp
                    used_tgt_qnames.add(qname)
                    break

    gw_bonus: dict[tuple[str, str], float] = {}
    if use_gw and tgt_profile is not None:
        gw_bonus = _pair_free_gw_column_bonus(
            sorted(source_profile.columns.values(), key=lambda c: c.qualified_name),
            sorted(tgt_profile.columns.values(), key=lambda c: c.qualified_name),
            seed=seed,
        )

    fk_by_col = source_profile.fk_by_column()
    src_fk_targets = source_profile.fk_target_columns()
    tgt_fk_targets = tgt_profile.fk_target_columns() if tgt_profile is not None else set()

    # Precompute target FK / object-property degree profile for both PK-role matching & table aggregation
    tgt_out_deg: dict[str, int] = defaultdict(int)
    tgt_in_deg: dict[str, int] = defaultdict(int)
    for pinfo in tgt_props.values():
        if pinfo["kind"] == "object":
            for d in pinfo["domains"]:
                tgt_out_deg[d] += 1
            for r in pinfo["ranges"]:
                r_loc = _local_name(r)
                if r_loc in tgt_classes or r in tgt_classes:
                    tgt_in_deg[r if r in tgt_classes else r_loc] += 1

    records: list[ExtensionalPriorRecord] = []
    # Track (prior_score, src_col, tgt_prop) per (source_table, target_class) for 1:1 table->class aggregation
    table_class_pairs: dict[tuple[str, str], list[tuple[float, str, str]]] = defaultdict(list)

    for qname in sorted(source_profile.columns):
        src_cp = source_profile.columns[qname]
        src_fk = fk_by_col.get(qname)
        src_is_fk_target = qname in src_fk_targets

        for pname in sorted(tgt_props):
            pinfo = tgt_props[pname]
            tgt_cp = tgt_col_by_prop.get(pname)
            tgt_kind = str(pinfo["kind"])
            src_is_obj = src_fk is not None
            # Keep object-property FKs aligned to object properties when target clearly distinguishes kinds
            if tgt_kind == "object" and not src_is_obj and tgt_cp is None and not pinfo["allowed_values"]:
                continue

            if pinfo["dtype_family"] is None and tgt_cp is not None:
                # Use the concrete observed target_abox datatype directly (do not let neutral 0.5
                # mask an incompatible float/boolean -> string FK pair).
                dtype_sim = _dtype_compatibility(src_cp.dtype_family, tgt_cp.dtype_family)
            else:
                dtype_sim = _dtype_compatibility(src_cp.dtype_family, pinfo["dtype_family"])
                if tgt_cp is not None:
                    dtype_sim = max(dtype_sim, _dtype_compatibility(src_cp.dtype_family, tgt_cp.dtype_family))
            if dtype_sim == 0.0 and not pinfo["allowed_values"]:
                continue

            dist_sim = dtype_sim
            val_containment = 0.0
            val_jaccard = 0.0
            struct_sim = 0.0
            relation = "="
            signals: list[str] = []

            # A. Target canonical vocabulary containment (works even without target_abox)
            allowed: set[str] = set(pinfo["allowed_values"])
            if allowed and src_cp.sample_values:
                s_low = {v.lower() for v in src_cp.sample_values}
                a_low = {v.lower() for v in allowed}
                inter = len(s_low & a_low)
                if inter > 0:
                    cont_s_in_t = inter / float(len(s_low))
                    cont_t_in_s = inter / float(len(a_low))
                    val_containment = cont_s_in_t
                    val_jaccard = inter / float(len(s_low | a_low))
                    signals.append("tbox_vocab")
                    if cont_s_in_t >= 0.80 and cont_t_in_s <= 0.55 and len(a_low) >= 2:
                        relation = "<"

            # B. Target sentinel overlap
            sentinels: set[str] = set(pinfo["sentinel_values"])
            if sentinels and src_cp.placeholders:
                if {s.lower() for s in sentinels} & {p.lower() for p in src_cp.placeholders}:
                    struct_sim = max(struct_sim, 0.70)
                    signals.append("sentinel")

            # C. Reference ABox column comparison (12-D Rust signature + values + tail regime + GW)
            if tgt_cp is not None:
                sig_sim = _signature_similarity(src_cp.signature, tgt_cp.signature)
                tail_sim = _tail_regime_compatibility(src_cp.tail_regime, tgt_cp.tail_regime)
                # Cardinality / uniqueness match (distinguishes keys vs low-card enums vs continuous amounts)
                card_sim = 1.0 - abs(src_cp.uniqueness_ratio - tgt_cp.uniqueness_ratio)
                dist_sim = 0.50 * sig_sim + 0.25 * card_sim + 0.25 * tail_sim
                signals.append("rust_sig")

                if src_cp.sample_values and tgt_cp.sample_values and src_cp.dtype_family in ("string", "integer"):
                    # Window both bottom-k SHA-256 sketches to their common hash bound so containment
                    # and Jaccard remain unbiased even when cardinality mismatches exceed _MAX_VALUE_SKETCH.
                    bounds = [b for b in (src_cp.sketch_hash_bound, tgt_cp.sketch_hash_bound) if b is not None]
                    if bounds:
                        common_bound = min(bounds)
                        eval_s = {v for v in src_cp.sample_values if _stable_sketch_hash(v) <= common_bound}
                        eval_t = {v for v in tgt_cp.sample_values if _stable_sketch_hash(v) <= common_bound}
                    else:
                        eval_s = set(src_cp.sample_values)
                        eval_t = set(tgt_cp.sample_values)
                    s_low = {v.lower() for v in eval_s}
                    t_low = {v.lower() for v in eval_t}
                    inter = len(s_low & t_low)
                    if inter > 0 and s_low and t_low:
                        c_st = inter / float(len(s_low))
                        c_ts = inter / float(len(t_low))
                        val_containment = max(val_containment, c_st)
                        val_jaccard = max(val_jaccard, inter / float(len(s_low | t_low)))
                        signals.append("val_overlap")
                        if c_st >= 0.78 and c_ts <= 0.50 and len(t_low) >= 3:
                            relation = "<"

                gw_s = gw_bonus.get((src_cp.qualified_name, tgt_cp.qualified_name), 0.0)
                if gw_s > 0.0:
                    struct_sim = max(struct_sim, gw_s)
                    signals.append("platonic_gw")

            # D. Functional / key & FK-referenced primary-key structural role matching
            tgt_is_fk_target = (tgt_cp is not None and tgt_cp.qualified_name in tgt_fk_targets) or (
                tgt_cp is None and bool(pinfo["is_functional"]) and any(tgt_in_deg[d] > 0 for d in pinfo["domains"])
            )
            is_fk_target_pk_match = src_is_fk_target and tgt_is_fk_target and tgt_kind == "datatype"
            if is_fk_target_pk_match:
                struct_sim = max(struct_sim, 0.90)
                signals.append("fk_target_pk")
            elif pinfo["is_functional"] and src_cp.is_key_candidate:
                struct_sim = max(struct_sim, 0.60)
                signals.append("functional_key")
            if src_fk is not None and tgt_kind == "object":
                struct_sim = max(struct_sim, 0.75 * src_fk.containment)
                signals.append("fk_edge")

            # Combine evidence into calibrated [0, 1] prior_score (monotonic in value overlap & dtype compatibility).
            # Unspecified target datatype (e.g. OWL object properties or untyped rdfs:Property without target_abox)
            # is neutral rather than a dtype conflict, so do not penalize exact vocab/FK evidence.
            dtype_gate = 1.0 if (pinfo["dtype_family"] is None and tgt_cp is None) else (0.20 + 0.80 * dtype_sim)
            if val_jaccard > 0.0 or val_containment > 0.0:
                if relation == "<":
                    prior_score = min(
                        1.0,
                        (0.55 * val_containment + 0.30 * dist_sim + 0.15 * max(struct_sim, dtype_sim)) * dtype_gate,
                    )
                else:
                    prior_score = min(
                        1.0,
                        (
                            0.45 * val_jaccard
                            + 0.25 * val_containment
                            + 0.20 * dist_sim
                            + 0.10 * max(struct_sim, dtype_sim)
                        )
                        * dtype_gate,
                    )
                # Ensure positive value overlap never scores below an otherwise identical zero-overlap match
                if tgt_cp is not None:
                    prior_score = max(
                        prior_score,
                        min(1.0, (0.72 * dist_sim + 0.18 * struct_sim + 0.10 * dtype_sim) * dtype_gate),
                    )
            elif tgt_cp is not None:
                base_score = min(1.0, (0.72 * dist_sim + 0.18 * struct_sim + 0.10 * dtype_sim) * dtype_gate)
                # Two string columns with zero overlapping values should not outrank exact value matches,
                # while confirmed FK-referenced primary keys keep stronger structural credit than unreferenced strings.
                if (
                    src_cp.dtype_family == "string"
                    and tgt_cp.dtype_family == "string"
                    and src_cp.sample_values
                    and tgt_cp.sample_values
                ):
                    prior_score = (0.90 if is_fk_target_pk_match else 0.72) * base_score
                else:
                    prior_score = base_score
            else:
                # TBox-only without target ABox or vocabulary overlap: weak dtype/functional hint only
                prior_score = min(0.50, (0.30 * dtype_sim + 0.20 * struct_sim) * dtype_gate)

            if prior_score >= min_prior:
                records.append(
                    ExtensionalPriorRecord(
                        source_entity=qname,
                        target_entity=pname,
                        entity_kind="property",
                        relation=relation,
                        prior_score=prior_score,
                        distributional_sim=dist_sim,
                        structural_sim=struct_sim,
                        value_containment=val_containment,
                        evidence_rows=src_cp.non_null_count,
                        signal_source="+".join(signals) if signals else "dtype",
                    )
                )
                for dom in pinfo["domains"]:
                    table_class_pairs[(src_cp.table, dom)].append((prior_score, qname, pname))

    # Aggregate 1-to-1 column-property evidence + FK topology into table -> target class priors
    tgt_props_by_class: dict[str, int] = defaultdict(int)
    for pinfo in tgt_props.values():
        for dom in pinfo["domains"]:
            tgt_props_by_class[dom] += 1

    src_out_deg: dict[str, int] = defaultdict(int)
    src_in_deg: dict[str, int] = defaultdict(int)
    for fk in source_profile.foreign_keys:
        if not fk.is_self_ref:
            src_out_deg[fk.from_table] += 1
            src_in_deg[fk.to_table] += 1

    for tname in sorted(source_profile.tables):
        t_cols = [c for c in source_profile.columns.values() if c.table == tname]
        for cname in tgt_classes:
            raw_pairs = table_class_pairs.get((tname, cname), [])
            if not raw_pairs:
                continue
            # Greedy 1-to-1 matching between distinct source columns and distinct target properties
            used_s: set[str] = set()
            used_t: set[str] = set()
            matched_scores: list[float] = []
            for sc, s_col, t_prop in sorted(raw_pairs, key=lambda x: (-x[0], x[1], x[2])):
                if s_col in used_s or t_prop in used_t:
                    continue
                used_s.add(s_col)
                used_t.add(t_prop)
                matched_scores.append(sc)
            if not matched_scores:
                continue
            col_support = sum(matched_scores) / float(len(matched_scores))
            denom = max(len(t_cols), tgt_props_by_class.get(cname, 0), 1)
            coverage = min(1.0, len(matched_scores) / float(denom))
            # Degree-profile compatibility between discovered FK graph and TBox domain/range graph
            deg_diff = abs(src_out_deg[tname] - tgt_out_deg[cname]) + abs(src_in_deg[tname] - tgt_in_deg[cname])
            topo_sim = 1.0 / (1.0 + 0.5 * float(deg_diff))
            cls_prior = min(1.0, 0.50 * col_support + 0.30 * coverage + 0.20 * topo_sim)
            if cls_prior >= min_prior:
                records.append(
                    ExtensionalPriorRecord(
                        source_entity=tname,
                        target_entity=cname,
                        entity_kind="class",
                        relation="=",
                        prior_score=cls_prior,
                        distributional_sim=col_support,
                        structural_sim=topo_sim,
                        value_containment=coverage,
                        evidence_rows=source_profile.tables[tname],
                        signal_source="column_domain_agg+fk_topology",
                    )
                )

    return pack_extensional_priors(records)


def build_extensional_priors_abox_to_abox(
    source_profile: ExtensionalProfile,
    target_profile: ExtensionalProfile,
    *,
    use_gw: bool = True,
    min_prior: float = 0.25,
    seed: int = 42,
) -> pa.Table:
    """Compute name-free Arrow extensional priors directly between two profiled ABoxes."""
    # Synthesize a lightweight TBox contract from the target ABox and reuse the unified scorer
    tgt_dict = target_profile.to_candidate_tbox_dict()

    class _DuckProp:
        def __init__(self, d: Mapping[str, Any]) -> None:
            self.domains = set(d.get("domains", ()))
            self.ranges = set(d.get("ranges", ()))
            self.is_functional = bool(d.get("is_functional", False))
            self.metadata = dict(d.get("metadata", {}))

    class _DuckOnto:
        def __init__(self, payload: Mapping[str, Any]) -> None:
            self.concepts = {str(c["curie"]): c for c in payload["concepts"]}
            self.properties = {str(p["curie"]): _DuckProp(p) for p in payload["properties"]}

    return build_extensional_priors_to_tbox(
        source_profile,
        _DuckOnto(tgt_dict),
        target_abox=target_profile,
        use_gw=use_gw,
        min_prior=min_prior,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Stage 3: Rust DecisionAudit & Governance Certification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionAuditSummary:
    """Human-readable result of pure-Rust ``DecisionAudit`` on an ontology alignment."""

    finding: str  # "preserved_on_support" | "incomplete" | "collision"
    required: int
    paired: int
    extra: int
    complete: bool
    witness: dict[str, Any] | None = None
    colliding_target: str | None = None
    colliding_targets: tuple[str, ...] = ()
    all_witnesses: tuple[dict[str, Any], ...] = ()

    @property
    def preserved(self) -> bool:
        return self.finding == "preserved_on_support"

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding": self.finding,
            "preserved": self.preserved,
            "required": self.required,
            "paired": self.paired,
            "extra": self.extra,
            "complete": self.complete,
            "colliding_target": self.colliding_target,
            "colliding_targets": list(self.colliding_targets),
            "witness": self.witness,
            "all_witnesses": list(self.all_witnesses),
        }


def audit_alignment_decisions(
    correspondences: Sequence[Mapping[str, Any]],
    *,
    origin_ids: Sequence[str],
    source_entities: Sequence[str],
    required_decisions: Sequence[str],
    support_complete: bool = True,
) -> DecisionAuditSummary:
    """Verify in pure Rust whether an alignment preserves required downstream decisions.

    Maps each source origin through the alignment ``source_entity -> target_entity``
    (ignoring ``!=`` disjointness rows and preserving unmapped source entities as distinct
    symbols) and feeds exact injectively interned UInt64 IDs to
    :func:`~event_jepa_cube.native_graph.decision_audit_native`.
    """
    if not (len(origin_ids) == len(source_entities) == len(required_decisions)):
        raise ValueError("origin_ids, source_entities, and required_decisions must have equal length")

    # Build source -> projected target mapping (preferring highest-score non-disjoint correspondence)
    proj_map: dict[str, str] = {}
    for corr in sorted(correspondences, key=lambda c: (-float(c.get("score", 0.0)), str(c.get("source_entity", "")))):
        if str(corr.get("relation", "=")) == "!=":
            continue
        s_ent = str(corr["source_entity"])
        t_ent = str(corr["target_entity"])
        if s_ent not in proj_map:
            proj_map[s_ent] = t_ent

    # Injective deterministic interning (never hash-based, matching rust/src/decision.rs)
    origin_intern: dict[str, int] = {}
    origin_rev: dict[int, str] = {}
    req_intern: dict[str, int] = {}
    req_rev: dict[int, str] = {}
    proj_intern: dict[str, int] = {}
    proj_rev: dict[int, str] = {}

    def _intern(val: str, fwd: dict[str, int], rev: dict[int, str]) -> int:
        idx = fwd.get(val)
        if idx is None:
            idx = len(fwd)
            fwd[val] = idx
            rev[idx] = val
        return idx

    o_u64: list[int] = []
    r_u64: list[int] = []
    p_u64: list[int] = []
    # Validate single-valued origin maps identically to rust/src/decision.rs
    req_by_origin: dict[int, int] = {}
    proj_by_origin: dict[int, int] = {}
    for oid, sent, rdec in zip(origin_ids, source_entities, required_decisions, strict=True):
        projected = proj_map.get(sent, f"unmapped::{sent}")
        oi = _intern(str(oid), origin_intern, origin_rev)
        ri = _intern(str(rdec), req_intern, req_rev)
        pi = _intern(projected, proj_intern, proj_rev)
        if oi in req_by_origin and req_by_origin[oi] != ri:
            raise ValueError(f"conflicting required decision for origin {oid!r}")
        if oi in proj_by_origin and proj_by_origin[oi] != pi:
            raise ValueError(f"conflicting projection for origin {oid!r}")
        req_by_origin[oi] = ri
        proj_by_origin[oi] = pi
        o_u64.append(oi)
        r_u64.append(ri)
        p_u64.append(pi)

    req_tbl = pa.table(
        {
            "origin": pa.array(o_u64, type=pa.uint64()),
            "required": pa.array(r_u64, type=pa.uint64()),
        }
    )
    obs_tbl = pa.table(
        {
            "origin": pa.array(o_u64, type=pa.uint64()),
            "projection": pa.array(p_u64, type=pa.uint64()),
        }
    )

    native = decision_audit_native(req_tbl, obs_tbl, support_complete=support_complete)
    if native is None:
        if _require_native():
            raise RuntimeError("JCUBE_REQUIRE_NATIVE=1 set, but jcube_decision_audit_ipc is unavailable")
        # Deterministic Python reference fallback if JCUBE_NO_RUST=1 (exact Rust BTreeMap parity)
        classes: dict[int, tuple[int, int]] = {}
        witness_raw: dict[str, Any] | None = None
        for oi in sorted(req_by_origin):
            ri = req_by_origin[oi]
            pi = proj_by_origin[oi]
            prev = classes.get(pi)
            if prev is None:
                classes[pi] = (oi, ri)
            elif prev[1] != ri and witness_raw is None:
                witness_raw = {"projection": pi, "origins": [prev[0], oi], "required": [prev[1], ri]}
        req_cnt = len(req_by_origin)
        complete = bool(support_complete and req_cnt > 0)
        finding = "collision" if witness_raw is not None else ("preserved_on_support" if complete else "incomplete")
        native = {
            "finding": finding,
            "required": req_cnt,
            "paired": req_cnt,
            "extra": 0,
            "complete": complete,
            "witness": witness_raw,
        }

    resolved_witness: dict[str, Any] | None = None
    colliding_target: str | None = None
    all_witnesses: list[dict[str, Any]] = []
    colliding_targets: list[str] = []

    if native["witness"] is not None:
        w = native["witness"]
        colliding_target = proj_rev[int(w["projection"])]
        resolved_witness = {
            "projection": colliding_target,
            "origins": [origin_rev[int(w["origins"][0])], origin_rev[int(w["origins"][1])]],
            "required": [req_rev[int(w["required"][0])], req_rev[int(w["required"][1])]],
        }
        # Enumerate EVERY distinct colliding projection so a 2nd/3rd colliding target
        # cannot remain falsely stamped SEALED behind the primary Rust witness.
        first_by_proj: dict[int, tuple[int, int]] = {}
        seen_bad_proj: set[int] = set()
        for oi in sorted(req_by_origin):
            ri = req_by_origin[oi]
            pi = proj_by_origin[oi]
            prev = first_by_proj.get(pi)
            if prev is None:
                first_by_proj[pi] = (oi, ri)
            elif prev[1] != ri and pi not in seen_bad_proj:
                seen_bad_proj.add(pi)
                t_name = proj_rev[pi]
                colliding_targets.append(t_name)
                all_witnesses.append(
                    {
                        "projection": t_name,
                        "origins": [origin_rev[prev[0]], origin_rev[oi]],
                        "required": [req_rev[prev[1]], req_rev[ri]],
                    }
                )

    return DecisionAuditSummary(
        finding=str(native["finding"]),
        required=int(native["required"]),
        paired=int(native["paired"]),
        extra=int(native["extra"]),
        complete=bool(native["complete"]),
        witness=resolved_witness,
        colliding_target=colliding_target,
        colliding_targets=tuple(colliding_targets),
        all_witnesses=tuple(all_witnesses),
    )


def certify_aligned_abox(
    source_abox: Any,
    target_tbox: str | Path | pa.Table | TBoxContract,
    correspondences: Sequence[Mapping[str, Any]],
    *,
    period_col: str | None = None,
    expected_periods: list[str] | None = None,
    value_col: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Project aligned source tables onto the target TBox schema and verify governance invariants."""
    tbox = target_tbox if isinstance(target_tbox, TBoxContract) else load_tbox(target_tbox)
    tables = _load_abox_tables(source_abox)
    known_tables = sorted(tables.keys(), key=len, reverse=True)

    # Map source table.col -> target TBox property local name (safe for dotted schema.table / UC names)
    col_rename: dict[str, dict[str, str]] = defaultdict(dict)
    for corr in sorted(correspondences, key=lambda c: (-float(c.get("score", 0.0)), str(c.get("source_entity", "")))):
        if str(corr.get("entity_kind", "property")) != "property" or str(corr.get("relation", "=")) == "!=":
            continue
        s_ent = str(corr["source_entity"])
        raw_t = str(corr["target_entity"])
        if raw_t in tbox.properties:
            t_ent = raw_t
        elif raw_t.replace(":", "_", 1) in tbox.properties:
            t_ent = raw_t.replace(":", "_", 1)
        else:
            t_ent = _local_name(raw_t)
        matched_tbl: str | None = None
        matched_col: str | None = None
        for kt in known_tables:
            prefix = f"{kt}."
            if s_ent.startswith(prefix):
                matched_tbl = kt
                matched_col = s_ent[len(prefix) :]
                break
        if matched_tbl is None and "." in s_ent:
            matched_tbl, matched_col = s_ent.rsplit(".", 1)
        if matched_tbl is not None and matched_col is not None and matched_col not in col_rename[matched_tbl]:
            col_rename[matched_tbl][matched_col] = t_ent

    def _claim_unique(used_names: set[str], desired: str, orig: str) -> str:
        if desired not in used_names:
            used_names.add(desired)
            return desired
        base = f"{desired}__{orig}" if orig != desired else f"{desired}__orig"
        cand = base
        suffix = 2
        while cand in used_names:
            cand = f"{base}_{suffix}"
            suffix += 1
        used_names.add(cand)
        return cand

    projected: dict[str, pa.Table] = {}
    for tname, tbl in sorted(tables.items()):
        ren = col_rename.get(tname, {})
        assigned: dict[int, str] = {}
        used: set[str] = set()

        # Pass 1: Reserve target property names for explicitly aligned columns first (in score order)
        col_index_by_name = {cname: idx for idx, cname in enumerate(tbl.column_names)}
        for cname, target_prop in ren.items():
            idx = col_index_by_name.get(cname)
            if idx is not None and idx not in assigned:
                assigned[idx] = _claim_unique(used, target_prop, cname)

        # Pass 2: Assign remaining unmapped columns without colliding with reserved aligned names
        for idx, cname in enumerate(tbl.column_names):
            if idx not in assigned:
                assigned[idx] = _claim_unique(used, cname, cname)

        new_names = [assigned[idx] for idx in range(len(tbl.column_names))]
        projected[tname] = tbl.rename_columns(new_names)

    model = OntologyModel(tbox=tbox, abox=projected)
    audits: dict[str, dict[str, Any]] = {}
    for tname in sorted(projected):
        audits[tname] = model.verify_invariants(
            tname,
            period_col=period_col,
            expected_periods=expected_periods,
            value_col=value_col,
        )
    return audits


# ---------------------------------------------------------------------------
# Unified End-to-End JCube + O-Laya Pipeline
# ---------------------------------------------------------------------------


@dataclass
class JointAlignmentReport:
    """Unified output of the JCube (extensional + Rust audit) + O-Laya (intensional + OWL 2 RL) pipeline."""

    backend: str  # "jcube+olaya" | "jcube-standalone"
    source_name: str
    target_name: str
    correspondences: list[dict[str, Any]]
    dropped_incoherent: list[dict[str, Any]]
    extensional_priors: pa.Table
    source_profile: ExtensionalProfile
    axioms_verified: bool
    decision_audit: DecisionAuditSummary | None = None
    invariant_audits: dict[str, dict[str, Any]] = field(default_factory=dict)
    olaya_result: Any | None = field(default=None, repr=False, compare=False)

    @property
    def decision_preserved(self) -> bool | None:
        return None if self.decision_audit is None else self.decision_audit.preserved

    @property
    def warrant_summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.correspondences:
            key = str(c.get("warrant", "open"))
            counts[key] = counts.get(key, 0) + 1
        return counts

    def filter(
        self,
        *,
        warrant: str | None = None,
        min_score: float | None = None,
        relation: str | None = None,
        entity_kind: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return correspondences matching all supplied filter predicates."""
        w_target = warrant.lower() if warrant is not None else None
        out: list[dict[str, Any]] = []
        for c in self.correspondences:
            if w_target is not None and str(c.get("warrant", "")).lower() != w_target:
                continue
            if min_score is not None and float(c.get("score", 0.0)) < float(min_score):
                continue
            if relation is not None and str(c.get("relation", "=")) != relation:
                continue
            if entity_kind is not None and str(c.get("entity_kind", "")) != entity_kind:
                continue
            out.append(c)
        return out

    def to_arrow(self) -> pa.Table:
        """Return correspondences as a typed Arrow table matching ``olaya-align-v1``."""
        rows = self.correspondences
        schema = pa.schema(
            [
                pa.field("source_entity", pa.string(), nullable=False),
                pa.field("target_entity", pa.string(), nullable=False),
                pa.field("entity_kind", pa.string(), nullable=False),
                pa.field("relation", pa.string(), nullable=False),
                pa.field("score", pa.float64(), nullable=False),
                pa.field("lexical_score", pa.float64(), nullable=False),
                pa.field("embedding_score", pa.float64(), nullable=False),
                pa.field("structural_score", pa.float64(), nullable=False),
                pa.field("extensional_score", pa.float64(), nullable=False),
                pa.field("runner_up_score", pa.float64(), nullable=False),
                pa.field("ln_gap", pa.float64(), nullable=False),
                pa.field("warrant", pa.string(), nullable=False),
                pa.field("provenance", pa.string(), nullable=False),
            ],
            metadata={
                b"olaya.wire_version": ALIGNMENT_WIRE_VERSION.encode("utf-8"),
                b"olaya.source_name": self.source_name.encode("utf-8"),
                b"olaya.target_name": self.target_name.encode("utf-8"),
                b"olaya.axioms_verified": b"true" if self.axioms_verified else b"false",
                b"jcube.backend": self.backend.encode("utf-8"),
                b"jcube.axioms_verified": b"true" if self.axioms_verified else b"false",
            },
        )
        return pa.table(
            {
                "source_entity": pa.array([str(r["source_entity"]) for r in rows], type=pa.string()),
                "target_entity": pa.array([str(r["target_entity"]) for r in rows], type=pa.string()),
                "entity_kind": pa.array([str(r["entity_kind"]) for r in rows], type=pa.string()),
                "relation": pa.array([str(r["relation"]) for r in rows], type=pa.string()),
                "score": pa.array([float(r["score"]) for r in rows], type=pa.float64()),
                "lexical_score": pa.array([float(r.get("lexical_score", 0.0)) for r in rows], type=pa.float64()),
                "embedding_score": pa.array([float(r.get("embedding_score", 0.0)) for r in rows], type=pa.float64()),
                "structural_score": pa.array([float(r.get("structural_score", 0.0)) for r in rows], type=pa.float64()),
                "extensional_score": pa.array(
                    [float(r.get("extensional_score", 0.0)) for r in rows], type=pa.float64()
                ),
                "runner_up_score": pa.array([float(r.get("runner_up_score", 0.0)) for r in rows], type=pa.float64()),
                "ln_gap": pa.array([float(r.get("ln_gap", 0.0)) for r in rows], type=pa.float64()),
                "warrant": pa.array([str(r.get("warrant", "open")) for r in rows], type=pa.string()),
                "provenance": pa.array([str(r.get("provenance", "jcube")) for r in rows], type=pa.string()),
            },
            schema=schema,
        )

    def to_arrow_ipc(self) -> bytes:
        tbl = self.to_arrow()
        sink = pa.BufferOutputStream()
        with pa_ipc.new_stream(sink, tbl.schema) as writer:
            writer.write_table(tbl)
        return bytes(sink.getvalue().to_pybytes())

    def to_rdf_xml(self) -> str:
        """Serialize correspondences in OAEI Alignment API 1.0 RDF/XML format.

        Delegates to O-Laya when available so source/target ontology namespaces are preserved;
        otherwise emits valid standalone RDF/XML using Python's standard library.
        """
        if self.olaya_result is not None and hasattr(self.olaya_result, "to_rdf_xml"):
            return str(self.olaya_result.to_rdf_xml())
        src_base = f"urn:jcube:{self.source_name}#"
        tgt_base = f"urn:jcube:{self.target_name}#"
        iri_prefixes = ("http://", "https://", "urn:", "file://")
        lines = [
            '<?xml version="1.0" encoding="utf-8"?>',
            '<rdf:RDF xmlns="http://knowledgeweb.semanticweb.org/heterogeneity/alignment#"',
            '         xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"',
            '         xmlns:xsd="http://www.w3.org/2001/XMLSchema#">',
            "<Alignment>",
            "  <xml>yes</xml>",
            "  <level>0</level>",
            "  <type>??</type>",
        ]
        for c in self.correspondences:
            e1 = str(c["source_entity"])
            e2 = str(c["target_entity"])
            u1 = e1 if e1.startswith(iri_prefixes) else f"{src_base}{e1}"
            u2 = e2 if e2.startswith(iri_prefixes) else f"{tgt_base}{e2}"
            rel = _xml_escape(str(c.get("relation", "=")))
            sc = float(c.get("score", 0.0))
            lines.extend(
                [
                    "  <map>",
                    "    <Cell>",
                    f"      <entity1 rdf:resource={_xml_quoteattr(u1)}/>",
                    f"      <entity2 rdf:resource={_xml_quoteattr(u2)}/>",
                    f'      <measure rdf:datatype="http://www.w3.org/2001/XMLSchema#float">{sc:.6f}</measure>',
                    f"      <relation>{rel}</relation>",
                    "    </Cell>",
                    "  </map>",
                ]
            )
        lines.append("</Alignment>")
        lines.append("</rdf:RDF>")
        return "\n".join(lines) + "\n"

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"

    def to_tsv(self) -> str:
        header = "source_entity\trelation\ttarget_entity\tentity_kind\tscore\twarrant\tprovenance"
        lines = [header]
        for c in self.correspondences:
            lines.append(
                f"{c['source_entity']}\t{c.get('relation', '=')}\t{c['target_entity']}\t"
                f"{c.get('entity_kind', 'property')}\t{float(c.get('score', 0.0)):.4f}\t"
                f"{c.get('warrant', 'open')}\t{c.get('provenance', '')}"
            )
        return "\n".join(lines) + "\n"

    def summary(self, *, max_rows: int = 25) -> str:
        """Render a concise human-readable report of alignment, coherence, and audit status."""
        ws = self.warrant_summary
        w_parts = ", ".join(f"{k}={v}" for k, v in sorted(ws.items())) or "none"
        dec_str = "not-run" if self.decision_audit is None else self.decision_audit.finding
        lines = [
            f"JCube JointAlignmentReport ({ALIGNMENT_WIRE_VERSION}): {self.source_name} -> {self.target_name}",
            (
                f"  backend={self.backend}  axioms_verified={self.axioms_verified}  "
                f"decision_audit={dec_str}  invariant_tables={len(self.invariant_audits)}"
            ),
            (
                f"  correspondences={len(self.correspondences)}  dropped_incoherent={len(self.dropped_incoherent)}  "
                f"priors={int(self.extensional_priors.num_rows)}  "
                f"discovered_fks={len(self.source_profile.foreign_keys)}  warrants=({w_parts})"
            ),
        ]
        shown = self.correspondences[: max(0, max_rows)]
        for c in shown:
            glyph = str(c.get("warrant_glyph", "○"))
            lines.append(
                f"  {glyph} {c['source_entity']} {c.get('relation', '=')} {c['target_entity']} "
                f"[{c.get('entity_kind', 'property')}, score={float(c.get('score', 0.0)):.3f}, "
                f"{c.get('warrant', 'open')}]"
            )
        if len(self.correspondences) > len(shown):
            lines.append(f"  ... (+{len(self.correspondences) - len(shown)} more correspondences)")
        return "\n".join(lines)

    def save(self, path: str | Path) -> Path:
        """Write joint alignment report to disk, dispatching format by file extension.

        Supported extensions: ``.json``, ``.tsv``, ``.rdf`` / ``.xml``, and ``.arrow`` / ``.ipc``.
        """
        out_path = Path(path)
        ext = out_path.suffix.lower()
        if ext not in {".json", ".tsv", ".rdf", ".xml", ".arrow", ".ipc"}:
            raise ValueError(
                f"Unsupported alignment output extension {ext!r}; use .json, .tsv, .rdf, .xml, .arrow, or .ipc"
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if ext == ".json":
            out_path.write_text(self.to_json(), encoding="utf-8")
        elif ext == ".tsv":
            out_path.write_text(self.to_tsv(), encoding="utf-8")
        elif ext in (".rdf", ".xml"):
            out_path.write_text(self.to_rdf_xml(), encoding="utf-8")
        else:
            out_path.write_bytes(self.to_arrow_ipc())
        return out_path

    def to_dict(self) -> dict[str, Any]:
        return {
            "wire_version": ALIGNMENT_WIRE_VERSION,
            "backend": self.backend,
            "source_name": self.source_name,
            "target_name": self.target_name,
            "axioms_verified": self.axioms_verified,
            "decision_preserved": self.decision_preserved,
            "n_correspondences": len(self.correspondences),
            "n_dropped_incoherent": len(self.dropped_incoherent),
            "n_extensional_priors": int(self.extensional_priors.num_rows),
            "discovered_foreign_keys": len(self.source_profile.foreign_keys),
            "correspondences": list(self.correspondences),
            "dropped_incoherent": list(self.dropped_incoherent),
            "decision_audit": self.decision_audit.to_dict() if self.decision_audit is not None else None,
            "invariant_audits": self.invariant_audits,
        }


def _try_import_olaya_align() -> Any | None:
    try:
        return importlib.import_module("olaya.align")
    except ImportError:
        return None


def _tbox_contract_to_olaya_dict(tbox: TBoxContract, *, name: str = "target_tbox") -> dict[str, Any]:
    """Convert a JCube ``TBoxContract`` into O-Laya's native ontology JSON format."""
    classes = sorted({_local_name(c) for c in tbox.classes})
    concepts: list[dict[str, Any]] = []
    for cname in classes:
        parents: set[str] = set()
        disjoints: set[str] = set()
        for sub_iri, sup_iris in tbox.subclass_of.items():
            if _local_name(sub_iri) == cname:
                parents.update(_local_name(s) for s in sup_iris if _local_name(s) != cname)
        for d_iri, d_others in tbox.disjoint_with.items():
            if _local_name(d_iri) == cname:
                disjoints.update(_local_name(o) for o in d_others if _local_name(o) != cname)
        concepts.append(
            {
                "curie": cname,
                "label": cname,
                "description": "",
                "parents": sorted(parents),
                "disjoint_with": sorted(disjoints),
                "synonyms": [],
                "metadata": {},
            }
        )
    class_set = set(classes)
    properties: list[dict[str, Any]] = []
    for pname, pc in sorted(tbox.properties.items()):
        doms = sorted({_local_name(d) for d in pc.domains})
        rngs = sorted({_local_name(r) for r in pc.ranges if _local_name(r) in class_set})
        is_obj = _is_tbox_object_property(pc, class_set)
        dt = None if is_obj else _range_dtype_family(pc.ranges)
        properties.append(
            {
                "curie": pname,
                "label": pname,
                "description": "",
                "parents": [],
                "domains": doms,
                "ranges": rngs,
                "inverses": [],
                "is_functional": pc.is_functional,
                "metadata": {
                    "kind": "object" if is_obj else "datatype",
                    "datatype": dt,
                    "allowed_values": list(pc.allowed_values),
                    "sentinel_values": list(pc.sentinel_values),
                    "aliases": list(pc.aliases),
                    "is_non_additive": pc.is_non_additive,
                    "is_freshness": pc.is_freshness,
                    "unit": pc.unit,
                },
            }
        )
    return {"name": name, "concepts": concepts, "properties": properties}


def _merge_tbox_into_olaya_ontology(tbox: TBoxContract, olaya_onto: Any) -> Any:
    """Enrich an O-Laya ``Ontology`` parsed from Turtle/JSON-LD/N-Quads with JCube TBox terms.

    Normalizes O-Laya's ``_rust_curie`` underscore-to-colon CURIEs (e.g. ``Sales:Order`` ->
    ``Sales_Order``) back to canonical TBox local names via IRI/snake-case matching so OWL 2 RL
    axioms (``disjointUnionOf``, property chains, inverses, transitivity, labels) stay attached
    to the exact entities targeted by JCube extensional priors, with zero duplicate stubs.
    """
    olaya_mod = importlib.import_module("olaya.ontology")
    tbox_dict = _tbox_contract_to_olaya_dict(tbox, name=getattr(olaya_onto, "name", "target_tbox"))
    tbox_concept_names = {str(c["curie"]) for c in tbox_dict["concepts"]}
    tbox_prop_names = {str(p["curie"]) for p in tbox_dict["properties"]}

    # 1. Build CURIE normalization maps from O-Laya's parsed entities to canonical TBox local names
    c_remap: dict[str, str] = {}
    for curie, c_obj in olaya_onto.concepts.items():
        iri = str((getattr(c_obj, "metadata", {}) or {}).get("iri", ""))
        iri_local = _local_name(iri) if iri else ""
        if curie in tbox_concept_names:
            c_remap[curie] = curie
        elif iri_local and iri_local in tbox_concept_names:
            c_remap[curie] = iri_local
        elif curie.replace(":", "_", 1) in tbox_concept_names:
            c_remap[curie] = curie.replace(":", "_", 1)
        else:
            c_remap[curie] = curie

    p_remap: dict[str, str] = {}
    for curie, p_obj in olaya_onto.properties.items():
        iri = str((getattr(p_obj, "metadata", {}) or {}).get("iri", ""))
        iri_local = _local_name(iri) if iri else ""
        if curie in tbox_prop_names:
            p_remap[curie] = curie
        elif iri_local and iri_local in tbox_prop_names:
            p_remap[curie] = iri_local
        elif curie.replace(":", "_", 1) in tbox_prop_names:
            p_remap[curie] = curie.replace(":", "_", 1)
        else:
            p_remap[curie] = curie

    def _mc(x: str) -> str:
        return c_remap.get(x, x)

    def _mp(x: str) -> str:
        return p_remap.get(x, x)

    # 2. Rebuild a clean Ontology with normalized CURIEs preserving ALL O-Laya OWL 2 RL axioms
    merged = olaya_mod.Ontology(name=getattr(olaya_onto, "name", "target_tbox"))
    for curie, c_obj in olaya_onto.concepts.items():
        nc = _mc(curie)
        merged.add_concept(
            olaya_mod.Concept(
                curie=nc,
                label=getattr(c_obj, "label", nc) or nc,
                description=getattr(c_obj, "description", ""),
                parents={_mc(x) for x in getattr(c_obj, "parents", ())},
                disjoint_with={_mc(x) for x in getattr(c_obj, "disjoint_with", ())},
                equivalent_to={_mc(x) for x in getattr(c_obj, "equivalent_to", ())},
                intersections=[[_mc(m) for m in ops] for ops in getattr(c_obj, "intersections", ())],
                unions=[[_mc(m) for m in ops] for ops in getattr(c_obj, "unions", ())],
                synonyms=list(getattr(c_obj, "synonyms", ())),
                metadata=dict(getattr(c_obj, "metadata", {}) or {}),
            )
        )
    for parent, partitions in getattr(olaya_onto, "disjoint_unions", {}).items():
        for members in partitions:
            merged.disjoint_unions.setdefault(_mc(parent), []).append([_mc(m) for m in members])

    for curie, p_obj in olaya_onto.properties.items():
        np_curie = _mp(curie)
        p_meta = dict(getattr(p_obj, "metadata", {}) or {})
        merged.add_property(
            olaya_mod.ObjectProperty(
                curie=np_curie,
                label=getattr(p_obj, "label", np_curie) or np_curie,
                description=getattr(p_obj, "description", ""),
                parents={_mp(x) for x in getattr(p_obj, "parents", ())},
                domains={_mc(x) for x in getattr(p_obj, "domains", ())},
                ranges={_mc(x) for x in getattr(p_obj, "ranges", ())},
                inverses={_mp(x) for x in getattr(p_obj, "inverses", ())},
                is_transitive=bool(getattr(p_obj, "is_transitive", False)),
                is_functional=bool(getattr(p_obj, "is_functional", False)),
                is_inverse_functional=bool(getattr(p_obj, "is_inverse_functional", False)),
                is_symmetric=bool(getattr(p_obj, "is_symmetric", False)),
                is_asymmetric=bool(getattr(p_obj, "is_asymmetric", False)),
                is_irreflexive=bool(getattr(p_obj, "is_irreflexive", False)),
                disjoint_with={_mp(x) for x in getattr(p_obj, "disjoint_with", ())},
                property_chains=[[_mp(step) for step in chain] for chain in getattr(p_obj, "property_chains", ())],
                metadata=p_meta,
            )
        )

    # 3. Merge JCube TBoxContract concepts, rdfs:Property terms, and governance metadata
    for c_spec in tbox_dict["concepts"]:
        curie = str(c_spec["curie"])
        if curie not in merged.concepts:
            merged.add_concept(
                olaya_mod.Concept(
                    curie=curie,
                    label=str(c_spec["label"]),
                    parents=set(c_spec["parents"]),
                    disjoint_with=set(c_spec["disjoint_with"]),
                )
            )
        else:
            existing = merged.concepts[curie]
            existing.parents.update(c_spec["parents"])
            existing.disjoint_with.update(c_spec["disjoint_with"])
            for p_curie in c_spec["parents"]:
                parent_obj = merged.concepts.get(p_curie)
                if parent_obj is not None:
                    parent_obj.children.add(curie)
            for d_curie in c_spec["disjoint_with"]:
                disj_obj = merged.concepts.get(d_curie)
                if disj_obj is not None:
                    disj_obj.disjoint_with.add(curie)

    for p_spec in tbox_dict["properties"]:
        curie = str(p_spec["curie"])
        if curie not in merged.properties:
            merged.add_property(
                olaya_mod.ObjectProperty(
                    curie=curie,
                    label=str(p_spec["label"]),
                    domains=set(p_spec["domains"]),
                    ranges=set(p_spec["ranges"]),
                    is_functional=bool(p_spec["is_functional"]),
                    metadata=dict(p_spec["metadata"]),
                )
            )
        else:
            existing_p = merged.properties[curie]
            existing_p.domains.update(p_spec["domains"])
            existing_p.ranges.update(p_spec["ranges"])
            if p_spec["is_functional"]:
                existing_p.is_functional = True
            # Never downgrade an OWL object property already parsed by O-Laya to "datatype"
            existing_is_obj = bool(
                existing_p.ranges
                or existing_p.inverses
                or existing_p.is_transitive
                or existing_p.is_symmetric
                or existing_p.is_asymmetric
                or existing_p.is_irreflexive
                or existing_p.is_inverse_functional
                or existing_p.metadata.get("kind") == "object"
            )
            for mk, mv in p_spec["metadata"].items():
                if mv is None:
                    continue
                if mk == "kind" and existing_is_obj:
                    existing_p.metadata["kind"] = "object"
                elif mk not in existing_p.metadata:
                    existing_p.metadata[mk] = mv

    if hasattr(merged, "_invalidate_caches"):
        merged._invalidate_caches()
    return merged


def _standalone_select_from_priors(
    priors_tbl: pa.Table,
    *,
    allow_many_to_one: bool,
    allow_subsumption: bool,
    threshold: float,
    subsumption_threshold: float,
) -> list[dict[str, Any]]:
    """Pure-JCube deterministic selector used only when ``olaya`` is not installed."""
    if priors_tbl.num_rows == 0:
        return []
    cols = {name: priors_tbl.column(name).to_pylist() for name in priors_tbl.column_names}
    rows: list[dict[str, Any]] = []
    for i in range(priors_tbl.num_rows):
        rel = str(cols["relation"][i])
        sc = float(cols["prior_score"][i])
        if rel == "=" and sc < threshold:
            continue
        if rel in ("<", ">") and (not allow_subsumption or sc < subsumption_threshold):
            continue
        rows.append(
            {
                "source_entity": str(cols["source_entity"][i]),
                "target_entity": str(cols["target_entity"][i]),
                "entity_kind": str(cols["entity_kind"][i]),
                "relation": rel,
                "score": round(sc, 6),
                "lexical_score": 0.0,
                "embedding_score": 0.0,
                "structural_score": round(float(cols["structural_sim"][i]), 6),
                "extensional_score": round(sc, 6),
                "runner_up_score": 0.0,
                "ln_gap": 0.0,
                "warrant": "open",
                "warrant_glyph": "○",
                "remedy": "observe",
                "provenance": f"jcube_extensional:{cols['signal_source'][i]}",
            }
        )
    rows.sort(key=lambda r: (-float(r["score"]), str(r["source_entity"]), str(r["target_entity"])))
    used_src: set[str] = set()
    used_tgt: set[str] = set()
    selected: list[dict[str, Any]] = []
    for r in rows:
        s_ent = str(r["source_entity"])
        t_ent = str(r["target_entity"])
        if s_ent in used_src:
            continue
        if (not allow_many_to_one) and str(r["relation"]) == "=" and t_ent in used_tgt:
            continue
        used_src.add(s_ent)
        if str(r["relation"]) == "=":
            used_tgt.add(t_ent)
        selected.append(r)
    return selected


def _apply_decision_audit_to_correspondences(
    correspondences: list[dict[str, Any]],
    decision_audit: DecisionAuditSummary,
) -> list[dict[str, Any]]:
    """Downgrade every correspondence implicated in a Rust ``DecisionAudit`` collision to ``conflict``."""
    if decision_audit.finding != "collision":
        return correspondences
    bad_targets = set(decision_audit.colliding_targets)
    if decision_audit.colliding_target is not None:
        bad_targets.add(decision_audit.colliding_target)
    if not bad_targets:
        return correspondences
    updated: list[dict[str, Any]] = []
    for corr in correspondences:
        item = dict(corr)
        if str(item.get("relation", "=")) != "!=" and str(item["target_entity"]) in bad_targets:
            item["warrant"] = "conflict"
            item["warrant_glyph"] = "◐"
            item["remedy"] = "reconcile"
            item["provenance"] = f"{item.get('provenance', '')}|decision_collision"
        updated.append(item)
    return updated


def _validate_decision_args(
    origins: Sequence[str] | None,
    source_entities: Sequence[str] | None,
    required: Sequence[str] | None,
) -> bool:
    provided = [origins is not None, source_entities is not None, required is not None]
    if any(provided) and not all(provided):
        raise ValueError("decision_origins, decision_source_entities, and decision_required must all be provided")
    return all(provided)


_RUST_TBOX_EXTS = frozenset({".ttl", ".turtle", ".jsonld", ".json-ld", ".nq", ".nt"})


def _is_existing_file(target: Any) -> bool:
    if isinstance(target, Path):
        return True
    if isinstance(target, str) and len(target) < 512 and "\n" not in target:
        return Path(target).is_file()
    return False


def align_abox_to_ontology(
    source_abox: Any,
    target_ontology: Any,
    *,
    source_name: str = "source_abox",
    source_ontology: Any | None = None,
    target_abox: Any | None = None,
    target_column_map: Mapping[str, str] | None = None,
    method: str = "hybrid",
    structural: str = "ppr",
    selection: str = "mutual",
    allow_many_to_one: bool = False,
    allow_subsumption: bool = True,
    prior_weight: float = 0.60,
    threshold: float = 0.45,
    subsumption_threshold: float = 0.55,
    coherence: str = "merged_owl2rl",
    use_gw: bool = True,
    decision_origins: Sequence[str] | None = None,
    decision_source_entities: Sequence[str] | None = None,
    decision_required: Sequence[str] | None = None,
    decision_support_complete: bool = True,
    verify_tbox_invariants: bool = False,
    seed: int = 42,
) -> JointAlignmentReport:
    """Run the full 3-stage JCube + O-Laya ontology alignment pipeline.

    Stage 1 (JCube Rust): profile ``source_abox`` (column signatures, placeholders, name-free
    FK edges, Taleb tail regimes, optional pair-free GW) and emit an Arrow IPC priors table.
    Stage 2 (O-Laya): fuse intensional + extensional signals over the ontology graph, infer
    ``=`` / ``<`` / ``>`` correspondences, run merged-TBox OWL 2 RL coherence repair, and
    assign Mirabilis Abbreviatio warrants.
    Stage 3 (JCube Rust): run exact finite-support ``DecisionAudit`` (when obligations are
    supplied) and optional TBox governance + ``TailFlow`` anomaly verification.
    """
    has_decision_audit = _validate_decision_args(decision_origins, decision_source_entities, decision_required)

    # Stage 1: JCube pure-Rust extensional profiling
    src_profile = extract_extensional_profile(source_abox, name=source_name, seed=seed)

    # Resolve target ontology cleanly for BOTH JCube priors and O-Laya alignment without CURIE drift:
    # - File paths (.ttl/.jsonld/.nq/.nt/.owl/.rdf/.xml): load O-Laya Ontology with curie_style="local"
    #   when available so extensional priors and O-Laya target CURIEs match 100%, and also compile a
    #   TBoxContract for Rust-supported formats.
    # - Raw RDF strings (e.g. inline Turtle): compile TBoxContract and pass the converted dict to O-Laya.
    # - TBoxContract: convert directly with subclass_of + disjoint_with preserved.
    olaya_align_mod = _try_import_olaya_align()
    tbox_contract: TBoxContract | None = None
    olaya_target: Any = target_ontology
    target_for_priors: Any = target_ontology

    if isinstance(target_ontology, TBoxContract):
        tbox_contract = target_ontology
        olaya_target = _tbox_contract_to_olaya_dict(target_ontology, name="target_tbox")
        target_for_priors = tbox_contract
    elif _is_existing_file(target_ontology):
        t_path = Path(target_ontology)
        ext = t_path.suffix.lower()
        if ext in _RUST_TBOX_EXTS:
            tbox_contract = load_tbox(t_path)
        if olaya_align_mod is not None:
            olaya_io = importlib.import_module("olaya.ontology_io")
            if ext in (".owl", ".rdf", ".xml"):
                olaya_oaei = importlib.import_module("olaya.benchmarks.oaei")
                olaya_target = olaya_oaei.OWLParser.parse(t_path)
            else:
                try:
                    olaya_target = olaya_io.load_ontology(t_path, curie_style="local")
                except (ImportError, ValueError):
                    if tbox_contract is None:
                        raise
                    olaya_target = _tbox_contract_to_olaya_dict(tbox_contract, name=t_path.stem)
                else:
                    if tbox_contract is not None:
                        olaya_target = _merge_tbox_into_olaya_ontology(tbox_contract, olaya_target)
            target_for_priors = tbox_contract if tbox_contract is not None else olaya_target
        elif tbox_contract is not None:
            target_for_priors = tbox_contract
        else:
            raise ValueError(
                f"Unsupported target ontology format {ext!r} without leio-decision (`olaya`) installed; "
                f"Rust TBox parser supports {sorted(_RUST_TBOX_EXTS)}"
            )
    elif isinstance(target_ontology, str):
        # Inline RDF text (Turtle / JSON-LD / N-Quads)
        tbox_contract = load_tbox(target_ontology)
        olaya_target = _tbox_contract_to_olaya_dict(tbox_contract, name="target_tbox")
        target_for_priors = tbox_contract

    if verify_tbox_invariants and tbox_contract is None:
        raise ValueError(
            "verify_tbox_invariants=True requires a JCube TBoxContract or .ttl/.jsonld/.nq/.nt target ontology"
        )

    priors_tbl = build_extensional_priors_to_tbox(
        src_profile,
        target_for_priors,
        target_abox=target_abox,
        target_column_map=target_column_map,
        use_gw=use_gw,
        seed=seed,
    )

    # Stage 2: O-Laya intensional + structural + merged OWL 2 RL + Abbreviatio
    olaya_res: Any | None = None
    if olaya_align_mod is not None:
        olaya_src = source_ontology if source_ontology is not None else src_profile.to_candidate_tbox_dict()
        # Cross the boundary via Arrow IPC stream bytes (canonical wire contract)
        priors_ipc_bytes = priors_to_ipc(priors_tbl)
        olaya_res = olaya_align_mod.align_ontologies(
            olaya_src,
            olaya_target,
            method=method,
            structural=structural,
            selection=selection,
            allow_many_to_one=allow_many_to_one,
            allow_subsumption=allow_subsumption,
            extensional_priors=priors_ipc_bytes,
            prior_weight=prior_weight,
            threshold=threshold,
            subsumption_threshold=subsumption_threshold,
            coherence=coherence,
        )
        corrs = [c.to_dict() for c in olaya_res.correspondences]
        dropped = [c.to_dict() for c in olaya_res.dropped_incoherent]
        axioms_verified = bool(olaya_res.axioms_verified)
        target_name = str(olaya_res.target_name)
        backend = "jcube+olaya"
    else:
        corrs = _standalone_select_from_priors(
            priors_tbl,
            allow_many_to_one=allow_many_to_one,
            allow_subsumption=allow_subsumption,
            threshold=threshold,
            subsumption_threshold=subsumption_threshold,
        )
        dropped = []
        # Fail-closed: standalone mode runs without an OWL 2 RL reasoner
        axioms_verified = False
        target_name = str(getattr(target_ontology, "name", "target_ontology"))
        backend = "jcube-standalone"

    # Stage 3a: Pure-Rust DecisionAudit certification
    dec_audit: DecisionAuditSummary | None = None
    if (
        has_decision_audit
        and decision_origins is not None
        and decision_source_entities is not None
        and decision_required is not None
    ):
        dec_audit = audit_alignment_decisions(
            corrs,
            origin_ids=decision_origins,
            source_entities=decision_source_entities,
            required_decisions=decision_required,
            support_complete=decision_support_complete,
        )
        corrs = _apply_decision_audit_to_correspondences(corrs, dec_audit)

    # Stage 3b: Optional TBox governance + TailFlow distributional check on projected ABox
    inv_audits: dict[str, dict[str, Any]] = {}
    if verify_tbox_invariants and tbox_contract is not None:
        inv_audits = certify_aligned_abox(source_abox, tbox_contract, corrs)

    return JointAlignmentReport(
        backend=backend,
        source_name=source_name,
        target_name=target_name,
        correspondences=corrs,
        dropped_incoherent=dropped,
        extensional_priors=priors_tbl,
        source_profile=src_profile,
        axioms_verified=axioms_verified,
        decision_audit=dec_audit,
        invariant_audits=inv_audits,
        olaya_result=olaya_res,
    )


def align_abox_to_abox(
    source_abox: Any,
    target_abox: Any,
    *,
    source_name: str = "source_abox",
    target_name: str = "target_abox",
    method: str = "hybrid",
    structural: str = "ppr",
    selection: str = "mutual",
    allow_many_to_one: bool = False,
    allow_subsumption: bool = True,
    prior_weight: float = 0.70,
    threshold: float = 0.45,
    subsumption_threshold: float = 0.55,
    use_gw: bool = True,
    decision_origins: Sequence[str] | None = None,
    decision_source_entities: Sequence[str] | None = None,
    decision_required: Sequence[str] | None = None,
    seed: int = 42,
) -> JointAlignmentReport:
    """Align two raw databases / Arrow ABoxes directly (synthesizing TBoxes from both)."""
    has_decision_audit = _validate_decision_args(decision_origins, decision_source_entities, decision_required)
    src_profile = extract_extensional_profile(source_abox, name=source_name, seed=seed)
    tgt_profile = extract_extensional_profile(target_abox, name=target_name, seed=seed)
    priors_tbl = build_extensional_priors_abox_to_abox(src_profile, tgt_profile, use_gw=use_gw, seed=seed)

    olaya_align_mod = _try_import_olaya_align()
    olaya_res: Any | None = None
    if olaya_align_mod is not None:
        olaya_res = olaya_align_mod.align_ontologies(
            src_profile.to_candidate_tbox_dict(),
            tgt_profile.to_candidate_tbox_dict(),
            method=method,
            structural=structural,
            selection=selection,
            allow_many_to_one=allow_many_to_one,
            allow_subsumption=allow_subsumption,
            extensional_priors=priors_to_ipc(priors_tbl),
            prior_weight=prior_weight,
            threshold=threshold,
            subsumption_threshold=subsumption_threshold,
            coherence="merged_owl2rl",
        )
        corrs = [c.to_dict() for c in olaya_res.correspondences]
        dropped = [c.to_dict() for c in olaya_res.dropped_incoherent]
        axioms_verified = bool(olaya_res.axioms_verified)
        backend = "jcube+olaya"
    else:
        corrs = _standalone_select_from_priors(
            priors_tbl,
            allow_many_to_one=allow_many_to_one,
            allow_subsumption=allow_subsumption,
            threshold=threshold,
            subsumption_threshold=subsumption_threshold,
        )
        dropped = []
        # Fail-closed: standalone mode runs without an OWL 2 RL reasoner
        axioms_verified = False
        backend = "jcube-standalone"

    dec_audit: DecisionAuditSummary | None = None
    if (
        has_decision_audit
        and decision_origins is not None
        and decision_source_entities is not None
        and decision_required is not None
    ):
        dec_audit = audit_alignment_decisions(
            corrs,
            origin_ids=decision_origins,
            source_entities=decision_source_entities,
            required_decisions=decision_required,
        )
        corrs = _apply_decision_audit_to_correspondences(corrs, dec_audit)

    return JointAlignmentReport(
        backend=backend,
        source_name=source_name,
        target_name=target_name,
        correspondences=corrs,
        dropped_incoherent=dropped,
        extensional_priors=priors_tbl,
        source_profile=src_profile,
        axioms_verified=axioms_verified,
        decision_audit=dec_audit,
        olaya_result=olaya_res,
    )


__all__ = [
    "ALIGNMENT_WIRE_VERSION",
    "ColumnProfile",
    "DecisionAuditSummary",
    "DiscoveredForeignKey",
    "ExtensionalPriorRecord",
    "ExtensionalProfile",
    "JointAlignmentReport",
    "align_abox_to_abox",
    "align_abox_to_ontology",
    "align_views_via_relation_encoder",
    "audit_alignment_decisions",
    "build_extensional_priors_abox_to_abox",
    "build_extensional_priors_to_tbox",
    "certify_aligned_abox",
    "extensional_priors_schema",
    "extract_extensional_profile",
    "pack_extensional_priors",
    "priors_to_ipc",
]
