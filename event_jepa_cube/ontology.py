"""Ontology-native TBox + ABox interface for Event-JEPA-Cube (pure Rust, zero torch).

Accepts:
- **TBox** (schema & governance invariants): Turtle (``.ttl``), JSON-LD (``.jsonld``),
  N-Quads / N-Triples (``.nq`` / ``.nt``), raw RDF text, or an Arrow quad table
  ``(subject, predicate, object, graph)`` — parsed directly in pure Rust via
  ``native_graph.parse_tbox_native``.
- **ABox** (facts / instances): any standard ``jcube`` database connection
  (``jc.connect(...)``, ``jc.connect_databricks(...)``, ``duckdb.DuckDBPyConnection``,
  ``.duckdb`` file path, or ``dict[str, pa.Table]``).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa

from .jsonld import rdf_literal_lexical
from .native_graph import (
    column_signature,
    parse_tbox_native,
    table_column_signatures,
    tailflow_score_table,
)

_RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
_RDFS_SUBCLASS = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
_RDFS_DOMAIN = "http://www.w3.org/2000/01/rdf-schema#domain"
_RDFS_RANGE = "http://www.w3.org/2000/01/rdf-schema#range"
_SKOS_RELATED = "http://www.w3.org/2004/02/skos/core#related"
_OWL_SAME_AS = "http://www.w3.org/2002/07/owl#sameAs"
_OWL_DISJOINT_WITH = "http://www.w3.org/2002/07/owl#disjointWith"
_OWL_FUNCTIONAL = "http://www.w3.org/2002/07/owl#FunctionalProperty"


def _local_name(iri: str) -> str:
    if "#" in iri:
        return iri.rsplit("#", 1)[1]
    if "/" in iri:
        return iri.rsplit("/", 1)[1]
    if ":" in iri:
        return iri.rsplit(":", 1)[1]
    return iri


@dataclass(frozen=True)
class PropertyContract:
    iri: str
    local_name: str
    domains: tuple[str, ...] = ()
    ranges: tuple[str, ...] = ()
    types: tuple[str, ...] = ()
    allowed_values: tuple[str, ...] = ()
    sentinel_values: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    unit: str | None = None
    is_functional: bool = False
    is_non_additive: bool = False
    is_freshness: bool = False


@dataclass
class TBoxContract:
    """Compiled TBox ontology contract extracted from Arrow quads."""

    quads: pa.Table
    classes: set[str] = field(default_factory=set)
    subclass_of: dict[str, set[str]] = field(default_factory=dict)
    disjoint_with: dict[str, set[str]] = field(default_factory=dict)
    properties: dict[str, PropertyContract] = field(default_factory=dict)
    non_additive_dimensions: set[str] = field(default_factory=set)
    freshness_columns: set[str] = field(default_factory=set)
    canonical_vocabularies: dict[str, set[str]] = field(default_factory=dict)
    sentinel_values: dict[str, set[str]] = field(default_factory=dict)
    key_aliases: dict[str, set[str]] = field(default_factory=dict)

    @property
    def n_quads(self) -> int:
        return int(self.quads.num_rows)


def _detect_format(source: str | Path, fmt: str | None) -> str:
    if fmt is not None:
        return fmt.lower().lstrip(".")
    if isinstance(source, Path):
        return source.suffix.lower().lstrip(".") or "ttl"
    s = source.strip()
    if s.startswith("{") or s.startswith("["):
        return "jsonld"
    if "@prefix" in s or "PREFIX " in s or ";" in s:
        return "ttl"
    return "nq"


def load_tbox(source: str | Path | pa.Table, *, fmt: str | None = None) -> TBoxContract:
    """Load and compile a TBox ontology from TTL, JSON-LD, N-Quads, N-Triples, or Arrow quads."""
    if isinstance(source, pa.Table):
        quads = source
    else:
        is_file_path = isinstance(source, Path) or (
            isinstance(source, str) and len(source) < 512 and "\n" not in source and Path(source).is_file()
        )
        if is_file_path:
            path = Path(source)
            resolved_fmt = _detect_format(path, fmt)
            text = path.read_text(encoding="utf-8")
        else:
            text = str(source)
            resolved_fmt = _detect_format(text, fmt)
        parsed = parse_tbox_native(text, fmt=resolved_fmt)
        if parsed is None:
            raise RuntimeError("Native Rust jcube_parse_tbox kernel unavailable")
        quads = parsed

    subjects = quads.column("subject").to_pylist()
    predicates = quads.column("predicate").to_pylist()
    objects = quads.column("object").to_pylist()

    types_by_s: dict[str, set[str]] = defaultdict(set)
    domains_by_s: dict[str, set[str]] = defaultdict(set)
    ranges_by_s: dict[str, set[str]] = defaultdict(set)
    allowed_by_s: dict[str, set[str]] = defaultdict(set)
    sentinels_by_s: dict[str, set[str]] = defaultdict(set)
    aliases_by_s: dict[str, set[str]] = defaultdict(set)
    units_by_s: dict[str, str] = {}
    subclass_of: dict[str, set[str]] = defaultdict(set)
    disjoint_with: dict[str, set[str]] = defaultdict(set)
    classes: set[str] = set()
    prop_iris: set[str] = set()

    for s, p, o in zip(subjects, predicates, objects, strict=True):
        pl = _local_name(p).lower()
        if p == _RDF_TYPE:
            types_by_s[s].add(o)
            ol = _local_name(o).lower()
            if "class" in ol:
                classes.add(s)
            if "property" in ol or "dimension" in ol or "vocabulary" in ol or "freshness" in ol or "metric" in ol:
                prop_iris.add(s)
        elif p == _RDFS_SUBCLASS:
            classes.add(s)
            classes.add(o)
            subclass_of[s].add(o)
        elif p == _OWL_DISJOINT_WITH or pl == "disjointwith":
            classes.add(s)
            classes.add(o)
            disjoint_with[s].add(o)
            disjoint_with[o].add(s)
        elif p == _RDFS_DOMAIN:
            prop_iris.add(s)
            domains_by_s[s].add(o)
        elif p == _RDFS_RANGE:
            prop_iris.add(s)
            ranges_by_s[s].add(o)
        elif p in (_SKOS_RELATED, _OWL_SAME_AS) or pl in {"alias", "related", "sameas"}:
            prop_iris.add(s)
            aliases_by_s[s].add(o)
            aliases_by_s[s].add(_local_name(o))
        elif pl in {"allowedvalue", "canonicalvalue", "oneof", "member"}:
            prop_iris.add(s)
            allowed_by_s[s].add(rdf_literal_lexical(str(o)))
        elif pl in {"sentinelvalue", "unmatchedsentinel", "placeholder"}:
            prop_iris.add(s)
            sentinels_by_s[s].add(rdf_literal_lexical(str(o)))
        elif pl in {"unit", "hasunit", "currency"}:
            prop_iris.add(s)
            units_by_s[s] = rdf_literal_lexical(str(o))
        elif pl in {"nonadditive", "isnonadditive"} and rdf_literal_lexical(str(o)).lower() in {"true", "1"}:
            prop_iris.add(s)
            types_by_s[s].add("NonAdditiveDimension")
        elif pl in {"freshnesscolumn", "isfreshness"} and rdf_literal_lexical(str(o)).lower() in {"true", "1"}:
            prop_iris.add(s)
            types_by_s[s].add("FreshnessProperty")

    properties: dict[str, PropertyContract] = {}
    non_additive: set[str] = set()
    freshness: set[str] = set()
    vocabs: dict[str, set[str]] = {}
    sentinels: dict[str, set[str]] = {}
    key_aliases: dict[str, set[str]] = {}

    for iri in sorted(prop_iris):
        lname = _local_name(iri)
        tset = types_by_s.get(iri, set())
        tlow = {_local_name(t).lower() for t in tset}
        is_func = _OWL_FUNCTIONAL in tset or "functionalproperty" in tlow
        is_non_add = any("nonadditive" in t for t in tlow)
        is_fresh = any("freshness" in t for t in tlow)

        pc = PropertyContract(
            iri=iri,
            local_name=lname,
            domains=tuple(sorted(domains_by_s.get(iri, ()))),
            ranges=tuple(sorted(ranges_by_s.get(iri, ()))),
            types=tuple(sorted(tset)),
            allowed_values=tuple(sorted(allowed_by_s.get(iri, ()))),
            sentinel_values=tuple(sorted(sentinels_by_s.get(iri, ()))),
            aliases=tuple(sorted(aliases_by_s.get(iri, ()))),
            unit=units_by_s.get(iri),
            is_functional=is_func,
            is_non_additive=is_non_add,
            is_freshness=is_fresh,
        )
        properties[lname] = pc
        if is_non_add:
            non_additive.add(lname)
        if is_fresh:
            freshness.add(lname)
        if pc.allowed_values:
            vocabs[lname] = set(pc.allowed_values)
        if pc.sentinel_values:
            sentinels[lname] = set(pc.sentinel_values)
        if pc.aliases:
            key_aliases[lname] = set(pc.aliases)

    return TBoxContract(
        quads=quads,
        classes=classes,
        subclass_of=dict(subclass_of),
        disjoint_with=dict(disjoint_with),
        properties=properties,
        non_additive_dimensions=non_additive,
        freshness_columns=freshness,
        canonical_vocabularies=vocabs,
        sentinel_values=sentinels,
        key_aliases=key_aliases,
    )


class OntologyModel:
    """Unified TBox (TTL/JSON-LD/N-Quads) + ABox (standard DB connection / Arrow) engine."""

    def __init__(self, tbox: str | Path | pa.Table | TBoxContract, abox: Any) -> None:
        self.tbox: TBoxContract = tbox if isinstance(tbox, TBoxContract) else load_tbox(tbox)
        self.abox = abox
        self._owned_conn: Any = None
        if isinstance(abox, (str, Path)):
            import duckdb

            self._owned_conn = duckdb.connect(str(abox), read_only=True)
            self.abox = self._owned_conn

    def close(self) -> None:
        if self._owned_conn is not None:
            self._owned_conn.close()
            self._owned_conn = None

    def read_table(self, table_name: str, *, limit: int | None = None) -> pa.Table:
        """Read an ABox relation into a zero-copy Arrow table from any supported connection."""
        if isinstance(self.abox, dict):
            tbl = self.abox[table_name]
            return tbl.slice(0, limit) if limit is not None else tbl
        if isinstance(self.abox, pa.Table):
            return self.abox.slice(0, limit) if limit is not None else self.abox
        # jcube DatabaseConnector / DatabricksConnector
        if hasattr(self.abox, "table") and callable(self.abox.table):
            ref = self.abox.table(table_name)
            if limit is not None and hasattr(ref, "limit"):
                ref = ref.limit(limit)
            if hasattr(ref, "to_arrow"):
                return ref.to_arrow()
        # DuckDB connection
        if hasattr(self.abox, "sql"):
            lim_sql = f" LIMIT {int(limit)}" if limit is not None else ""
            return self.abox.sql(f'SELECT * FROM "{table_name}"{lim_sql}').to_arrow_table()
        raise TypeError(f"Unsupported ABox connection type: {type(self.abox).__name__}")

    def profile_table(self, table_name: str, *, seed: int = 42) -> dict[str, list[float]]:
        """Compute pure-Rust 12-feature signatures for all columns in parallel (Rayon)."""
        tbl = self.read_table(table_name)
        sigs = table_column_signatures(tbl, seed=seed)
        if sigs is None:
            raise RuntimeError("Native Rust table_column_signatures kernel unavailable")
        return sigs

    def bind_columns(self, table_name: str, *, seed: int = 42) -> dict[str, dict[str, Any]]:
        """Bind ABox columns to TBox properties using Rust column signatures + TBox constraints."""
        tbl = self.read_table(table_name)
        sigs = table_column_signatures(tbl, seed=seed) or {
            c: column_signature(tbl.column(c), seed=seed) or [0.0] * 12 for c in tbl.column_names
        }
        bindings: dict[str, dict[str, Any]] = {}
        for col in tbl.column_names:
            sig = sigs[col]
            col_low = col.lower()
            best_prop: PropertyContract | None = None
            best_score = -1.0
            for prop in self.tbox.properties.values():
                score = 0.0
                if prop.local_name.lower() == col_low:
                    score += 1.0
                elif col_low in {a.lower() for a in prop.aliases}:
                    score += 0.8
                # Type-range alignment against Rust signature numeric flag (sig[2])
                range_str = " ".join(prop.ranges).lower()
                is_num = sig[2] == 1.0
                if is_num and any(k in range_str for k in ("decimal", "double", "float", "integer", "int", "long")):
                    score += 0.25
                elif (not is_num) and any(k in range_str for k in ("string", "date", "time")):
                    score += 0.25
                # Vocabulary overlap check
                if prop.allowed_values and not is_num:
                    vals = {str(v) for v in tbl.column(col).to_pylist() if v is not None}
                    if vals and vals <= set(prop.allowed_values):
                        score += 0.5
                if score > best_score and score > 0.0:
                    best_score = score
                    best_prop = prop
            bindings[col] = {
                "property_iri": best_prop.iri if best_prop else None,
                "property": best_prop.local_name if best_prop else None,
                "confidence": round(min(best_score, 1.0), 4) if best_prop else 0.0,
                "non_additive": best_prop.is_non_additive if best_prop else False,
                "freshness": best_prop.is_freshness if best_prop else False,
                "signature": sig,
            }
        return bindings

    def verify_invariants(
        self,
        table_name: str,
        *,
        period_col: str | None = None,
        expected_periods: list[str] | None = None,
        value_col: str | None = None,
    ) -> dict[str, Any]:
        """Deterministically verify TBox governance invariants against an ABox table."""
        tbl = self.read_table(table_name)
        cols = set(tbl.column_names)
        findings: dict[str, Any] = {
            "table": table_name,
            "n_rows": int(tbl.num_rows),
            "non_additive_guards": [],
            "freshness_skews": [],
            "vocabulary_violations": [],
            "missing_periods": [],
            "sentinel_buckets": [],
            "top_anomaly_rows": [],
        }

        # 1. Non-additive basis dimensions (e.g., 1P vs 3P)
        for dim in sorted(self.tbox.non_additive_dimensions):
            if dim in cols:
                distinct = sorted({str(v) for v in tbl.column(dim).to_pylist() if v is not None})
                if len(distinct) > 1:
                    findings["non_additive_guards"].append(
                        {"column": dim, "distinct_bases": distinct, "action": "refuse_cross_basis_sum"}
                    )

        # 2. Freshness skew across periods/partitions (e.g., observed_through Dec 5 vs Dec 3)
        for fcol in sorted(self.tbox.freshness_columns):
            if fcol in cols and period_col and period_col in cols:
                by_period: dict[str, set[str]] = defaultdict(set)
                for per, obs in zip(
                    tbl.column(period_col).to_pylist(),
                    tbl.column(fcol).to_pylist(),
                    strict=True,
                ):
                    if per is not None and obs is not None:
                        by_period[str(per)].add(str(obs))
                for per, dates in sorted(by_period.items()):
                    if len(dates) > 1:
                        findings["freshness_skews"].append(
                            {
                                "period": per,
                                "freshness_column": fcol,
                                "observed_dates": sorted(dates),
                                "action": "block_like_for_like_comparison",
                            }
                        )

        # 3. Canonical vocabulary checks (e.g., account in {"Amazon Vendor", "Amazon Seller"})
        for vcol, allowed in sorted(self.tbox.canonical_vocabularies.items()):
            if vcol in cols:
                observed = {str(v) for v in tbl.column(vcol).to_pylist() if v is not None}
                unexpected = sorted(observed - allowed)
                if unexpected:
                    findings["vocabulary_violations"].append(
                        {"column": vcol, "unexpected": unexpected, "canonical": sorted(allowed)}
                    )

        # 4. Empty != zero expected period coverage
        if period_col and expected_periods:
            observed_periods = (
                {str(v) for v in tbl.column(period_col).to_pylist() if v is not None} if period_col in cols else set()
            )
            for ep in expected_periods:
                if ep not in observed_periods:
                    findings["missing_periods"].append({"period": ep, "status": "UNOBSERVED", "is_zero": False})

        # 5. Sentinel/unmatched bucket conservation (e.g., product_sk = -1)
        for scol, svals in sorted(self.tbox.sentinel_values.items()):
            if scol in cols:
                raw_keys = tbl.column(scol).to_pylist()
                raw_vals = tbl.column(value_col).to_pylist() if value_col and value_col in cols else None
                matched_rows = 0
                unmatched_rows = 0
                matched_sum = 0.0
                unmatched_sum = 0.0
                for idx, k in enumerate(raw_keys):
                    is_sent = k is None or str(k) in svals
                    v = float(raw_vals[idx]) if raw_vals is not None and raw_vals[idx] is not None else 0.0
                    if is_sent:
                        unmatched_rows += 1
                        unmatched_sum += v
                    else:
                        matched_rows += 1
                        matched_sum += v
                if unmatched_rows > 0:
                    findings["sentinel_buckets"].append(
                        {
                            "column": scol,
                            "sentinels": sorted(svals),
                            "matched_rows": matched_rows,
                            "unmatched_rows": unmatched_rows,
                            "matched_value": round(matched_sum, 2),
                            "unmatched_value": round(unmatched_sum, 2),
                            "total_value": round(matched_sum + unmatched_sum, 2),
                        }
                    )

        # 6. Zero-shot pure-Rust correlated Student-t anomaly scoring over numeric columns
        num_cols = [
            c
            for c in tbl.column_names
            if pa.types.is_integer(tbl.schema.field(c).type)
            or pa.types.is_floating(tbl.schema.field(c).type)
            or pa.types.is_decimal(tbl.schema.field(c).type)
        ]
        if num_cols and tbl.num_rows >= 4:
            casted = pa.table(
                [tbl.column(c).cast(pa.float64()) for c in num_cols],
                names=num_cols,
            )
            scores_arr = tailflow_score_table(casted)
            if scores_arr is not None:
                scores = [float(x) for x in scores_arr.to_pylist()]
                findings["top_anomaly_rows"] = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:5]

        return findings


def bind_ontology(tbox: str | Path | pa.Table | TBoxContract, abox: Any) -> OntologyModel:
    """Create an ``OntologyModel`` binding a TBox graph to an ABox DB connection or Arrow tables."""
    return OntologyModel(tbox=tbox, abox=abox)
