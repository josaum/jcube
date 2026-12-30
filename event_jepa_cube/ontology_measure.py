"""Ontology graph compilation and querying over typed measures and morphisms.

Meaning, properties, types, fields, tables, relationships, and constraints are
nodes and edges. Schema blocks implement Holland-style overlapping facets;
morphisms are first-class executable nodes (von Neumann data-operator duality).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa

from .generalized_table import (
    GeneralizedSchema,
    GeneralizedTable,
    _missing_for_spec,
    compile_arrow_table,
    evaluate_foreign_keys,
)
from .measure_algebra import Measure, MeasureKind, Morphism, morphisms_to_arrow
from .measure_diagnostics import entropy_on_support, generalized_entropy_bits
from .ontology import TBoxContract, load_tbox


@dataclass(frozen=True)
class OntologyNode:
    node_id: str
    kind: str
    label: str
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OntologyEdge:
    source: str
    predicate: str
    target: str
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SchemaBlock:
    """Holland building block: overlapping ontological facets around a field."""

    block_id: str
    facets: tuple[str, ...]


@dataclass
class OntologyGraph:
    nodes: dict[str, OntologyNode] = field(default_factory=dict)
    edges: list[OntologyEdge] = field(default_factory=list)
    measures: dict[str, Measure] = field(default_factory=dict)
    morphisms: dict[str, Morphism] = field(default_factory=dict)
    tables: dict[str, GeneralizedTable] = field(default_factory=dict)

    def add_node(self, node: OntologyNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, edge: OntologyEdge) -> None:
        if edge.source not in self.nodes or edge.target not in self.nodes:
            raise KeyError(f"edge {edge.predicate} references missing node")
        self.edges.append(edge)

    def neighbors(self, node_id: str, *, predicate: str | None = None) -> tuple[OntologyNode, ...]:
        out: list[OntologyNode] = []
        for edge in self.edges:
            if edge.source == node_id and (predicate is None or edge.predicate == predicate):
                out.append(self.nodes[edge.target])
            elif edge.target == node_id and (predicate is None or edge.predicate == predicate):
                out.append(self.nodes[edge.source])
        return tuple(out)

    def query(self, *, kind: str | None = None, label: str | None = None) -> tuple[OntologyNode, ...]:
        hits = []
        for node in self.nodes.values():
            if kind is not None and node.kind != kind:
                continue
            if label is not None and node.label != label:
                continue
            hits.append(node)
        return tuple(hits)

    def schema_blocks(self) -> tuple[SchemaBlock, ...]:
        """Overlapping facets: a field plus its table, property, constraints, and space."""
        blocks: list[SchemaBlock] = []
        for node in self.nodes.values():
            if node.kind != "field":
                continue
            facets = {node.node_id}
            for neighbor in self.neighbors(node.node_id):
                # Exclude generic value_kind tags so unrelated tables do not falsely overlap.
                if neighbor.kind == "value_kind":
                    continue
                facets.add(neighbor.node_id)
            blocks.append(SchemaBlock(block_id=f"block:{node.node_id}", facets=tuple(sorted(facets))))
        return tuple(blocks)

    def _overlap_mutual_information(self, left_id: str, right_id: str) -> float:
        left_ref = _parse_field_node(left_id)
        right_ref = _parse_field_node(right_id)
        if left_ref is not None and right_ref is not None and left_ref[0] == right_ref[0]:
            table = self.tables.get(left_ref[0])
            if table is not None and left_ref[1] in table.columns and right_ref[1] in table.columns:
                left_cells = table.columns[left_ref[1]].measures
                right_cells = table.columns[right_ref[1]].measures
                if len(left_cells) != len(right_cells) or len(left_cells) < 2:
                    return 0.0
                left_space = left_cells[0].space
                right_space = right_cells[0].space
                left_rows = [tuple(float(x) for x in measure.mean_vector()) for measure in left_cells]
                right_rows = [tuple(float(x) for x in measure.mean_vector()) for measure in right_cells]
                return _row_mutual_information(left_rows, right_rows, left_space, right_space)
        # Cross-table summaries have no joint lineage, so they are not paired observations.
        return 0.0

    def _posterior_overlap_mutual_information(self, field_id: str, sibling_id: str, observed: Measure) -> float:
        left_ref = _parse_field_node(field_id)
        right_ref = _parse_field_node(sibling_id)
        if left_ref is None or right_ref is None or left_ref[0] != right_ref[0]:
            return 0.0
        table = self.tables.get(left_ref[0])
        if table is None or right_ref[1] not in table.columns:
            return 0.0
        sibling_cells = table.columns[right_ref[1]].measures
        if len(sibling_cells) < 2:
            return 0.0
        sibling_space = sibling_cells[0].space
        field_cells = table.columns[left_ref[1]].measures if left_ref[1] in table.columns else ()
        if len(field_cells) != len(sibling_cells):
            return 0.0
        if len(observed.particles) == len(sibling_cells):
            observed_rows = [tuple(float(x) for x in particle) for particle in observed.particles]
        else:
            # Field-level observations do not overwrite row cells; keep the prior coupling.
            observed_rows = [tuple(float(x) for x in measure.mean_vector()) for measure in field_cells]
        sibling_rows = [tuple(float(x) for x in measure.mean_vector()) for measure in sibling_cells]
        return _row_mutual_information(observed_rows, sibling_rows, observed.space, sibling_space)

    def parallel_information_gain(self, field_id: str, observed: Measure) -> dict[str, float]:
        """Entropy reduction on a field and overlapping schema blocks after an observation."""
        if field_id not in self.measures:
            raise KeyError(f"unknown field measure {field_id}")
        prior = self.measures[field_id]
        prior.space.require_compatible(observed.space, context="parallel_information_gain")
        low, high = _support_box_for(prior)
        if observed.kind is not MeasureKind.DIRAC:
            obs_low, obs_high = _support_box_for(observed)
            low = np.minimum(low, obs_low)
            high = np.maximum(high, obs_high)
        prior_h = entropy_on_support(prior, low, high)
        post_h = entropy_on_support(observed, low, high)
        local_gain = max(prior_h - post_h, 0.0)
        overlapping = 0.0
        overlap_gain = 0.0
        n_overlap = 0
        blocks = self.schema_blocks()
        field_blocks = [block for block in blocks if field_id in block.facets]
        own_facets = {facet for block in field_blocks for facet in block.facets}
        sibling_ids: set[str] = set()
        for block in blocks:
            if field_id in block.facets:
                continue
            if own_facets.intersection(block.facets):
                sibling_ids.update(fid for fid in block.facets if fid in self.measures and fid != field_id)
        for sibling in sibling_ids:
            n_overlap += 1
            prior_mi = self._overlap_mutual_information(field_id, sibling)
            overlapping += prior_mi
            # Equal marginal masses can still encode a different row pairing.
            if observed is not prior:
                post_mi = self._posterior_overlap_mutual_information(field_id, sibling, observed)
                overlap_gain += max(prior_mi - post_mi, 0.0)
        return {
            "local_gain_bits": float(local_gain),
            "overlap_mi_bits": float(overlapping),
            "overlap_gain_bits": float(overlap_gain),
            "n_overlapping_fields": float(n_overlap),
            "n_schema_blocks": float(len(field_blocks)),
            "parallel_gain_bits": float(local_gain + overlap_gain),
        }

    def execute(self, morphism_id: str, measure: Measure) -> tuple[Measure, dict[str, Any]]:
        """Apply a first-class morphism node and return an audit receipt."""
        if morphism_id not in self.morphisms:
            raise KeyError(f"unknown morphism {morphism_id}")
        morphism = self.morphisms[morphism_id]
        result = morphism.apply(measure)
        receipt = {
            "morphism_id": morphism_id,
            "kind": morphism.kind,
            "source_space": morphism.source.space_id,
            "target_space": morphism.target.space_id,
            "input_value_kind": measure.value_kind.value,
            "output_value_kind": result.value_kind.value,
            "output_entropy_bits": generalized_entropy_bits(result),
        }
        return result, receipt

    def to_arrow(self) -> dict[str, pa.Table]:
        node_rows = [
            {
                "node_id": node.node_id,
                "kind": node.kind,
                "label": node.label,
                "payload_json": json.dumps(dict(node.payload), sort_keys=True, default=str),
            }
            for node in self.nodes.values()
        ]
        edge_rows = [
            {
                "source": edge.source,
                "predicate": edge.predicate,
                "target": edge.target,
                "payload_json": json.dumps(dict(edge.payload), sort_keys=True, default=str),
            }
            for edge in self.edges
        ]
        nodes = (
            pa.Table.from_pylist(node_rows)
            if node_rows
            else pa.table(
                {
                    "node_id": pa.array([], type=pa.string()),
                    "kind": pa.array([], type=pa.string()),
                    "label": pa.array([], type=pa.string()),
                    "payload_json": pa.array([], type=pa.string()),
                }
            )
        )
        edges = (
            pa.Table.from_pylist(edge_rows)
            if edge_rows
            else pa.table(
                {
                    "source": pa.array([], type=pa.string()),
                    "predicate": pa.array([], type=pa.string()),
                    "target": pa.array([], type=pa.string()),
                    "payload_json": pa.array([], type=pa.string()),
                }
            )
        )
        return {
            "nodes": nodes.replace_schema_metadata(
                {b"jcube.measure": b"jcube-measure-v1", b"jcube.kind": b"ontology_nodes"}
            ),
            "edges": edges.replace_schema_metadata(
                {b"jcube.measure": b"jcube-measure-v1", b"jcube.kind": b"ontology_edges"}
            ),
            "morphisms": morphisms_to_arrow(tuple(self.morphisms.values())),
        }

    def to_jsonld(self, *, compact_output: bool = True) -> dict[str, Any]:
        """Export this ontology graph as W3C JSON-LD 1.1 using ``JCUBE_MEASURE_CONTEXT``."""
        from .jsonld import (
            JCUBE_MEASURE_CONTEXT,
            JCUBE_MEASURE_NS,
            W3C_RECOMMENDED_CONTEXT,
            compact,
        )

        expanded_nodes: list[dict[str, Any]] = []
        for node in self.nodes.values():
            iri = f"urn:jcube:ontology:{node.node_id}"
            record: dict[str, Any] = {
                "@id": iri,
                "@type": [f"{JCUBE_MEASURE_NS}OntologyNode"],
                f"{JCUBE_MEASURE_NS}kind": [{"@value": node.kind}],
                f"{JCUBE_MEASURE_NS}label": [{"@value": node.label}],
                f"{JCUBE_MEASURE_NS}payload_json": [
                    {"@value": json.dumps(dict(node.payload), sort_keys=True, default=str)}
                ],
            }
            expanded_nodes.append(record)
        for idx, edge in enumerate(self.edges):
            edge_iri = f"urn:jcube:ontology:edge:{idx}"
            expanded_nodes.append(
                {
                    "@id": edge_iri,
                    "@type": [f"{JCUBE_MEASURE_NS}OntologyEdge"],
                    f"{JCUBE_MEASURE_NS}source": [{"@id": f"urn:jcube:ontology:{edge.source}"}],
                    f"{JCUBE_MEASURE_NS}label": [{"@value": edge.predicate}],
                    f"{JCUBE_MEASURE_NS}target": [{"@id": f"urn:jcube:ontology:{edge.target}"}],
                    f"{JCUBE_MEASURE_NS}payload_json": [
                        {"@value": json.dumps(dict(edge.payload), sort_keys=True, default=str)}
                    ],
                }
            )
        if not compact_output:
            return {"@graph": expanded_nodes}
        ctx = [dict(W3C_RECOMMENDED_CONTEXT), JCUBE_MEASURE_CONTEXT]
        return compact(expanded_nodes, ctx)

    @classmethod
    def from_jsonld(cls, document: Mapping[str, Any] | str) -> OntologyGraph:
        """Reconstruct an ``OntologyGraph`` from a W3C JSON-LD 1.1 document."""
        from .jsonld import JCUBE_MEASURE_NS, expand

        prefix = "urn:jcube:ontology:"
        expanded = expand(document)
        graph = cls()
        pending_edges: list[tuple[str, str, str, dict[str, Any]]] = []

        def _first_val(item: Mapping[str, Any], key: str) -> str:
            vals = item.get(key, [])
            if isinstance(vals, list) and vals:
                first = vals[0]
                if isinstance(first, Mapping):
                    return str(first.get("@value", first.get("@id", "")))
                return str(first)
            return ""

        for entry in expanded:
            types = set(entry.get("@type", []))
            raw_id = str(entry.get("@id", ""))
            payload_str = _first_val(entry, f"{JCUBE_MEASURE_NS}payload_json")
            payload = json.loads(payload_str) if payload_str else {}
            if f"{JCUBE_MEASURE_NS}OntologyNode" in types:
                nid = raw_id[len(prefix) :] if raw_id.startswith(prefix) else raw_id
                graph.add_node(
                    OntologyNode(
                        node_id=nid,
                        kind=_first_val(entry, f"{JCUBE_MEASURE_NS}kind"),
                        label=_first_val(entry, f"{JCUBE_MEASURE_NS}label"),
                        payload=payload,
                    )
                )
            elif f"{JCUBE_MEASURE_NS}OntologyEdge" in types:
                src_iri = _first_val(entry, f"{JCUBE_MEASURE_NS}source")
                tgt_iri = _first_val(entry, f"{JCUBE_MEASURE_NS}target")
                src = src_iri[len(prefix) :] if src_iri.startswith(prefix) else src_iri
                tgt = tgt_iri[len(prefix) :] if tgt_iri.startswith(prefix) else tgt_iri
                pred = _first_val(entry, f"{JCUBE_MEASURE_NS}label")
                pending_edges.append((src, pred, tgt, payload))

        for src, pred, tgt, payload in pending_edges:
            graph.add_edge(OntologyEdge(source=src, predicate=pred, target=tgt, payload=payload))
        return graph


def _row_mutual_information(
    left_rows: list[tuple[float, ...]],
    right_rows: list[tuple[float, ...]],
    left_space: Any,
    right_space: Any,
) -> float:
    if len(left_rows) != len(right_rows) or len(left_rows) < 2:
        return 0.0
    bins = 12

    def _keys(rows: list[tuple[float, ...]], geometry: str) -> list[tuple[int, ...]]:
        matrix = np.asarray(rows, dtype=np.float64)
        if geometry == "discrete":
            return [tuple(int(round(v)) for v in row) for row in matrix]
        lo = matrix.min(axis=0)
        hi = matrix.max(axis=0)
        clipped_high = np.where(hi > lo, hi, lo + 1.0)
        scaled = np.clip((matrix - lo) / (clipped_high - lo), 0.0, 0.999999)
        codes = np.floor(scaled * bins).astype(np.int64)
        return [tuple(int(v) for v in row) for row in codes]

    keys_a = _keys(left_rows, left_space.geometry)
    keys_b = _keys(right_rows, right_space.geometry)
    joint: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    px: dict[tuple[int, ...], float] = {}
    py: dict[tuple[int, ...], float] = {}
    mass = 1.0 / float(len(left_rows))
    for key_a, key_b in zip(keys_a, keys_b, strict=True):
        joint[(key_a, key_b)] = joint.get((key_a, key_b), 0.0) + mass
        px[key_a] = px.get(key_a, 0.0) + mass
        py[key_b] = py.get(key_b, 0.0) + mass
    mi = 0.0
    for (key_a, key_b), pxy in joint.items():
        if pxy > 0.0 and px[key_a] > 0.0 and py[key_b] > 0.0:
            mi += pxy * math.log2(pxy / (px[key_a] * py[key_b]))
    return float(max(mi, 0.0))


def _parse_field_node(field_id: str) -> tuple[str, str] | None:
    if not field_id.startswith("field:") or "::" not in field_id:
        return None
    table_name, field_name = field_id[len("field:") :].split("::", 1)
    if not table_name or not field_name:
        return None
    return table_name, field_name


def _support_box_for(measure: Measure) -> tuple[Any, Any]:
    if measure.low is not None and measure.high is not None:
        return np.asarray(measure.low, dtype=np.float64), np.asarray(measure.high, dtype=np.float64)
    samples = measure.as_matrix()
    lo = samples.min(axis=0)
    hi = samples.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    return lo - 0.05 * span, hi + 0.05 * span


def field_node_id(table_name: str, field_name: str) -> str:
    return f"field:{table_name}::{field_name}"


def _node(graph: OntologyGraph, node_id: str, kind: str, label: str, **payload: Any) -> None:
    graph.add_node(OntologyNode(node_id=node_id, kind=kind, label=label, payload=payload))


def compile_ontology_graph(
    tables: Mapping[str, pa.Table],
    *,
    schema: GeneralizedSchema | None = None,
    tbox: str | TBoxContract | None = None,
    morphisms: Sequence[Morphism] = (),
) -> OntologyGraph:
    """Compile TBox meaning, relational tables, constraints, and morphisms into one graph."""
    compiled_tbox = tbox if isinstance(tbox, TBoxContract) or tbox is None else load_tbox(tbox)
    graph = OntologyGraph()
    relations = schema.relations if schema is not None else ()
    constraints = schema.constraints if schema is not None else ()

    if compiled_tbox is not None:
        for cls in sorted(compiled_tbox.classes):
            _node(graph, f"class:{cls}", "class", cls)
        for prop in compiled_tbox.properties.values():
            pid = f"property:{prop.local_name}"
            _node(
                graph,
                pid,
                "property",
                prop.local_name,
                iri=prop.iri,
                unit=prop.unit,
                functional=prop.is_functional,
            )
            for domain in prop.domains:
                cid = f"class:{domain}"
                if cid not in graph.nodes:
                    _node(graph, cid, "class", domain)
                graph.add_edge(OntologyEdge(pid, "domain", cid))
            for rng in prop.ranges:
                rid = f"type:{rng}"
                if rid not in graph.nodes:
                    _node(graph, rid, "type", rng)
                graph.add_edge(OntologyEdge(pid, "range", rid))

    compiled_tables: dict[str, GeneralizedTable] = {}
    for table_name, arrow_table in tables.items():
        specs = schema.tables.get(table_name) if schema is not None else None
        table_constraints = tuple(c for c in constraints if c.params.get("table") in (None, "", table_name))
        generalized = compile_arrow_table(
            arrow_table,
            table_name=table_name,
            specs=specs,
            constraints=table_constraints,
            tbox=compiled_tbox,
        )
        compiled_tables[table_name] = generalized
        graph.tables[table_name] = generalized
        tid = f"table:{table_name}"
        _node(graph, tid, "table", table_name, n_rows=generalized.n_rows)
        for field_name, column in generalized.columns.items():
            fid = field_node_id(table_name, field_name)
            _node(
                graph,
                fid,
                "field",
                field_name,
                value_kind=column.spec.value_kind.value,
                space_id=column.spec.space.space_id,
            )
            graph.add_edge(OntologyEdge(tid, "has_field", fid))
            sid = f"space:{column.spec.space.space_id}@{column.spec.space.version}"
            if sid not in graph.nodes:
                _node(
                    graph,
                    sid,
                    "space",
                    column.spec.space.space_id,
                    dimension=column.spec.space.dimension,
                    geometry=column.spec.space.geometry,
                )
            graph.add_edge(OntologyEdge(fid, "in_space", sid))
            vk = f"value_kind:{column.spec.value_kind.value}"
            if vk not in graph.nodes:
                _node(graph, vk, "value_kind", column.spec.value_kind.value)
            graph.add_edge(OntologyEdge(fid, "has_value_kind", vk))
            if compiled_tbox is not None and field_name in compiled_tbox.properties:
                graph.add_edge(OntologyEdge(fid, "means", f"property:{field_name}"))
            # Representative field measure: pool cell samples so missing/distributional uncertainty survives.
            if column.spec.space.geometry == "discrete":
                pooled_particles: list[tuple[float, ...]] = []
                pooled_weights: list[float] = []
                row_mass = 1.0 / float(max(len(column.measures), 1))
                for measure in column.measures:
                    for particle, weight in zip(measure.particles, measure.weights, strict=True):
                        pooled_particles.append(tuple(float(x) for x in particle))
                        pooled_weights.append(row_mass * float(weight))
                if pooled_particles:
                    graph.measures[fid] = Measure.empirical(
                        column.spec.space,
                        pooled_particles,
                        weights=pooled_weights,
                        provenance=fid,
                    )
                else:
                    graph.measures[fid] = _missing_for_spec(column.spec, provenance=fid)
            else:
                pooled: list[tuple[float, ...]] = []
                field_salt = int.from_bytes(hashlib.sha256(fid.encode("utf-8")).digest()[:4], "little")
                for row_index, measure in enumerate(column.measures):
                    draws = measure.sample(4, seed=(42 + row_index + field_salt) % (2**32))
                    pooled.extend(tuple(float(x) for x in row) for row in draws)
                if pooled:
                    summary = Measure.empirical(column.spec.space, pooled, provenance=fid)
                    graph.measures[fid] = summary
                else:
                    graph.measures[fid] = _missing_for_spec(column.spec, provenance=fid)

    for constraint in constraints:
        cid = f"constraint:{constraint.constraint_id}"
        _node(graph, cid, "constraint", constraint.constraint_id, constraint_kind=constraint.kind)
        table_name = str(constraint.params.get("table", ""))
        for field_name in constraint.fields:
            if table_name:
                targets = [field_node_id(table_name, field_name)]
            else:
                targets = [n.node_id for n in graph.query(kind="field", label=field_name)]
            for constrained_id in targets:
                if constrained_id in graph.nodes:
                    graph.add_edge(OntologyEdge(cid, "constrains", constrained_id))

    for rel in relations:
        rid = f"relation:{rel.relation_id}"
        _node(graph, rid, "relation", rel.relation_id)
        src = f"table:{rel.from_table}"
        dst = f"table:{rel.to_table}"
        if src in graph.nodes and dst in graph.nodes:
            graph.add_edge(OntologyEdge(src, "related_to", dst, payload={"relation_id": rel.relation_id}))
            graph.add_edge(OntologyEdge(rid, "from_table", src))
            graph.add_edge(OntologyEdge(rid, "to_table", dst))

    fk_findings = evaluate_foreign_keys(tables, relations) if relations else []
    graph.nodes["audit:foreign_keys"] = OntologyNode(
        node_id="audit:foreign_keys",
        kind="audit",
        label="foreign_keys",
        payload={"findings": fk_findings},
    )

    for morphism in morphisms:
        mid = f"morphism:{morphism.morphism_id}"
        graph.morphisms[morphism.morphism_id] = morphism
        _node(graph, mid, "morphism", morphism.morphism_id, morphism_kind=morphism.kind)
        src = f"space:{morphism.source.space_id}@{morphism.source.version}"
        dst = f"space:{morphism.target.space_id}@{morphism.target.version}"
        if src not in graph.nodes:
            _node(graph, src, "space", morphism.source.space_id, dimension=morphism.source.dimension)
        if dst not in graph.nodes:
            _node(graph, dst, "space", morphism.target.space_id, dimension=morphism.target.dimension)
        graph.add_edge(OntologyEdge(mid, "maps_from", src))
        graph.add_edge(OntologyEdge(mid, "maps_to", dst))

    return graph


def overlapping_facets(graph: OntologyGraph, field_id: str) -> tuple[str, ...]:
    blocks = graph.schema_blocks()
    own = {facet for block in blocks if field_id in block.facets for facet in block.facets}
    facets = set(own)
    for block in blocks:
        if own.intersection(block.facets):
            facets.update(block.facets)
    return tuple(sorted(facets))
