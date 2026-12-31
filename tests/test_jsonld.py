"""Tests for W3C JSON-LD 1.1 API, Recommended Context, Rust/Python parity & OntologyGraph roundtrip."""

from __future__ import annotations

import json
import sys
from typing import Any

import pyarrow as pa
import pytest

import event_jepa_cube as jc
from event_jepa_cube.generalized_table import FieldSpec, GeneralizedSchema, scalar_space
from event_jepa_cube.jsonld import (
    JCUBE_MEASURE_CONTEXT,
    JCUBE_MEASURE_CONTEXT_URL,
    RDF_NIL,
    RDF_REST,
    RDF_TYPE,
    W3C_RECOMMENDED_CONTEXT,
    W3C_RECOMMENDED_CONTEXT_URLS,
    ActiveContext,
    JsonLdError,
    compact,
    compact_iri,
    expand,
    expand_iri,
    flatten,
    from_rdf,
    process_context,
    recommended_context,
    to_rdf,
)
from event_jepa_cube.ontology_measure import OntologyGraph, compile_ontology_graph


def test_w3c_recommended_context_prefixes_and_offline_resolution() -> None:
    rc = recommended_context()
    for pref in ("rdf", "rdfs", "owl", "xsd", "skos", "schema", "dcterms", "foaf", "prov", "sh", "sosa", "ssn"):
        assert pref in rc
        assert rc[pref].startswith(("http://", "https://"))
    assert len(W3C_RECOMMENDED_CONTEXT) >= 35

    ctx = process_context(ActiveContext(), W3C_RECOMMENDED_CONTEXT_URLS[0])
    assert expand_iri(ctx, "foaf:Person", vocab=True) == "http://xmlns.com/foaf/0.1/Person"
    assert expand_iri(ctx, "rdfs:subClassOf", vocab=True) == "http://www.w3.org/2000/01/rdf-schema#subClassOf"
    assert compact_iri(ctx, "http://www.w3.org/ns/prov#Entity", vocab=True) == "prov:Entity"

    with pytest.raises(JsonLdError, match="loading remote context failed"):
        process_context(ActiveContext(), "https://unknown.example.invalid/ctx.jsonld")


def test_protected_term_redefinition_and_nullification_fail_closed() -> None:
    base = process_context(ActiveContext(), {"@protected": True, "ex": "https://example.org/a#"})
    # Identical redefinition succeeds and remains protected.
    same = process_context(base, {"ex": "https://example.org/a#"})
    assert same.terms["ex"].protected is True
    # Conflicting redefinition fails closed.
    with pytest.raises(JsonLdError, match="protected term redefinition"):
        process_context(same, {"ex": "https://example.org/b#"})
    # Context nullification fails closed when protected terms exist.
    with pytest.raises(JsonLdError, match="invalid context nullification"):
        process_context(same, None)
    # Explicit override_protected succeeds.
    overridden = process_context(same, {"ex": "https://example.org/b#"}, override_protected=True)
    assert overridden.terms["ex"].iri == "https://example.org/b#"


def test_expand_compact_flatten_and_idempotence() -> None:
    doc = {
        "@context": [
            W3C_RECOMMENDED_CONTEXT_URLS[0],
            {
                "@version": 1.1,
                "@base": "https://example.org/data/",
                "@vocab": "https://example.org/vocab#",
                "parentOf": {"@reverse": "childOf", "@type": "@id"},
                "items": {"@id": "https://example.org/vocab#items", "@container": "@list"},
                "labels": {"@id": "rdfs:label", "@container": "@language"},
            },
        ],
        "@id": "people/alice",
        "@type": "foaf:Person",
        "name": "Alice",
        "parentOf": "people/bob",
        "items": ["a", "b"],
        "labels": {"en": "Alice", "pt": "Alicia"},
        "@nest": {"role": "scientist"},
        "@included": [{"@id": "people/carol", "@type": "foaf:Person"}],
    }
    expanded = expand(doc)
    # W3C JSON-LD 1.1 expansion idempotence: expand(expand(doc)) == expand(doc).
    assert expand(expanded) == expanded

    node = expanded[0]
    assert node["@id"] == "https://example.org/data/people/alice"
    assert node["@type"] == ["http://xmlns.com/foaf/0.1/Person"]
    assert node["https://example.org/vocab#role"] == [{"@value": "scientist"}]
    assert node["@reverse"]["https://example.org/vocab#childOf"] == [{"@id": "https://example.org/data/people/bob"}]
    assert node["https://example.org/vocab#items"] == [{"@list": [{"@value": "a"}, {"@value": "b"}]}]

    # Compaction roundtrip preserves expanded semantics.
    ctx = [
        dict(W3C_RECOMMENDED_CONTEXT),
        {"@vocab": "https://example.org/vocab#", "parentOf": {"@reverse": "childOf", "@type": "@id"}},
    ]
    compacted = compact(expanded, ctx)
    assert compacted["@type"] == "foaf:Person"
    assert expand(compacted) == expanded

    # Flattening merges @included and @reverse into top-level node map.
    flat = flatten(doc)
    assert isinstance(flat, list)
    ids = {n["@id"] for n in flat}
    assert "https://example.org/data/people/alice" in ids
    assert "https://example.org/data/people/bob" in ids
    assert "https://example.org/data/people/carol" in ids
    bob = next(n for n in flat if n["@id"] == "https://example.org/data/people/bob")
    assert bob["https://example.org/vocab#childOf"] == [{"@id": "https://example.org/data/people/alice"}]


def test_to_rdf_from_rdf_roundtrip_and_rust_python_parity() -> None:
    doc = {
        "@context": [
            "https://www.w3.org/2013/json-ld-context/rdfa11",
            {
                "@version": 1.1,
                "@base": "https://example.org/data/",
                "@vocab": "https://example.org/vocab#",
                "parentOf": {"@reverse": "childOf", "@type": "@id"},
                "items": {"@id": "https://example.org/vocab#items", "@container": "@list"},
            },
        ],
        "@id": "graphs/g1",
        "@graph": [
            {
                "@id": "nodes/alice",
                "@type": "foaf:Person",
                "name": "Alice",
                "parentOf": "nodes/bob",
                "items": ["x", "y"],
            }
        ],
    }
    py_quads = to_rdf(doc, use_native=False)
    rs_quads = to_rdf(doc, use_native=True)

    def _non_bnode_quads(tbl: pa.Table) -> set[tuple[str, str, str, str]]:
        rows = zip(
            tbl.column("subject").to_pylist(),
            tbl.column("predicate").to_pylist(),
            tbl.column("object").to_pylist(),
            tbl.column("graph").to_pylist(),
            strict=True,
        )
        return {(s, p, o, g) for s, p, o, g in rows if not s.startswith("_:") and not o.startswith("_:")}

    py_set = _non_bnode_quads(py_quads)
    rs_set = _non_bnode_quads(rs_quads)
    assert py_set == rs_set
    assert (
        "https://example.org/data/nodes/alice",
        RDF_TYPE,
        "http://xmlns.com/foaf/0.1/Person",
        "https://example.org/data/graphs/g1",
    ) in py_set
    assert (
        "https://example.org/data/nodes/bob",
        "https://example.org/vocab#childOf",
        "https://example.org/data/nodes/alice",
        "https://example.org/data/graphs/g1",
    ) in py_set
    # Both Rust and Python emit rdf:rest -> rdf:nil list termination.
    assert any(
        p == RDF_REST and o == RDF_NIL
        for p, o in zip(py_quads.column("predicate").to_pylist(), py_quads.column("object").to_pylist(), strict=True)
    )
    assert any(
        p == RDF_REST and o == RDF_NIL
        for p, o in zip(rs_quads.column("predicate").to_pylist(), rs_quads.column("object").to_pylist(), strict=True)
    )

    # from_rdf -> to_rdf preserves every non-blank-node quad and named graph.
    rebuilt = from_rdf(py_quads)
    re_quads = to_rdf(rebuilt, use_native=False)
    assert _non_bnode_quads(re_quads) == py_set


def test_ontology_graph_jsonld_roundtrip_and_jcube_context() -> None:
    tables = {
        "labs": pa.table({"glucose": [5.4, None, 6.1], "sodium": [140.0, 139.0, 141.0]}),
    }
    schema = GeneralizedSchema(
        tables={
            "labs": (
                FieldSpec("glucose", scalar_space("labs.glucose")),
                FieldSpec("sodium", scalar_space("labs.sodium")),
            )
        }
    )
    graph = compile_ontology_graph(tables, schema=schema)
    doc = graph.to_jsonld()
    assert "@context" in doc
    assert "@graph" in doc

    restored = OntologyGraph.from_jsonld(json.dumps(doc))
    assert set(restored.nodes.keys()) == set(graph.nodes.keys())
    assert len(restored.edges) == len(graph.edges)
    for nid, node in graph.nodes.items():
        assert restored.nodes[nid].kind == node.kind
        assert restored.nodes[nid].label == node.label

    # Native Rust parser ingests JCube's canonical measure context URL offline.
    jcube_doc = {
        "@context": JCUBE_MEASURE_CONTEXT_URL,
        "@id": "urn:jcube:ontology:field:labs::glucose",
        "@type": "OntologyNode",
        "kind": "field",
        "label": "glucose",
        "in_space": "urn:jcube:ontology:space:labs.glucose@1",
    }
    rs_tbl = to_rdf(jcube_doc, use_native=True)
    py_tbl = to_rdf(jcube_doc, use_native=False)
    assert rs_tbl.num_rows == py_tbl.num_rows == 4
    assert JCUBE_MEASURE_CONTEXT["@protected"] is True


def test_jsonld_core_exports_are_zero_torch() -> None:
    import subprocess

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, event_jepa_cube as jc; "
                "assert 'torch' not in sys.modules; "
                "assert jc.jsonld_expand({'@id': 'https://example.org/x'}) == []"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert jc.jsonld_expand is expand
    assert jc.jsonld_compact is compact
    assert jc.jsonld_flatten is flatten
    assert jc.jsonld_to_rdf is to_rdf
    assert jc.jsonld_from_rdf is from_rdf
    assert jc.W3C_RECOMMENDED_CONTEXT is W3C_RECOMMENDED_CONTEXT


def test_keyword_aliases_preserve_node_id_and_type() -> None:
    doc = {
        "@context": {"id": "@id", "type": "@type", "name": "https://example.org/name"},
        "id": "https://example.org/alice",
        "type": "https://example.org/Person",
        "name": "Alice",
    }
    expanded = expand(doc)
    assert expanded[0]["@id"] == "https://example.org/alice"
    assert expanded[0]["@type"] == ["https://example.org/Person"]
    py_quads = to_rdf(doc, use_native=False)
    rs_quads = to_rdf(doc, use_native=True)
    for table in (py_quads, rs_quads):
        rows = set(
            zip(
                table.column("subject").to_pylist(),
                table.column("predicate").to_pylist(),
                table.column("object").to_pylist(),
                strict=True,
            )
        )
        assert ("https://example.org/alice", RDF_TYPE, "https://example.org/Person") in rows
        assert ("https://example.org/alice", "https://example.org/name", '"Alice"') in rows


def test_forward_prefix_references_are_order_independent() -> None:
    forward = {"name": "ex:name", "ex": "https://example.org/"}
    reverse = {"ex": "https://example.org/", "name": "ex:name"}
    fwd_ctx = process_context(ActiveContext(), forward)
    rev_ctx = process_context(ActiveContext(), reverse)
    assert fwd_ctx.terms["name"].iri == "https://example.org/name"
    assert rev_ctx.terms["name"].iri == "https://example.org/name"
    doc_fwd = {"@context": forward, "@id": "https://example.org/s", "name": "Alice"}
    doc_rev = {"@context": reverse, "@id": "https://example.org/s", "name": "Alice"}
    assert expand(doc_fwd) == expand(doc_rev)
    py_fwd = to_rdf(doc_fwd, use_native=False).to_pydict()
    rs_fwd = to_rdf(doc_fwd, use_native=True).to_pydict()
    assert py_fwd["predicate"] == ["https://example.org/name"]
    assert rs_fwd["predicate"] == ["https://example.org/name"]


def test_implicit_iri_mapping() -> None:
    vocab = "https://example.org/"
    ctx = process_context(ActiveContext(), {"@vocab": vocab, "name": {"@container": "@set"}})
    assert ctx.terms["name"].iri == vocab + "name"
    assert ctx.terms["name"].containers == ("@set",)
    assert process_context(ctx, {"name": {"@id": None}}).terms["name"].iri is None
    with pytest.raises(JsonLdError, match="invalid IRI mapping"):
        process_context(ActiveContext(), {"name": {}})


@pytest.mark.parametrize(
    ("context", "key"),
    [
        ({"@vocab": "https://example.org/", "name": {"@container": "@set"}}, "name"),
        ({"@vocab": "https://example.org/", "name": "name"}, "name"),
        ([{"name": "urn:old"}, {"@vocab": "https://example.org/", "name": {"@id": "name"}}], "name"),
        ({"ex:name": {}, "ex": "https://example.org/"}, "ex:name"),
        ({"ex": "https://example.org/", "ex:name": {}}, "ex:name"),
        ({"alias": "name", "name": {"@type": "@id"}, "@vocab": "https://example.org/"}, "alias"),
        ({"alias": "ex:name", "ex:name": {}, "ex": {"@id": "https://example.org/"}}, "alias"),
        ({"@vocab": "urn:other:", "https://example.org/name": {}}, "https://example.org/name"),
    ],
)
def test_implicit_iri_native_parity(native_graph_module: Any, context: object, key: str) -> None:
    doc = {"@context": context, "@id": "urn:s", key: "Alice"}
    expected = to_rdf(doc, use_native=False)
    assert expected.column("predicate").to_pylist() == ["https://example.org/name"]
    native = native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
    assert native is not None and native.to_pydict() == expected.to_pydict()


@pytest.mark.parametrize(
    "terms",
    [
        {"a": "b", "b": {"@id": "a"}},
        {"a": {"@type": "a"}},
        {"a": {"@reverse": "a"}},
        {"ex": "ex:name", "ex:name": {}},
        {"a": "ex:name", "ex:name": {"@type": "a"}, "ex": "https://example.org/"},
    ],
)
def test_cyclic_iri_mapping(terms: dict[str, object]) -> None:
    with pytest.raises(JsonLdError, match="cyclic IRI mapping"):
        process_context(ActiveContext(), {"@vocab": "https://example.org/", **terms})


def test_implicit_datatype_native_parity(native_graph_module: Any) -> None:
    ctx = {"@vocab": "https://example.org/", "date": {"@type": "x:date"}, "x": "http://www.w3.org/2001/XMLSchema#"}
    doc = {"@context": ctx, "@id": "urn:s", "date": "2012-10-28"}
    expected = to_rdf(doc, use_native=False)
    assert expected.column("object").to_pylist() == ['"2012-10-28"^^<http://www.w3.org/2001/XMLSchema#date>']
    native = native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
    assert native is not None and native.to_pydict() == expected.to_pydict()


def test_explicit_compact_iri_consistency(native_graph_module: Any) -> None:
    for mapping in ("ex:other", {"@id": "ex:other"}, "https://example.org/name"):
        ctx = {"ex:name": mapping, "ex": "https://example.org/"}
        doc = {"@context": ctx, "@id": "urn:s", "ex:name": "Alice"}
        if mapping == "https://example.org/name":
            native = native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
            assert native is not None and native.to_pydict() == to_rdf(doc, use_native=False).to_pydict()
        else:
            with pytest.raises(JsonLdError, match="invalid IRI mapping"):
                process_context(ActiveContext(), ctx)
            with pytest.raises(RuntimeError, match="invalid IRI mapping"):
                native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")


@pytest.mark.parametrize(
    ("context", "key", "value", "predicate", "obj"),
    [
        ({"@vocab": "urn:v:", "name": {"@language": "pt"}}, "name", "Alice", "urn:v:name", '"Alice"@pt'),
        (
            {"@vocab": "urn:v:", "kind": "ex:kind", "ex": "https://example.org/"},
            "name",
            {"@value": "Alice", "@type": "kind"},
            "urn:v:name",
            '"Alice"^^<https://example.org/kind>',
        ),
        ({"tag": "urn:ordinary"}, "tag:item", "Alice", "tag:item", '"Alice"'),
        ({"@vocab": "v/", "@base": "https://example.org/"}, "name", "Alice", "https://example.org/v/name", '"Alice"'),
    ],
)
def test_context_dependency_outputs(
    native_graph_module: Any, context: object, key: str, value: object, predicate: str, obj: str
) -> None:
    doc = {"@context": context, "@id": "urn:s", key: value}
    expected = {"subject": ["urn:s"], "predicate": [predicate], "object": [obj], "graph": [""]}
    assert to_rdf(doc, use_native=False).to_pydict() == expected
    native = native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
    assert native is not None and native.to_pydict() == expected


def test_context_dependency_type_map(native_graph_module: Any) -> None:
    ctx = {"@vocab": "urn:v:", "@base": "https://example.org/", "items": {"@container": "@type"}}
    doc = {"@context": ctx, "@id": "urn:s", "items": {"T": "item"}}
    item = "https://example.org/item"
    expected = sorted([("urn:s", "urn:v:items", item, ""), (item, RDF_TYPE, "urn:v:T", "")])
    native = native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
    assert native is not None
    for table in (to_rdf(doc, use_native=False), native):
        assert sorted(zip(*(col.to_pylist() for col in table.columns), strict=True)) == expected


@pytest.mark.parametrize(
    ("context", "code"),
    [
        ({"@vocab": "urn:v:", "foo": {"@type": "literal", "@container": "@type"}}, "invalid type mapping"),
        ({"x": {"@id": "urn:x", "@context": {"a": "b", "b": "a"}}}, "invalid scoped context"),
        ({"./x": "urn:wrong"}, "invalid IRI mapping"),
        ({"a": {"@id": "@type", "@prefix": True}}, "invalid term definition"),
        ({"@vocab": "urn:v:", "a": {"@type": "ex:foo"}, "ex": "a"}, "cyclic IRI mapping"),
        ({"@vocab": "urn:v:", "a": {"@container": "@index", "@index": "b"}, "b": None}, "invalid term definition"),
    ],
)
def test_context_dependency_errors(native_graph_module: Any, context: object, code: str) -> None:
    doc = {"@context": context, "@id": "urn:s"}
    with pytest.raises(JsonLdError) as exc:
        expand(doc)
    assert exc.value.code == code
    with pytest.raises(RuntimeError, match=f"^{code}(:|$)"):
        native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")


def test_context_dependency_json_literal(native_graph_module: Any) -> None:
    ctx = {"@vocab": "urn:v:", "payload": {"@type": "@json"}}
    data = {"@context": {"a": "b", "b": "a"}, "items": [None, True, "x"]}
    doc = {"@context": ctx, "@id": "urn:s", "payload": data}
    assert expand(doc) == [{"@id": "urn:s", "urn:v:payload": [{"@value": data, "@type": "@json"}]}]
    python = to_rdf(doc, use_native=False)
    assert python.num_rows == 1
    assert python.column("object")[0].as_py().endswith("^^<http://www.w3.org/1999/02/22-rdf-syntax-ns#JSON>")
    native = native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
    assert native is not None and native.to_pydict() == python.to_pydict()


def test_context_dependency_aliased_json_null(native_graph_module: Any) -> None:
    ctx = {"value": "@value", "type": "@type", "json": "@json"}
    doc = {"@context": ctx, "@id": "urn:s", "urn:p": {"type": "json", "value": None}}
    assert expand(doc) == [{"@id": "urn:s", "urn:p": [{"@value": None, "@type": "@json"}]}]
    native = native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
    assert native is not None and native.to_pydict() == to_rdf(doc, use_native=False).to_pydict()


def test_context_dependency_import() -> None:
    contexts = {
        "https://example.org/sub/main": {"@context": {"@import": "terms", "ex": "urn:local:"}},
        "https://example.org/sub/terms": {"@context": {"name": "ex:name", "ex": "urn:original:"}},
        "https://example.org/sub/loop": {"@context": "loop"},
    }
    active = ActiveContext(base_iri="https://example.org/")
    resolved = process_context(active, "sub/main", document_loader=contexts.__getitem__)
    assert resolved.terms["name"].iri == "urn:local:name"
    with pytest.raises(JsonLdError, match="recursive context inclusion"):
        process_context(active, "sub/loop", document_loader=contexts.__getitem__)


def test_explicit_sets_keep_scalar_property_values() -> None:
    ctx = {"@vocab": "https://example.org/"}
    array_doc = {"@context": ctx, "tags": ["x", "y"]}
    set_doc = {"@context": ctx, "tags": {"@set": ["x", "y"]}}
    assert expand(array_doc) == expand(set_doc)
    tagged = expand(set_doc)[0]["https://example.org/tags"]
    assert tagged == [{"@value": "x"}, {"@value": "y"}]
    native = to_rdf(
        {"@context": ctx, "@id": "https://example.org/s", "tags": {"@set": ["x", "y"]}},
        use_native=True,
    )
    objects = set(native.column("object").to_pylist())
    assert objects == {'"x"', '"y"'}


def test_language_maps_compact_and_reexpand() -> None:
    ctx = {"labels": {"@id": "https://example.org/labels", "@container": "@language"}}
    doc = {"@context": ctx, "labels": {"en": "Alice"}}
    expanded = expand(doc)
    compacted = compact(expanded, ctx)
    assert compacted["labels"] == {"en": "Alice"}
    assert expand(compacted) == expanded


def test_rdf_conversion_preserves_literal_datatype_and_language() -> None:
    iri_literal = {
        "@id": "https://example.org/s",
        "https://example.org/p": {"@value": "https://example.org/literal"},
    }
    lang_literal = {
        "@id": "https://example.org/s",
        "https://example.org/p": {"@value": "hello", "@language": "en"},
    }
    typed_literal = {
        "@id": "https://example.org/s",
        "https://example.org/p": {"@value": "42", "@type": "http://www.w3.org/2001/XMLSchema#integer"},
    }
    for doc, expected_object in (
        (iri_literal, '"https://example.org/literal"'),
        (lang_literal, '"hello"@en'),
        (typed_literal, '"42"^^<http://www.w3.org/2001/XMLSchema#integer>'),
    ):
        py_quads = to_rdf(doc, use_native=False)
        rs_quads = to_rdf(doc, use_native=True)
        assert py_quads.column("object").to_pylist() == [expected_object]
        assert rs_quads.column("object").to_pylist() == [expected_object]
        restored = from_rdf(py_quads)[0]["https://example.org/p"][0]
        if "@language" in doc["https://example.org/p"]:
            assert restored["@language"] == "en"
            assert restored["@value"] == "hello"
        elif "@type" in doc["https://example.org/p"]:
            assert restored["@type"] == "http://www.w3.org/2001/XMLSchema#integer"
            assert restored["@value"] == "42"
        else:
            assert restored == {"@value": "https://example.org/literal"}


def test_free_floating_values_and_references_are_dropped_only_at_graph_boundaries() -> None:
    ref = {"@id": "urn:x"}
    value = {"@value": "x"}
    node = {"@id": "urn:s", "urn:p": [ref, value]}
    assert expand([ref, value, {"@list": [node]}]) == []
    assert expand({"@graph": [{"@set": [ref, value, node]}]}) == [node]


def test_direction_and_language_overrides() -> None:
    ctx = {
        "@vocab": "urn:v:",
        "@language": "en",
        "@direction": "rtl",
        "labels": {"@container": "@language", "@direction": "ltr"},
        "plain": {"@direction": None, "@language": None},
        "items": {"@container": "@list"},
    }
    assert expand({"@context": ctx, "labels": {"FR": "bon"}, "plain": "x", "items": ["y", 1]}) == [
        {
            "urn:v:labels": [{"@value": "bon", "@language": "fr", "@direction": "ltr"}],
            "urn:v:plain": [{"@value": "x"}],
            "urn:v:items": [{"@list": [{"@value": "y", "@language": "en", "@direction": "rtl"}, {"@value": 1}]}],
        }
    ]


def test_type_scope_retains_references_and_reverts_at_child_nodes(native_graph_module: Any) -> None:
    ctx = {
        "@vocab": "urn:outer:",
        "@base": "https://host/a/",
        "T": {"@context": {"@base": "https://host/b/", "@vocab": "urn:inner:"}},
    }
    doc = {"@context": ctx, "@type": "T", "@id": "x", "ref": {"@id": "y"}, "nested": {"@id": "z", "name": "Alice"}}
    assert expand(doc) == [
        {
            "@type": ["urn:outer:T"],
            "@id": "https://host/b/x",
            "urn:inner:ref": [{"@id": "https://host/b/y"}],
            "urn:inner:nested": [{"@id": "https://host/a/z", "urn:outer:name": [{"@value": "Alice"}]}],
        }
    ]
    _assert_direct_parity(native_graph_module, doc, 4)


def _assert_direct_parity(native: Any, doc: dict[str, Any], count: int) -> None:
    expected = to_rdf(doc, use_native=False)
    actual = native.parse_tbox_native(json.dumps(doc), fmt="jsonld")
    assert actual is not None
    assert actual.num_rows == expected.num_rows == count
    assert sorted(zip(*actual.to_pydict().values(), strict=True)) == sorted(
        zip(*expected.to_pydict().values(), strict=True)
    )


def test_scoped_nesting_and_nonpropagating_context(native_graph_module: Any) -> None:
    ctx = {
        "@vocab": "urn:base:",
        "group": {"@id": "@nest", "@context": {"@vocab": "urn:nested:"}},
        "child": {"@context": {"@propagate": False, "p": {"@type": "@id"}}},
    }
    doc = {
        "@context": ctx,
        "group": {"@nest": {"@id": "urn:s", "@type": "T", "name": "Alice"}},
        "child": {"@id": "urn:c", "p": {"@id": "urn:d", "p": "literal"}},
    }
    node = expand(doc)[0]
    assert node["@id"] == "urn:s"
    assert node["urn:nested:name"] == [{"@value": "Alice"}]
    assert node["urn:base:child"][0]["urn:base:p"][0]["urn:base:p"] == [{"@value": "literal"}]
    _assert_direct_parity(native_graph_module, doc, 5)


def test_graph_map_wraps_items_once_and_retains_named_graphs(native_graph_module: Any) -> None:
    ctx = {"@vocab": "urn:v:", "groups": {"@container": ["@graph", "@id"]}}
    doc = {
        "@context": ctx,
        "@id": "urn:s",
        "groups": {"urn:g": [{"@graph": {"@id": "urn:a", "p": 1}}, {"@id": "urn:b", "p": 2}]},
    }
    groups = expand(doc)[0]["urn:v:groups"]
    assert groups == [
        {"@id": "urn:g", "@graph": [{"@id": iri, "urn:v:p": [{"@value": i}]}]}
        for i, iri in enumerate(("urn:a", "urn:b"), 1)
    ]
    _assert_direct_parity(native_graph_module, doc, 3)
    assert sorted(to_rdf(doc, use_native=False)["graph"].to_pylist()) == ["", "urn:g", "urn:g"]


def test_property_index_and_reverse_of_reverse(native_graph_module: Any) -> None:
    ctx = {
        "@vocab": "urn:v:",
        "author": {"@container": "@index", "@index": "role", "@type": "@id"},
        "role": {"@type": "@vocab"},
        "back": {"@reverse": "urn:next"},
        "none": "@none",
    }
    doc = {
        "@context": ctx,
        "@id": "urn:book",
        "author": {"guest": {"@id": "urn:a", "role": "writer"}, "none": "urn:b"},
        "@reverse": {"back": {"@id": "urn:c"}},
    }
    node = expand(doc)[0]
    assert node["urn:v:author"] == [
        {"@id": "urn:a", "urn:v:role": [{"@id": "urn:v:guest"}, {"@id": "urn:v:writer"}]},
        {"@id": "urn:b"},
    ]
    assert node["urn:next"] == [{"@id": "urn:c"}]
    _assert_direct_parity(native_graph_module, doc, 5)


def test_sets_deduplicate_after_index_removal_and_nested_lists_retain_order(native_graph_module: Any) -> None:
    ctx = {"@vocab": "urn:v:", "labels": {"@container": "@index"}, "items": {"@container": "@list"}}
    doc = {"@context": ctx, "@id": "urn:s", "labels": {"a": True, "b": True}, "items": [["x", "x"], [], ["y"]]}
    node = expand(doc)[0]
    assert node["urn:v:labels"] == [{"@value": True, "@index": "a"}, {"@value": True, "@index": "b"}]
    assert node["urn:v:items"] == [
        {"@list": [{"@list": [{"@value": "x"}, {"@value": "x"}]}, {"@list": []}, {"@list": [{"@value": "y"}]}]}
    ]
    for table in (to_rdf(doc, use_native=False), native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")):
        assert table is not None and table.num_rows == 14
        assert table["predicate"].to_pylist().count("urn:v:labels") == 1
        assert table["object"].to_pylist().count('"x"') == 2


def test_document_base_reset_and_network_path_resolution(native_graph_module: Any) -> None:
    doc = {
        "@context": {"@base": "https://a/x/y", "@vocab": "urn:v:"},
        "@id": "../s",
        "ref": {"@id": "//b/a/../person?q=1#me"},
        "nested": {"@context": None, "@id": "child", "urn:p": 1},
    }
    node = expand(doc, base="https://origin/doc")[0]
    assert node["@id"] == "https://a/s"
    assert node["urn:v:ref"] == [{"@id": "https://b/person?q=1#me"}]
    assert node["urn:v:nested"][0]["@id"] == "https://origin/child"
    _assert_direct_parity(native_graph_module, doc, 3)


@pytest.mark.parametrize(
    ("doc", "code"),
    [
        ({"@context": {"@direction": "x"}}, "invalid base direction"),
        ({"urn:p": {"@direction": "bad"}}, "invalid base direction"),
        ({"urn:p": {"@value": None, "@direction": "bad"}}, "invalid base direction"),
        ({"urn:p": {"@value": None, "@language": 1}}, "invalid language-tagged string"),
        ({"urn:p": {"@value": "x", "@type": "urn:t", "@direction": "bad"}}, "invalid base direction"),
        ({"urn:p": {"@value": "x", "@type": "urn:t", "@direction": "ltr"}}, "invalid value object"),
        ({"urn:p": {"@value": "x", "@id": "urn:s"}}, "invalid value object"),
        ({"urn:p": {"@value": "x", "@language": 1}}, "invalid language-tagged string"),
        ({"urn:p": {"@value": False, "@language": "fr"}}, "invalid language-tagged value"),
        ({"urn:p": {"@value": "x", "@index": 1}}, "invalid @index value"),
        ({"urn:p": {"@set": [], "@id": "urn:s"}}, "invalid set or list object"),
        ({"@included": "x"}, "invalid @included value"),
        ({"@included": {"@list": []}}, "invalid @included value"),
        ({"@included": {"@value": "x"}}, "invalid @included value"),
        ({"@reverse": {"urn:p": "x"}}, "invalid reverse property value"),
        ({"@context": {"r": {"@reverse": "urn:p"}}, "r": {"@list": ["x"]}}, "invalid reverse property value"),
        ({"@context": {"v": "@value"}, "@nest": {"v": "x"}}, "invalid @nest value"),
        (
            {"@context": {"@vocab": "urn:v:", "p": {"@container": "@index", "@index": "k"}}, "p": {"index": 1}},
            "invalid value object",
        ),
    ],
)
def test_invalid_expansion_shapes(native_graph_module: Any, doc: dict[str, Any], code: str) -> None:
    with pytest.raises(JsonLdError) as exc:
        expand(doc)
    assert exc.value.code == code
    with pytest.raises(RuntimeError, match=f"^{code}(:|$)"):
        native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")


def test_dropped_values_do_not_create_empty_lists_or_nodes(native_graph_module: Any) -> None:
    doc = {
        "@context": {"@vocab": "urn:v:", "items": {"@container": "@list"}},
        "@id": "urn:s",
        "items": {"@value": None},
        "label": {"@context": {}, "@language": "en"},
        "p": "x",
    }
    assert expand(doc) == [{"@id": "urn:s", "urn:v:p": [{"@value": "x"}]}]
    _assert_direct_parity(native_graph_module, doc, 1)
    doc["items"] = []
    _assert_direct_parity(native_graph_module, doc, 2)


@pytest.mark.parametrize("keyword", ["@value", "@language", "@direction", "@index"])
@pytest.mark.parametrize("reverse_order", [False, True])
def test_value_object_keyword_collision(native_graph_module: Any, keyword: str, reverse_order: bool) -> None:
    values = {
        "@value": ("first", "second"),
        "@language": ("en", "fr"),
        "@direction": ("ltr", "rtl"),
        "@index": ("a", "b"),
    }
    entries = [(keyword, values[keyword][0]), ("alias", values[keyword][1])]
    if reverse_order:
        entries.reverse()
    obj = dict(entries)
    if keyword != "@value":
        obj["@value"] = "literal"
    doc = {"@context": {"alias": keyword}, "@id": "urn:s", "urn:p": obj}
    with pytest.raises(JsonLdError, match="colliding keywords"):
        expand(doc)
    with pytest.raises(JsonLdError, match="colliding keywords"):
        to_rdf(doc, use_native=False)
    with pytest.raises(RuntimeError, match="colliding keywords"):
        native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")


@pytest.mark.parametrize("extra", [{}, {"unmapped": "ignored"}, {"discard": "ignored"}, {"@future": 12}])
def test_value_object_filters_ignored_keys(native_graph_module: Any, extra: dict[str, Any]) -> None:
    doc = {
        "@context": {"v": "@value", "discard": None},
        "@id": "urn:s",
        "urn:p": {"v": "only", **extra},
    }
    assert expand(doc) == [{"@id": "urn:s", "urn:p": [{"@value": "only"}]}]
    expected = to_rdf(doc, use_native=False)
    assert expected["object"].to_pylist() == ['"only"']
    native = native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
    assert native is not None and native.to_pydict() == expected.to_pydict()


@pytest.mark.parametrize(
    ("context", "extra"),
    [({}, {"urn:extra": 1}), ({"extra": "urn:extra"}, {"extra": 1}), ({"@vocab": "urn:v:"}, {"extra": 1})],
)
def test_value_object_rejects_real_extra_properties(
    native_graph_module: Any, context: dict[str, Any], extra: dict[str, Any]
) -> None:
    doc = {"@context": {"v": "@value", **context}, "@id": "urn:s", "urn:p": {"v": "only", **extra}}
    with pytest.raises(JsonLdError, match="invalid value object"):
        expand(doc)
    with pytest.raises(RuntimeError, match="invalid value object"):
        native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")


def test_value_object_multiple_types_are_not_keyword_collisions(native_graph_module: Any) -> None:
    context = {"t": "@type"}
    doc = {"@context": context, "@id": "urn:s", "urn:p": {"@value": "x", "@type": "urn:a", "t": "urn:b"}}
    with pytest.raises(JsonLdError, match="invalid typed value"):
        expand(doc)
    with pytest.raises(RuntimeError, match="invalid typed value"):
        native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
    # In a node object the exception remains valid: both types are retained.
    node = {"@context": context, "@id": "urn:s", "@type": "urn:a", "t": "urn:b"}
    assert expand(node) == [{"@id": "urn:s", "@type": ["urn:a", "urn:b"]}]
    _assert_direct_parity(native_graph_module, node, 2)


@pytest.mark.parametrize("first", ["a", "@value"])
@pytest.mark.parametrize("value", [None, "literal"])
def test_value_object_colliding_aliases_fail_even_for_null(
    native_graph_module: Any, first: str, value: str | None
) -> None:
    doc = {"@context": {"a": "@value", "b": "@value"}, "@id": "urn:s", "urn:p": {first: value, "b": "second"}}
    with pytest.raises(JsonLdError, match="colliding keywords"):
        expand(doc)
    with pytest.raises(RuntimeError, match="colliding keywords"):
        native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")


def test_value_object_null_with_multiple_types_is_dropped(native_graph_module: Any) -> None:
    doc = {"@context": {"t": "@type"}, "@id": "urn:s", "urn:p": {"@value": None, "@type": "urn:a", "t": "urn:b"}}
    assert expand(doc) == []
    _assert_direct_parity(native_graph_module, doc, 0)
    doc["urn:p"]["t"] = 123
    with pytest.raises(JsonLdError, match="invalid type value"):
        expand(doc)
    with pytest.raises(RuntimeError, match="invalid type value"):
        native_graph_module.parse_tbox_native(json.dumps(doc), fmt="jsonld")
