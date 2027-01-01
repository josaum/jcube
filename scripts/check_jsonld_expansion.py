"""Run the W3C JSON-LD 1.1 expansion manifest and compare raw Python and Rust RDF.

Build the native library in release mode and install NetworkX in the test environment.
Run PYTHONPATH=. python scripts/check_jsonld_expansion.py /path/to/json-ld-api/tests
using w3c/json-ld-api at fd4f7eb41f679fb73a54923143c473c3a1d06093.
No network loader is used. The native API only takes document bytes, so both RDF
paths get the same unmodified input without the expansion runner's options.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urldefrag, urljoin

import networkx as nx

from event_jepa_cube.jsonld import JsonLdError, expand, to_rdf
from event_jepa_cube.native_graph import parse_tbox_native


def canonical(value, key=None, literal=False):
    """Ignore set order and language tag case, but keep repetitions, lists and JSON literals."""
    if isinstance(value, dict):
        is_json = value.get("@type") == "@json"
        return "object", tuple(
            sorted((k, canonical(v, k, literal or (is_json and k == "@value"))) for k, v in value.items())
        )
    if isinstance(value, list):
        values = [canonical(v, key, literal) for v in value]
        return "array", tuple(values if key == "@list" or literal else sorted(values))
    if type(value) in (int, float):
        return "number", value
    if key == "@language" and isinstance(value, str) and not literal:
        value = value.lower()
    return type(value).__name__, value


def graph(rows):
    """Represent each quad and each slot separately, sharing blank nodes across graphs."""
    result = nx.DiGraph()
    for i, row in enumerate(rows):
        result.add_node(i, label="quad")
        for j, term in enumerate(row):
            result.add_node((i, j), label=j)
            result.add_node(term, label="blank" if term.startswith("_:") else ("fixed", term))
            result.add_edge(i, (i, j))
            result.add_edge((i, j), term)
    return result


def rows(table):
    return sorted(tuple(r[k] for k in ("subject", "predicate", "object", "graph")) for r in table.to_pylist())


def parity(text):
    try:
        native = parse_tbox_native(text, fmt="jsonld")
    except RuntimeError as error:
        native_code = str(error).split(":", 1)[0]
    else:
        if native is None:
            raise RuntimeError("Build the Rust library with jcube_parse_tbox before comparing RDF")
        native_code = None
    try:
        python = to_rdf(text, use_native=False)
    except JsonLdError as error:
        return "same error" if error.code == native_code else "different"
    if native_code is not None:
        return "different"
    a, b = rows(python), rows(native)
    if a == b or (len(a) == len(b) and nx.is_isomorphic(graph(a), graph(b), node_match=lambda x, y: x == y)):
        return "same quads"
    return "different"


def read(root, name):
    path = (root / name).resolve()
    path.relative_to(root)
    return path.read_text(encoding="utf-8")


def expansion(root, base, case, text):
    options = case.get("option", {})
    if options.get("specVersion") == "json-ld-1.0":
        return "1.0 only"
    if options.get("processingMode") == "json-ld-1.0":
        return "1.0 mode"
    url = urljoin(base, case["input"])

    def loader(link):
        target = urldefrag(urljoin(url, link))[0]
        if target.startswith(base):
            try:
                return json.loads(read(root, target[len(base) :]))
            except FileNotFoundError:
                pass
        raise JsonLdError("loading remote context failed", target)

    context = None
    if "expandContext" in options:
        context = json.loads(read(root, options["expandContext"]))
        if isinstance(context, dict):
            context = context.get("@context", context)
    try:
        actual = expand(text, base=options.get("base", url), expand_context=context, document_loader=loader)
    except JsonLdError as error:
        return "negative pass" if error.code == case.get("expectErrorCode") else "fail"
    if "expect" in case and canonical(actual) == canonical(json.loads(read(root, case["expect"]))):
        return "positive pass"
    return "fail"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tests", type=Path, help="directory containing expand-manifest.jsonld")
    root = parser.parse_args().tests.resolve()
    manifest = json.loads(read(root, "expand-manifest.jsonld"))
    if not manifest["sequence"]:
        raise ValueError("Empty expansion manifest")
    results, comparisons = Counter(), Counter()
    for case in manifest["sequence"]:
        text = read(root, case["input"])
        status = expansion(root, manifest["baseIri"], case, text)
        match = parity(text)
        results[status] += 1
        comparisons[match] += 1
        if status == "fail" or match == "different":
            print(case["@id"], case["name"], status, match)
    print("Expansion", dict(results))
    print("Raw RDF parity", dict(comparisons))
    return int(bool(results["fail"] or comparisons["different"]))


if __name__ == "__main__":
    raise SystemExit(main())
