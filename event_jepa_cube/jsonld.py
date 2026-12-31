"""W3C JSON-LD 1.1 Processing Algorithms, API & Recommended Context (`event_jepa_cube`).

Implements the core W3C JSON-LD 1.1 Processing Algorithms and API
(https://w3c.github.io/json-ld-api/) and embeds the offline W3C JSON-LD
Recommended Context (https://github.com/w3c/json-ld-rc/) plus JCube's
canonical ``jcube-measure-v1`` vocabulary context.

Zero-``torch``, zero-``numpy``, zero network I/O by default (``INV-002``).
Arrow quad interchange uses the canonical ``(subject, predicate, object, graph)``
schema shared with pure-Rust ``jcube_parse_tbox`` (``INV-003``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any
from urllib.parse import urljoin, urlsplit

import pyarrow as pa

RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDF_TYPE = f"{RDF_NS}type"
RDF_FIRST = f"{RDF_NS}first"
RDF_REST = f"{RDF_NS}rest"
RDF_NIL = f"{RDF_NS}nil"
XSD_NS = "http://www.w3.org/2001/XMLSchema#"

JCUBE_MEASURE_NS = "https://jcube.dev/ns/measure#"
JCUBE_MEASURE_CONTEXT_URL = "https://jcube.dev/contexts/measure-v1.jsonld"

W3C_RECOMMENDED_CONTEXT_URLS: tuple[str, ...] = (
    "https://www.w3.org/2013/json-ld-context/rdfa11",
    "http://www.w3.org/2013/json-ld-context/rdfa11",
    "https://www.w3.org/ns/json-ld-rc",
    "https://www.w3.org/ns/json-ld#",
    "https://w3c.github.io/json-ld-rc/context.jsonld",
    "https://www.w3.org/2011/rdfa-context/rdfa-1.1",
)

# Offline W3C JSON-LD Recommended Context / RDFa 1.1 Initial Context (w3c/json-ld-rc).
W3C_RECOMMENDED_CONTEXT: Mapping[str, str] = MappingProxyType(
    {
        "as": "https://www.w3.org/ns/activitystreams#",
        "csvw": "http://www.w3.org/ns/csvw#",
        "dc": "http://purl.org/dc/terms/",
        "dcat": "http://www.w3.org/ns/dcat#",
        "dcterms": "http://purl.org/dc/terms/",
        "dqv": "http://www.w3.org/ns/dqv#",
        "duv": "http://www.w3.org/ns/duv#",
        "foaf": "http://xmlns.com/foaf/0.1/",
        "grddl": "http://www.w3.org/2003/g/data-view#",
        "ldp": "http://www.w3.org/ns/ldp#",
        "ma": "http://www.w3.org/ns/ma-ont#",
        "oa": "http://www.w3.org/ns/oa#",
        "odrl": "http://www.w3.org/ns/odrl/2/",
        "org": "http://www.w3.org/ns/org#",
        "owl": "http://www.w3.org/2002/07/owl#",
        "prov": "http://www.w3.org/ns/prov#",
        "qb": "http://purl.org/linked-data/cube#",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "rif": "http://www.w3.org/2007/rif#",
        "rr": "http://www.w3.org/ns/r2rml#",
        "schema": "http://schema.org/",
        "sd": "http://www.w3.org/ns/sparql-service-description#",
        "sh": "http://www.w3.org/ns/shacl#",
        "skos": "http://www.w3.org/2004/02/skos/core#",
        "skosxl": "http://www.w3.org/2008/05/skos-xl#",
        "sosa": "http://www.w3.org/ns/sosa/",
        "ssn": "http://www.w3.org/ns/ssn/",
        "time": "http://www.w3.org/2006/time#",
        "v": "http://rdf.data-vocabulary.org/#",
        "vcard": "http://www.w3.org/2006/vcard/ns#",
        "void": "http://rdfs.org/ns/void#",
        "wdr": "http://www.w3.org/2007/05/powder#",
        "wdrs": "http://www.w3.org/2007/05/powder-s#",
        "xhv": "http://www.w3.org/1999/xhtml/vocab#",
        "xml": "http://www.w3.org/XML/1998/namespace",
        "xsd": "http://www.w3.org/2001/XMLSchema#",
    }
)

_KEYWORDS: frozenset[str] = frozenset(
    {
        "@base",
        "@container",
        "@context",
        "@direction",
        "@graph",
        "@id",
        "@import",
        "@included",
        "@index",
        "@json",
        "@language",
        "@list",
        "@nest",
        "@none",
        "@prefix",
        "@propagate",
        "@protected",
        "@reverse",
        "@set",
        "@type",
        "@value",
        "@version",
        "@vocab",
    }
)

_JCUBE_ID_TERMS: tuple[str, ...] = (
    "source",
    "target",
    "space",
    "has_field",
    "in_space",
    "has_value_kind",
    "means",
    "constrains",
    "related_to",
    "from_table",
    "to_table",
    "maps_from",
    "maps_to",
)

_JCUBE_VOCAB_TERMS: tuple[str, ...] = (
    "Space",
    "Atom",
    "Measure",
    "Morphism",
    "OntologyGraph",
    "OntologyNode",
    "OntologyEdge",
    "SchemaBlock",
    "kind",
    "label",
    "payload_json",
    "space_id",
    "version",
    "dimension",
    "geometry",
    "metric",
    "value_kind",
    "atom_weight",
    "provenance",
)


def _build_jcube_measure_context() -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "@version": 1.1,
        "@protected": True,
        "jcube": JCUBE_MEASURE_NS,
    }
    for term in _JCUBE_ID_TERMS:
        ctx[term] = {"@id": f"{JCUBE_MEASURE_NS}{term}", "@type": "@id"}
    for term in _JCUBE_VOCAB_TERMS:
        ctx[term] = f"{JCUBE_MEASURE_NS}{term}"
    return ctx


JCUBE_MEASURE_CONTEXT: dict[str, Any] = _build_jcube_measure_context()

DocumentLoader = Callable[[str], Any]


class JsonLdError(ValueError):
    """W3C JSON-LD 1.1 processing error carrying a standardized error code."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        msg = f"{code}: {detail}" if detail else code
        super().__init__(msg)


@dataclass(frozen=True)
class TermDefinition:
    """Compiled JSON-LD 1.1 term definition inside an ``ActiveContext``."""

    iri: str | None
    prefix: bool = False
    type_mapping: str | None = None
    containers: tuple[str, ...] = ()
    reverse: bool = False
    protected: bool = False
    language: str | None = None
    has_language: bool = False
    nest: str | None = None
    local_context: Any = None
    index: str | None = None
    direction: str | None = None
    has_direction: bool = False


@dataclass(frozen=True)
class ActiveContext:
    """Immutable W3C JSON-LD 1.1 Active Context."""

    base_iri: str | None = None
    vocab: str | None = None
    language: str | None = None
    terms: Mapping[str, TermDefinition] = field(default_factory=dict)
    direction: str | None = None
    document_base: str | None = None
    previous: ActiveContext | None = field(default=None, repr=False, compare=False)


def recommended_context(*, include_jcube: bool = False) -> dict[str, Any]:
    """Return a fresh mutable copy of the W3C JSON-LD Recommended Context."""
    ctx: dict[str, Any] = dict(W3C_RECOMMENDED_CONTEXT)
    if include_jcube:
        ctx.update(JCUBE_MEASURE_CONTEXT)
    return ctx


def _reserved_keyword(value: str) -> bool:
    return value.startswith("@") and value[1:].isascii() and value[1:].isalpha() and value not in _KEYWORDS


def _is_absolute_iri(value: str) -> bool:
    # Recognize IRI schemes by syntax. A scheme need not be hierarchical.
    scheme, colon, _ = value.partition(":")
    return bool(
        colon
        and scheme
        and scheme.isascii()
        and scheme[0].isalpha()
        and all(ch.isalnum() or ch in "+-." for ch in scheme[1:])
        and not any(ch.isspace() for ch in value)
    )


def _check_mapping(iri: str | None, term: str, *, reverse: bool = False) -> None:
    if iri == "@context" and not reverse:
        raise JsonLdError("invalid keyword alias", term)
    if iri is None or not (_is_absolute_iri(iri) or iri.startswith("_:") or (not reverse and iri in _KEYWORDS)):
        raise JsonLdError("invalid IRI mapping", term)


def _resolve_iri(base: str, relative: str) -> str:
    if not relative:
        return base
    if _is_absolute_iri(relative) or relative.startswith("_:"):
        return relative
    if relative.startswith("//"):
        # urljoin leaves dot segments in network-path references untouched.
        parts = urlsplit(relative)
        origin = urljoin(base, f"//{parts.netloc}")
        if not parts.path:
            return urljoin(base, relative)
        return urljoin(origin, parts._replace(netloc="").geturl())
    return urljoin(base, relative)


def expand_iri(
    active_context: ActiveContext,
    value: str | None,
    *,
    vocab: bool = False,
    document_relative: bool = False,
) -> str | None:
    """W3C JSON-LD 1.1 IRI Expansion (§5.2)."""
    if value is None:
        return None
    if value in _KEYWORDS:
        return value
    if _reserved_keyword(value):
        return None
    if value == "":
        return active_context.base_iri if document_relative else None
    if value.startswith("_:"):
        return value
    if vocab and value in active_context.terms:
        return active_context.terms[value].iri
    if ":" in value:
        prefix, suffix = value.split(":", 1)
        if prefix == "_" or suffix.startswith("//"):
            return value
        pref_def = active_context.terms.get(prefix)
        if pref_def is not None and pref_def.prefix and pref_def.iri is not None:
            return f"{pref_def.iri}{suffix}"
        if _is_absolute_iri(value):
            return value
    if vocab and active_context.vocab is not None:
        return f"{active_context.vocab}{value}"
    if document_relative and active_context.base_iri is not None:
        return _resolve_iri(active_context.base_iri, value)
    return value


def _insert_term(
    terms: dict[str, TermDefinition],
    key: str,
    defn: TermDefinition,
    *,
    override_protected: bool,
) -> None:
    prev = terms.get(key)
    if prev is not None and prev.protected and not override_protected:
        comparable = replace(defn, protected=True)
        if comparable != prev:
            raise JsonLdError("protected term redefinition", key)
        defn = comparable
    terms[key] = defn


def _ensure_iri_terms(
    value: str | None,
    *,
    entry: Mapping[str, Any],
    terms: dict[str, TermDefinition],
    defined: dict[str, bool],
    cur_base: str | None,
    cur_vocab: str | None,
    cur_lang: str | None,
    block_protected: bool,
    override_protected: bool,
) -> None:
    if not isinstance(value, str) or not value or value in _KEYWORDS or value.startswith("_:"):
        return
    # Explicit references resolve an exact local term before trying its prefix.
    if value not in entry and ":" in value:
        prefix, suffix = value.split(":", 1)
        if not prefix or prefix == "_" or suffix.startswith("//"):
            return
        value = prefix
    if value in entry:
        _create_term_definition(
            value,
            entry=entry,
            terms=terms,
            defined=defined,
            cur_base=cur_base,
            cur_vocab=cur_vocab,
            cur_lang=cur_lang,
            block_protected=block_protected,
            override_protected=override_protected,
        )


def _create_term_definition(
    term: str,
    *,
    entry: Mapping[str, Any],
    terms: dict[str, TermDefinition],
    defined: dict[str, bool],
    cur_base: str | None,
    cur_vocab: str | None,
    cur_lang: str | None,
    block_protected: bool,
    override_protected: bool,
) -> None:
    if term in _KEYWORDS or term not in entry or _reserved_keyword(term):
        return
    state = defined.get(term)
    if state is True:
        return
    if state is False:
        raise JsonLdError("cyclic IRI mapping", term)
    defined[term] = False
    val = entry[term]
    if not term or not isinstance(val, (str, Mapping, type(None))):
        raise JsonLdError("invalid term definition", term)
    if isinstance(val, str) and val == term:
        val = {}
    target = val.get("@reverse", val.get("@id")) if isinstance(val, Mapping) else val
    if isinstance(target, str) and _reserved_keyword(target):
        if term in terms and terms[term].protected and not override_protected:
            raise JsonLdError("protected term redefinition", term)
        terms.pop(term, None)
        defined[term] = True
        return
    if val is None:
        _insert_term(
            terms,
            term,
            TermDefinition(iri=None, protected=block_protected),
            override_protected=override_protected,
        )
    elif isinstance(val, str):
        _ensure_iri_terms(
            val,
            entry=entry,
            terms=terms,
            defined=defined,
            cur_base=cur_base,
            cur_vocab=cur_vocab,
            cur_lang=cur_lang,
            block_protected=block_protected,
            override_protected=override_protected,
        )
        snapshot = ActiveContext(base_iri=cur_base, vocab=cur_vocab, language=cur_lang, terms=terms)
        expanded = expand_iri(snapshot, val, vocab=True, document_relative=False)
        _check_mapping(expanded, term)
        is_prefix = (
            ":" not in term
            and "/" not in term
            and expanded is not None
            and (expanded.startswith("_:") or expanded[-1] in ":/?#[]@")
        )
        _insert_term(
            terms,
            term,
            TermDefinition(iri=expanded, prefix=is_prefix, protected=block_protected),
            override_protected=override_protected,
        )
    elif isinstance(val, Mapping):
        t_prot = bool(val.get("@protected", block_protected))
        reverse = False
        iri: str | None = None
        type_mapping: str | None = None
        if "@type" in val:
            tval = val["@type"]
            if not isinstance(tval, str):
                raise JsonLdError("invalid type mapping", repr(tval))
            if tval not in _KEYWORDS:
                _ensure_iri_terms(
                    tval,
                    entry=entry,
                    terms=terms,
                    defined=defined,
                    cur_base=cur_base,
                    cur_vocab=cur_vocab,
                    cur_lang=cur_lang,
                    block_protected=block_protected,
                    override_protected=override_protected,
                )
            snapshot = ActiveContext(base_iri=cur_base, vocab=cur_vocab, language=cur_lang, terms=terms)
            type_mapping = tval if tval in _KEYWORDS else expand_iri(snapshot, tval, vocab=True)

            if type_mapping not in {"@id", "@vocab", "@json", "@none"} and not (
                type_mapping and _is_absolute_iri(type_mapping)
            ):
                raise JsonLdError("invalid type mapping", term)

        if "@reverse" in val:
            if "@id" in val or "@nest" in val or val.get("@container") not in (None, "@index", "@set"):
                raise JsonLdError("invalid reverse property", term)
            rval = val["@reverse"]
            if not isinstance(rval, str):
                raise JsonLdError("invalid IRI mapping", "@reverse must be a string")
            reverse = True
            _ensure_iri_terms(
                rval,
                entry=entry,
                terms=terms,
                defined=defined,
                cur_base=cur_base,
                cur_vocab=cur_vocab,
                cur_lang=cur_lang,
                block_protected=block_protected,
                override_protected=override_protected,
            )
            snapshot = ActiveContext(base_iri=cur_base, vocab=cur_vocab, language=cur_lang, terms=terms)
            iri = expand_iri(snapshot, rval, vocab=True, document_relative=False)
            _check_mapping(iri, term, reverse=True)
        elif "@id" in val and val["@id"] != term:
            idval = val["@id"]
            if idval is None:
                iri = None
            elif isinstance(idval, str):
                _ensure_iri_terms(
                    idval,
                    entry=entry,
                    terms=terms,
                    defined=defined,
                    cur_base=cur_base,
                    cur_vocab=cur_vocab,
                    cur_lang=cur_lang,
                    block_protected=block_protected,
                    override_protected=override_protected,
                )
                snapshot = ActiveContext(base_iri=cur_base, vocab=cur_vocab, language=cur_lang, terms=terms)
                iri = expand_iri(snapshot, idval, vocab=True, document_relative=False)
                _check_mapping(iri, term)
            else:
                raise JsonLdError("invalid IRI mapping", repr(idval))

        # JSON-LD 1.1 §4.2.2 steps 14–18. Never look up the term being defined,
        # even if an earlier context supplied a mapping for the same key.
        if not reverse and val.get("@id", term) == term:
            prefix, colon, suffix = term.partition(":")
            if colon and prefix:
                iri = term
                if prefix != "_" and not suffix.startswith("//"):
                    _create_term_definition(
                        prefix,
                        entry=entry,
                        terms=terms,
                        defined=defined,
                        cur_base=cur_base,
                        cur_vocab=cur_vocab,
                        cur_lang=cur_lang,
                        block_protected=block_protected,
                        override_protected=override_protected,
                    )
                    pref = terms.get(prefix)
                    if pref is not None and pref.iri is not None:
                        iri = pref.iri + suffix
            elif cur_vocab is not None:
                iri = cur_vocab + term
            else:
                raise JsonLdError("invalid IRI mapping", term)

        raw_cont = val.get("@container")
        if raw_cont is None:
            containers: tuple[str, ...] = ()
        elif isinstance(raw_cont, str):
            containers = (raw_cont,)
        elif isinstance(raw_cont, list) and all(isinstance(c, str) for c in raw_cont):
            containers = tuple(raw_cont)
        else:
            raise JsonLdError("invalid container mapping", repr(raw_cont))

        if any(c not in {"@list", "@set", "@graph", "@id", "@language", "@type", "@index"} for c in containers) or (
            "@list" in containers and len(containers) > 1
        ):
            raise JsonLdError("invalid container mapping", term)
        if "@type" in containers:
            if type_mapping is None:
                type_mapping = "@id"
            elif type_mapping not in {"@id", "@vocab"}:
                raise JsonLdError("invalid type mapping", term)
        if "@prefix" in val:
            if ":" in term or "/" in term or (val["@prefix"] is True and iri in _KEYWORDS):
                raise JsonLdError("invalid term definition", term)
            if not isinstance(val["@prefix"], bool):
                raise JsonLdError("invalid @prefix value", term)

        direction = val.get("@direction")
        if direction not in (None, "ltr", "rtl"):
            raise JsonLdError("invalid base direction", term)
        has_lang = "@language" in val
        lang_val = val.get("@language")
        if lang_val is not None and not isinstance(lang_val, str):
            raise JsonLdError("invalid language mapping", term)
        term_lang = lang_val.lower() if isinstance(lang_val, str) else None
        prefix_flag = bool(val.get("@prefix", False))
        nest_val = val.get("@nest")
        if nest_val is not None and (not isinstance(nest_val, str) or (nest_val in _KEYWORDS and nest_val != "@nest")):
            raise JsonLdError("invalid @nest value", repr(nest_val))

        _insert_term(
            terms,
            term,
            TermDefinition(
                iri=iri,
                prefix=prefix_flag,
                type_mapping=type_mapping,
                containers=containers,
                reverse=reverse,
                protected=t_prot,
                language=term_lang,
                has_language=has_lang,
                index=val.get("@index"),
                direction=direction,
                has_direction="@direction" in val,
                nest=nest_val,
                local_context=[None] if "@context" in val and val["@context"] is None else val.get("@context"),
            ),
            override_protected=override_protected,
        )
    defined[term] = True

    # §4.2.2 step 14.2.4. Check the spelling independently of the new mapping.
    target = val.get("@id") if isinstance(val, Mapping) else val
    prefix, colon, suffix = term.partition(":")
    if not isinstance(target, str) or target == term:
        return
    if "/" in term and not (prefix and colon):
        if cur_vocab is None or terms[term].iri != cur_vocab + term:
            raise JsonLdError("invalid IRI mapping", term)
    elif prefix and colon and suffix:
        expected = term
        if prefix != "_" and not suffix.startswith("//"):
            _create_term_definition(
                prefix,
                entry=entry,
                terms=terms,
                defined=defined,
                cur_base=cur_base,
                cur_vocab=cur_vocab,
                cur_lang=cur_lang,
                block_protected=block_protected,
                override_protected=override_protected,
            )
            pref = terms.get(prefix)
            if pref is not None and pref.prefix and pref.iri is not None:
                expected = pref.iri + suffix
        if terms[term].iri != expected:
            raise JsonLdError("invalid IRI mapping", term)


def _remote_context_links(context: Any, url: str) -> Any:
    """Resolve nested context references against their document, independently of @base."""
    if isinstance(context, str):
        return urljoin(url, context)
    if isinstance(context, list):
        return [_remote_context_links(value, url) for value in context]
    if not isinstance(context, Mapping):
        return context
    result = dict(context)
    for key, value in context.items():
        if key == "@import" and isinstance(value, str):
            result[key] = urljoin(url, value)
        elif isinstance(value, Mapping) and "@context" in value:
            result[key] = {**value, "@context": _remote_context_links(value["@context"], url)}
    return result


def _load_context(url: str, loader: DocumentLoader | None) -> Any:
    if url in W3C_RECOMMENDED_CONTEXT_URLS:
        return dict(W3C_RECOMMENDED_CONTEXT)
    if url == JCUBE_MEASURE_CONTEXT_URL:
        return [dict(W3C_RECOMMENDED_CONTEXT), JCUBE_MEASURE_CONTEXT]
    if loader is None:
        raise JsonLdError("loading remote context failed", f"offline loader cannot fetch {url!r}")
    loaded = loader(url)
    if not isinstance(loaded, Mapping):
        raise JsonLdError("invalid remote context", url)
    # Existing loaders may return a context map directly.
    return _remote_context_links(loaded.get("@context", loaded), url)


def process_context(
    active_context: ActiveContext,
    local_context: Any,
    *,
    base_iri: str | None = None,
    override_protected: bool = False,
    document_loader: DocumentLoader | None = None,
    _remote_stack: tuple[str, ...] = (),
    _validate_scoped: bool = True,
    _propagate: bool = True,
) -> ActiveContext:
    """W3C JSON-LD 1.1 Context Processing Algorithm (§4.1)."""
    cur_base = active_context.base_iri if active_context.base_iri is not None else base_iri
    cur_vocab = active_context.vocab
    cur_lang = active_context.language
    direction = active_context.direction
    document_base = active_context.document_base if active_context.document_base is not None else base_iri
    previous = active_context.previous
    if isinstance(local_context, Mapping):
        _propagate = local_context.get("@propagate", _propagate)
    if not _propagate and previous is None:
        previous = active_context
    terms: dict[str, TermDefinition] = dict(active_context.terms)

    entries = local_context if isinstance(local_context, list) else [local_context]
    for entry in entries:
        if entry is None:
            if not override_protected and any(t.protected for t in terms.values()):
                raise JsonLdError("invalid context nullification", "protected terms exist")
            cur_base = document_base
            direction = None
            previous = None if _propagate else active_context
            cur_vocab = None
            cur_lang = None
            terms = {}
            continue
        if isinstance(entry, str):
            url = urljoin(base_iri or active_context.base_iri or "", entry)
            if url in _remote_stack:
                raise JsonLdError("recursive context inclusion", url)
            if len(_remote_stack) >= 64:
                raise JsonLdError("context overflow", url)
            sub = _load_context(url, document_loader)
            merged = process_context(
                ActiveContext(cur_base, cur_vocab, cur_lang, terms, direction, document_base, previous),
                sub,
                override_protected=override_protected,
                document_loader=document_loader,
                _remote_stack=(*_remote_stack, url),
                _validate_scoped=_validate_scoped,
                _propagate=_propagate,
            )
            cur_base = merged.base_iri
            cur_vocab = merged.vocab
            cur_lang = merged.language
            direction = merged.direction
            previous = merged.previous
            terms = dict(merged.terms)
            continue
        if not isinstance(entry, Mapping):
            raise JsonLdError("invalid local context", repr(entry))

        if "@version" in entry and entry["@version"] != 1.1:
            raise JsonLdError("invalid @version value", repr(entry["@version"]))
        if "@import" in entry:
            link = entry["@import"]
            if not isinstance(link, str):
                raise JsonLdError("invalid @import value", repr(link))
            imported = _load_context(urljoin(base_iri or active_context.base_iri or "", link), document_loader)
            if not isinstance(imported, Mapping):
                raise JsonLdError("invalid remote context", link)
            if "@import" in imported:
                raise JsonLdError("invalid context entry", link)
            # Local overrides participate in the same dependency graph as imported terms.
            entry = {**imported, **entry}
        if "@propagate" in entry and not isinstance(entry["@propagate"], bool):
            raise JsonLdError("invalid @propagate value")
        block_protected = bool(entry.get("@protected", False))
        if "@base" in entry and not _remote_stack:
            bval = entry["@base"]
            if bval is None:
                cur_base = None
            elif isinstance(bval, str):
                cur_base = _resolve_iri(cur_base, bval) if cur_base is not None else bval
            else:
                raise JsonLdError("invalid base IRI", repr(bval))
        if "@vocab" in entry:
            vval = entry["@vocab"]
            if vval is None:
                cur_vocab = None
            elif isinstance(vval, str):
                snapshot = ActiveContext(base_iri=cur_base, vocab=cur_vocab, language=cur_lang, terms=terms)
                cur_vocab = expand_iri(snapshot, vval, vocab=True, document_relative=True)
            else:
                raise JsonLdError("invalid vocab mapping", repr(vval))
        if "@direction" in entry:
            direction = entry["@direction"]
            if direction not in (None, "ltr", "rtl"):
                raise JsonLdError("invalid base direction", repr(direction))
        if "@language" in entry:
            lval = entry["@language"]
            if lval is None:
                cur_lang = None
            elif isinstance(lval, str):
                cur_lang = lval.lower()
            else:
                raise JsonLdError("invalid default language", repr(lval))

        # Create Term Definition with dependency resolution so prefix order is irrelevant.
        defined: dict[str, bool] = {}
        entry_map = {str(key): val for key, val in entry.items()}
        for key in entry_map:
            if key == "@type":
                spec = entry_map[key]
                if (
                    not isinstance(spec, Mapping)
                    or not spec
                    or set(spec) - {"@container", "@protected"}
                    or spec.get("@container", "@set") != "@set"
                ):
                    raise JsonLdError("keyword redefinition", key)
                _insert_term(
                    terms,
                    key,
                    TermDefinition(
                        iri=key,
                        containers=("@set",) if "@container" in spec else (),
                        protected=spec.get("@protected", block_protected),
                    ),
                    override_protected=override_protected,
                )
            elif key in _KEYWORDS:
                if key not in {
                    "@base",
                    "@direction",
                    "@import",
                    "@language",
                    "@propagate",
                    "@protected",
                    "@version",
                    "@vocab",
                }:
                    raise JsonLdError("keyword redefinition", key)
            else:
                _create_term_definition(
                    key,
                    entry=entry_map,
                    terms=terms,
                    defined=defined,
                    cur_base=cur_base,
                    cur_vocab=cur_vocab,
                    cur_lang=cur_lang,
                    block_protected=block_protected,
                    override_protected=override_protected,
                )

        # Validate references against the completed local term table, even when unused.
        snapshot = ActiveContext(base_iri=cur_base, vocab=cur_vocab, language=cur_lang, terms=terms)
        for key, spec in entry_map.items():
            if not isinstance(spec, Mapping) or key not in terms:
                continue
            if "@index" in spec:
                index_key = spec["@index"]
                index_iri = expand_iri(snapshot, index_key, vocab=True) if isinstance(index_key, str) else None
                if "@index" not in terms[key].containers or not index_iri or not _is_absolute_iri(index_iri):
                    raise JsonLdError("invalid term definition", key)
            if _validate_scoped and "@context" in spec:
                try:
                    process_context(
                        snapshot,
                        spec["@context"],
                        override_protected=True,
                        document_loader=document_loader,
                        _validate_scoped=False,
                    )
                except JsonLdError as exc:
                    raise JsonLdError("invalid scoped context", key) from exc

    return ActiveContext(cur_base, cur_vocab, cur_lang, terms, direction, document_base, previous)


def _expand_value(active_context: ActiveContext, active_property: str | None, value: Any) -> Any:
    term_def = active_context.terms.get(active_property) if active_property is not None else None
    type_mapping = term_def.type_mapping if term_def is not None else None
    if type_mapping == "@id" and isinstance(value, str):
        expanded = expand_iri(active_context, value, vocab=False, document_relative=True)
        return {"@id": expanded} if expanded is not None else None
    if type_mapping == "@vocab" and isinstance(value, str):
        expanded = expand_iri(active_context, value, vocab=True, document_relative=True)
        return {"@id": expanded} if expanded is not None else None
    result: dict[str, Any] = {"@value": value}
    if type_mapping is not None and type_mapping not in {"@id", "@vocab", "@none"}:
        result["@type"] = type_mapping
    elif isinstance(value, str):
        lang = term_def.language if (term_def is not None and term_def.has_language) else active_context.language
        if lang is not None:
            result["@language"] = lang
        direction = term_def.direction if term_def and term_def.has_direction else active_context.direction
        if direction:
            result["@direction"] = direction
    return result


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _value_object(ctx: ActiveContext, element: dict[str, Any]) -> dict[str, Any] | None:
    # Apply expansion steps 13.3–13.4 before validating the value-object shape.
    # Building a dict directly loses colliding literal/alias keywords.
    fields: dict[str, Any] = {}
    multiple_types = False
    type_shapes_valid = True
    for key, raw in element.items():
        if key == "@context":
            continue
        prop = expand_iri(ctx, key, vocab=True)
        if prop is None or (prop not in _KEYWORDS and ":" not in prop):
            continue
        if prop == "@type":
            type_shapes_valid = type_shapes_valid and (
                isinstance(raw, str) or (isinstance(raw, list) and all(isinstance(t, str) for t in raw))
            )
        if prop in fields and prop in _KEYWORDS:
            if prop == "@type":
                # Expansion merges duplicate @type entries into an array.
                # Only the fact of the merge matters for value validation.
                multiple_types = True
            elif prop != "@included":
                raise JsonLdError("colliding keywords", prop)
        fields[prop] = raw
    if "@language" in fields and not isinstance(fields["@language"], str):
        raise JsonLdError("invalid language-tagged string")
    if "@direction" in fields and fields["@direction"] not in ("ltr", "rtl"):
        raise JsonLdError("invalid base direction")
    if fields.keys() - {"@value", "@language", "@type", "@index", "@direction"} or (
        "@type" in fields and ("@language" in fields or "@direction" in fields)
    ):
        raise JsonLdError("invalid value object")
    value = fields["@value"]
    result: dict[str, Any] = {"@value": value}
    if "@index" in fields:
        if not isinstance(fields["@index"], str):
            raise JsonLdError("invalid @index value")
        result["@index"] = fields["@index"]
    if multiple_types:
        if not type_shapes_valid:
            raise JsonLdError("invalid type value")
        if value is None:
            return None
        raise JsonLdError("invalid typed value")
    if "@type" in fields:
        dtype = fields["@type"]
        if not isinstance(dtype, str):
            raise JsonLdError("invalid typed value", repr(dtype))
        expanded = expand_iri(ctx, dtype, vocab=True, document_relative=True)
        if expanded is None or (expanded != "@json" and not _is_absolute_iri(expanded)):
            raise JsonLdError("invalid typed value", dtype)
        result["@type"] = expanded
        if expanded == "@json":
            return result
    if value is None:
        return None
    if isinstance(value, (list, dict)):
        raise JsonLdError("invalid value object value", repr(value))
    if "@language" in fields:
        if not isinstance(value, str):
            raise JsonLdError("invalid language-tagged value")
        result["@language"] = fields["@language"].lower()
    if "@direction" in fields:
        result["@direction"] = fields["@direction"]
    return result


def _property_context(ctx: ActiveContext, term: TermDefinition | None, loader: DocumentLoader | None) -> ActiveContext:
    if term is None or term.local_context is None:
        return ctx
    return process_context(ctx, term.local_context, override_protected=True, document_loader=loader)


def _expand_element(
    active_context: ActiveContext,
    active_property: str | None,
    element: Any,
    *,
    document_loader: DocumentLoader | None,
    from_map: bool = False,
) -> Any:
    if element is None:
        return None
    term = active_context.terms.get(active_property) if active_property is not None else None
    free = active_property in (None, "@graph")
    if not isinstance(element, (dict, list)):
        if free:
            return None
        return _expand_value(_property_context(active_context, term, document_loader), active_property, element)
    if isinstance(element, list):
        out: list[Any] = []
        for item in element:
            expanded = _expand_element(
                active_context, active_property, item, document_loader=document_loader, from_map=from_map
            )
            if expanded is None:
                continue
            if isinstance(expanded, list) and term and "@list" in term.containers:
                expanded = {"@list": expanded}
            out.extend(_as_list(expanded))
        return out

    # Non-propagating scopes still apply to references, values and map entries.
    ctx = active_context
    if ctx.previous is not None and not from_map:
        keys = [expand_iri(ctx, k, vocab=True) for k in element]
        if "@value" not in keys and keys != ["@id"]:
            ctx = ctx.previous
    ctx = _property_context(ctx, term, document_loader)
    if "@context" in element:
        ctx = process_context(ctx, element["@context"], document_loader=document_loader)
    if active_property == "@reverse" and any(
        k != "@context" and expand_iri(ctx, k, vocab=True) in _KEYWORDS for k in element
    ):
        raise JsonLdError("invalid reverse property map")
    if any(expand_iri(ctx, k, vocab=True) == "@value" for k in element):
        obj = _value_object(ctx, element)
        return None if free else obj

    type_ctx = ctx
    for key in sorted(k for k in element if expand_iri(ctx, k, vocab=True) == "@type"):
        for t in sorted(t for t in _as_list(element[key]) if isinstance(t, str)):
            if t in ctx.terms and ctx.terms[t].local_context is not None:
                type_ctx = process_context(
                    type_ctx, ctx.terms[t].local_context, document_loader=document_loader, _propagate=False
                )

    result: dict[str, Any] = {}

    def collect(scope: ActiveContext, fields: Mapping[str, Any]) -> None:
        nests = []
        for key, value in fields.items():
            if key == "@context":
                continue
            prop = expand_iri(scope, key, vocab=True)
            if prop == "@nest":
                nests.append((key, value))
                continue
            _expand_property_into(
                result, scope, ctx, key, value, active_property=active_property, document_loader=document_loader
            )
        for name, raw in nests:
            nested = _property_context(scope, scope.terms.get(name), document_loader)
            for child in _as_list(raw):
                if not isinstance(child, Mapping) or any(expand_iri(nested, k, vocab=True) == "@value" for k in child):
                    raise JsonLdError("invalid @nest value", name)
                collect(nested, child)

    collect(type_ctx, element)
    if "@list" in result or "@set" in result:
        if len(result.keys() - {"@index"}) != 1:
            raise JsonLdError("invalid set or list object")
        if "@set" in result:
            return result["@set"]
    if free and (not result or "@list" in result or result.keys() == {"@id"}):
        return None
    if result.keys() == {"@language"}:
        return None
    return result


def _append_reverse(result: dict[str, Any], prop: str, values: Any) -> None:
    if values is None:
        return
    if any("@value" in v or "@list" in v for v in _as_list(values)):
        raise JsonLdError("invalid reverse property value")
    _append_prop(result.setdefault("@reverse", {}), prop, values)


def _append_prop(target: dict[str, Any], prop: str, val: Any) -> None:
    if val is None:
        return
    bucket = target.setdefault(prop, [])
    if isinstance(val, list):
        bucket.extend(val)
    else:
        bucket.append(val)


def _expand_property_into(
    result: dict[str, Any],
    type_ctx: ActiveContext,
    local_ctx: ActiveContext,
    key: str,
    value: Any,
    *,
    active_property: str | None = None,
    document_loader: DocumentLoader | None,
) -> None:
    if key not in _KEYWORDS:
        aliased = expand_iri(type_ctx, key, vocab=True, document_relative=False)
        if aliased in _KEYWORDS:
            key = aliased
    if key == "@id":
        if not isinstance(value, str):
            raise JsonLdError("invalid @id value", repr(value))
        expanded_id = expand_iri(type_ctx, value, vocab=False, document_relative=True)
        if "@id" in result:
            raise JsonLdError("colliding keywords", key)
        result["@id"] = expanded_id
        return
    if key == "@type":
        types: list[str] = []
        for t in _as_list(value):
            if not isinstance(t, str):
                raise JsonLdError("invalid type value", repr(t))
            exp_t = expand_iri(local_ctx, t, vocab=True, document_relative=True)
            if exp_t is not None:
                types.append(exp_t)
        if types:
            result.setdefault("@type", []).extend(types)
        return
    if key == "@index":
        if not isinstance(value, str):
            raise JsonLdError("invalid @index value")
        result[key] = value
        return
    if key in ("@direction", "@language"):
        if key == "@language" and not isinstance(value, str):
            raise JsonLdError("invalid language-tagged string")
        if key == "@direction" and value not in ("ltr", "rtl"):
            raise JsonLdError("invalid base direction")
        result[key] = value.lower()
        return
    if key == "@list":
        if active_property is not None and active_property != "@graph":
            result["@list"] = _expand_element(
                type_ctx, active_property, _as_list(value), document_loader=document_loader
            )
        return
    if key == "@set":
        result["@set"] = _expand_element(type_ctx, active_property, value, document_loader=document_loader)
        return
    if key == "@graph":
        expanded_graph = _expand_element(type_ctx, "@graph", value, document_loader=document_loader)
        result["@graph"] = _as_list(expanded_graph) if expanded_graph is not None else []
        return
    if key == "@included":
        inc = _expand_element(type_ctx, "@included", _as_list(value), document_loader=document_loader)
        if any("@value" in item or "@list" in item for item in inc):
            raise JsonLdError("invalid @included value")
        result.setdefault("@included", []).extend(inc)
        return
    if key == "@reverse":
        if not isinstance(value, Mapping):
            raise JsonLdError("invalid @reverse value", repr(value))
        reverse = _expand_element(type_ctx, "@reverse", value, document_loader=document_loader)
        for prop, values in reverse.items():
            if prop == "@reverse":
                for forward, items in values.items():
                    _append_prop(result, forward, items)
            else:
                _append_reverse(result, prop, values)
        return

    term_def = type_ctx.terms.get(key)
    expanded_prop = expand_iri(type_ctx, key, vocab=True, document_relative=False)
    if expanded_prop is None or ":" not in expanded_prop:
        return

    # Keys inside a JSON literal (including @context) are data.
    if term_def is not None and term_def.type_mapping == "@json":
        _append_prop(result, expanded_prop, {"@value": value, "@type": "@json"})
        return

    containers = term_def.containers if term_def else ()
    expanded_val: Any
    if "@language" in containers and isinstance(value, Mapping):
        expanded_val = []
        direction = term_def.direction if term_def and term_def.has_direction else type_ctx.direction
        for lang_key, values in value.items():
            for item in _as_list(values):
                if item is None:
                    continue
                if not isinstance(item, str):
                    raise JsonLdError("invalid language map value", repr(item))
                entry: dict[str, Any] = {"@value": item}
                if expand_iri(type_ctx, lang_key, vocab=True) != "@none":
                    entry["@language"] = lang_key.lower()
                if direction:
                    entry["@direction"] = direction
                expanded_val.append(entry)
    elif term_def and isinstance(value, Mapping) and any(c in containers for c in ("@index", "@id", "@type")):
        expanded_val = _expand_map(type_ctx, key, term_def, value, document_loader)
    else:
        expanded_val = _expand_element(type_ctx, key, value, document_loader=document_loader)
    if expanded_val is None:
        return
    if "@list" in containers and not (isinstance(expanded_val, dict) and "@list" in expanded_val):
        expanded_val = {"@list": _as_list(expanded_val)}
    if "@graph" in containers and "@id" not in containers and "@index" not in containers:
        expanded_val = [{"@graph": [item]} for item in _as_list(expanded_val)]
    if term_def and term_def.reverse:
        _append_reverse(result, expanded_prop, expanded_val)
    else:
        _append_prop(result, expanded_prop, expanded_val)


def _expand_map(
    ctx: ActiveContext, key: str, term: TermDefinition, values: Mapping[str, Any], loader: DocumentLoader | None
) -> list[dict[str, Any]]:
    out = []
    containers = term.containers
    for index, raw in values.items():
        scope = ctx
        if "@id" in containers or "@type" in containers:
            scope = ctx.previous or ctx
        if "@type" in containers:
            scoped = scope.terms.get(index)
            if scoped and scoped.local_context is not None:
                scope = process_context(scope, scoped.local_context, document_loader=loader, _propagate=False)
        items = _expand_element(scope, key, _as_list(raw), document_loader=loader, from_map=True)
        expanded_index = expand_iri(ctx, index, vocab=True, document_relative=True)
        for item in items:
            if "@graph" in containers and not ("@graph" in item and item.keys() <= {"@graph", "@id", "@index"}):
                item = {"@graph": [item]}
            if expanded_index != "@none":
                if "@index" in containers:
                    if term.index is None:
                        item.setdefault("@index", index)
                    else:
                        if "@value" in item:
                            raise JsonLdError("invalid value object")
                        prop = expand_iri(ctx, term.index, vocab=True)
                        item.setdefault(prop, []).insert(0, _expand_value(ctx, term.index, index))
                elif "@id" in containers:
                    item.setdefault("@id", expand_iri(ctx, index, document_relative=True))
                elif "@type" in containers and expanded_index is not None:
                    if "@value" in item:
                        raise JsonLdError("invalid type mapping", key)
                    item.setdefault("@type", []).insert(0, expanded_index)
            out.append(item)
    return out


def expand(
    document: Any,
    *,
    expand_context: Any = None,
    base: str | None = None,
    document_loader: DocumentLoader | None = None,
) -> list[dict[str, Any]]:
    """W3C JSON-LD 1.1 Expansion Algorithm (§5.1). Idempotent on expanded documents."""
    parsed = json.loads(document) if isinstance(document, str) else document
    ctx = ActiveContext(base_iri=base, document_base=base)
    if expand_context is not None:
        ctx = process_context(ctx, expand_context, base_iri=base, document_loader=document_loader)
    expanded = _expand_element(ctx, None, parsed, document_loader=document_loader)
    if expanded is None:
        return []
    if isinstance(expanded, dict):
        if len(expanded) == 1 and "@graph" in expanded:
            return [item for item in _as_list(expanded["@graph"]) if isinstance(item, dict)]
        return [expanded]
    return [item for item in expanded if isinstance(item, dict)]


def compact_iri(active_context: ActiveContext, iri: str, *, vocab: bool = False) -> str:
    """W3C JSON-LD 1.1 IRI Compaction (§6.2)."""
    if iri in _KEYWORDS or iri.startswith("_:"):
        return iri
    if vocab:
        exact_matches = [term for term, defn in active_context.terms.items() if defn.iri == iri and not defn.reverse]
        if exact_matches:
            exact_matches.sort(key=lambda t: (len(t), t))
            return exact_matches[0]
        if active_context.vocab is not None and iri.startswith(active_context.vocab):
            suffix = iri[len(active_context.vocab) :]
            if suffix and suffix not in active_context.terms and suffix not in _KEYWORDS:
                return suffix
    candidates: list[str] = []
    for term, defn in active_context.terms.items():
        if defn.prefix and defn.iri is not None and iri.startswith(defn.iri) and len(iri) > len(defn.iri):
            suffix = iri[len(defn.iri) :]
            if not suffix.startswith("//"):
                candidates.append(f"{term}:{suffix}")
    if candidates:
        candidates.sort(key=lambda c: (len(c), c))
        return candidates[0]
    if not vocab and active_context.base_iri is not None and iri.startswith(active_context.base_iri):
        rel = iri[len(active_context.base_iri) :]
        if rel and ":" not in rel:
            return rel
    return iri


def _compact_element(
    active_context: ActiveContext,
    active_property: str | None,
    element: Any,
    *,
    compact_arrays: bool,
) -> Any:
    if isinstance(element, list):
        term_def = active_context.terms.get(active_property) if active_property is not None else None
        if (
            term_def is not None
            and "@language" in term_def.containers
            and element
            and all(isinstance(item, Mapping) and "@value" in item for item in element)
        ):
            lang_map: dict[str, Any] = {}
            for item in element:
                lang_key = str(item["@language"]).lower() if item.get("@language") else "@none"
                compacted_item = item["@value"]
                existing = lang_map.get(lang_key)
                if existing is None:
                    lang_map[lang_key] = [compacted_item] if not compact_arrays else compacted_item
                elif isinstance(existing, list):
                    existing.append(compacted_item)
                else:
                    lang_map[lang_key] = [existing, compacted_item]
            return lang_map
        compacted = [
            _compact_element(active_context, active_property, item, compact_arrays=compact_arrays) for item in element
        ]
        force_set = term_def is not None and "@set" in term_def.containers
        if compact_arrays and len(compacted) == 1 and not force_set and active_property != "@graph":
            return compacted[0]
        return compacted
    if not isinstance(element, Mapping):
        return element

    term_def = active_context.terms.get(active_property) if active_property is not None else None
    type_mapping = term_def.type_mapping if term_def is not None else None

    if "@value" in element:
        val = element["@value"]
        et = element.get("@type")
        el = element.get("@language")
        if et is None and el is None:
            return val
        if et is not None and et == type_mapping:
            return val
        if el is not None:
            default_lang = (
                term_def.language if (term_def is not None and term_def.has_language) else active_context.language
            )
            if el == default_lang:
                return val
        out_val: dict[str, Any] = {"@value": val}
        if et is not None:
            out_val["@type"] = compact_iri(active_context, str(et), vocab=True)
        if el is not None:
            out_val["@language"] = el
        return out_val

    if "@list" in element:
        items = [
            _compact_element(active_context, active_property, it, compact_arrays=compact_arrays)
            for it in _as_list(element["@list"])
        ]
        if term_def is not None and "@list" in term_def.containers:
            return items
        return {"@list": items}

    if len(element) == 1 and "@id" in element and isinstance(element["@id"], str):
        if type_mapping == "@id":
            return compact_iri(active_context, element["@id"], vocab=False)
        if type_mapping == "@vocab":
            return compact_iri(active_context, element["@id"], vocab=True)
        return {"@id": compact_iri(active_context, element["@id"], vocab=False)}

    out: dict[str, Any] = {}
    for key, val in element.items():
        if key == "@id" and isinstance(val, str):
            out["@id"] = compact_iri(active_context, val, vocab=False)
        elif key == "@type":
            types = [compact_iri(active_context, str(t), vocab=True) for t in _as_list(val)]
            out["@type"] = types[0] if (compact_arrays and len(types) == 1) else types
        elif key == "@graph":
            out["@graph"] = _compact_element(active_context, "@graph", val, compact_arrays=compact_arrays)
        elif key == "@included":
            out["@included"] = _compact_element(active_context, "@included", val, compact_arrays=compact_arrays)
        elif key == "@reverse" and isinstance(val, Mapping):
            rev_out: dict[str, Any] = {}
            for rk, rv in val.items():
                rev_terms = [t for t, d in active_context.terms.items() if d.reverse and d.iri == rk]
                if rev_terms:
                    rev_terms.sort(key=lambda t: (len(t), t))
                    out[rev_terms[0]] = _compact_element(
                        active_context, rev_terms[0], rv, compact_arrays=compact_arrays
                    )
                else:
                    ck = compact_iri(active_context, rk, vocab=True)
                    rev_out[ck] = _compact_element(active_context, ck, rv, compact_arrays=compact_arrays)
            if rev_out:
                out["@reverse"] = rev_out
        else:
            ck = compact_iri(active_context, key, vocab=True)
            out[ck] = _compact_element(active_context, ck, val, compact_arrays=compact_arrays)
    return out


def compact(
    document: Any,
    context: Any,
    *,
    base: str | None = None,
    compact_arrays: bool = True,
    document_loader: DocumentLoader | None = None,
) -> dict[str, Any]:
    """W3C JSON-LD 1.1 Compaction Algorithm (§6.1)."""
    expanded = expand(document, base=base, document_loader=document_loader)
    ctx_payload = (
        context.get("@context", context) if isinstance(context, Mapping) and "@context" in context else context
    )
    active = process_context(ActiveContext(base_iri=base), ctx_payload, base_iri=base, document_loader=document_loader)
    compacted = _compact_element(active, None, expanded, compact_arrays=compact_arrays)
    if isinstance(compacted, list):
        if not compacted:
            result: dict[str, Any] = {}
        elif len(compacted) == 1 and isinstance(compacted[0], dict):
            result = dict(compacted[0])
        else:
            result = {"@graph": compacted}
    elif isinstance(compacted, dict):
        result = dict(compacted)
    else:
        result = {}
    if ctx_payload is not None:
        return {"@context": ctx_payload, **result}
    return result


class _BNodeIssuer:
    def __init__(self, prefix: str = "_:b") -> None:
        self._prefix = prefix
        self._seq = 0
        self._map: dict[str, str] = {}

    def issue(self, identifier: str | None = None) -> str:
        if identifier is not None and identifier in self._map:
            return self._map[identifier]
        self._seq += 1
        issued = f"{self._prefix}{self._seq}"
        if identifier is not None:
            self._map[identifier] = issued
        return issued


def _generate_node_map(
    element: Any,
    node_map: dict[str, dict[str, dict[str, Any]]],
    *,
    active_graph: str,
    issuer: _BNodeIssuer,
) -> Any:
    if isinstance(element, list):
        return [_generate_node_map(item, node_map, active_graph=active_graph, issuer=issuer) for item in element]
    if not isinstance(element, Mapping):
        return element
    if "@value" in element:
        return dict(element)
    if "@list" in element:
        return {
            "@list": [
                _generate_node_map(item, node_map, active_graph=active_graph, issuer=issuer)
                for item in _as_list(element["@list"])
            ]
        }

    raw_id = element.get("@id")
    if isinstance(raw_id, str):
        node_id = issuer.issue(raw_id) if raw_id.startswith("_:") else raw_id
    else:
        node_id = issuer.issue()

    graph_map = node_map.setdefault(active_graph, {})
    node = graph_map.setdefault(node_id, {"@id": node_id})

    if "@type" in element:
        existing_types: list[str] = node.setdefault("@type", [])
        for t in _as_list(element["@type"]):
            ts = issuer.issue(str(t)) if str(t).startswith("_:") else str(t)
            if ts not in existing_types:
                existing_types.append(ts)

    if "@included" in element:
        _generate_node_map(element["@included"], node_map, active_graph=active_graph, issuer=issuer)

    if "@graph" in element:
        _generate_node_map(element["@graph"], node_map, active_graph=node_id, issuer=issuer)

    if "@reverse" in element and isinstance(element["@reverse"], Mapping):
        for prop, vals in element["@reverse"].items():
            for item in _as_list(vals):
                ref = _generate_node_map(item, node_map, active_graph=active_graph, issuer=issuer)
                if isinstance(ref, dict) and "@id" in ref:
                    rev_node = graph_map.setdefault(ref["@id"], {"@id": ref["@id"]})
                    bucket: list[Any] = rev_node.setdefault(prop, [])
                    ref_self = {"@id": node_id}
                    if ref_self not in bucket:
                        bucket.append(ref_self)

    for prop, vals in element.items():
        if prop in {"@id", "@type", "@graph", "@included", "@reverse"}:
            continue
        bucket = node.setdefault(prop, [])
        for item in _as_list(vals):
            mapped = _generate_node_map(item, node_map, active_graph=active_graph, issuer=issuer)
            # JSON booleans differ from numbers even though Python equates True and 1.
            if not any(
                mapped == prev
                and (
                    not isinstance(mapped, dict)
                    or isinstance(mapped.get("@value"), bool) == isinstance(prev.get("@value"), bool)
                )
                for prev in bucket
            ):
                bucket.append(mapped)

    return {"@id": node_id}


def flatten(
    document: Any,
    context: Any = None,
    *,
    base: str | None = None,
    document_loader: DocumentLoader | None = None,
) -> list[dict[str, Any]] | dict[str, Any]:
    """W3C JSON-LD 1.1 Flattening Algorithm (§7.1)."""
    expanded = expand(document, base=base, document_loader=document_loader)
    node_map: dict[str, dict[str, dict[str, Any]]] = {"@default": {}}
    issuer = _BNodeIssuer()
    _generate_node_map(expanded, node_map, active_graph="@default", issuer=issuer)

    default_graph = node_map["@default"]
    for graph_name, graph_nodes in sorted(node_map.items()):
        if graph_name == "@default":
            continue
        entry = default_graph.setdefault(graph_name, {"@id": graph_name})
        entry["@graph"] = [node for _, node in sorted(graph_nodes.items()) if not (len(node) == 1 and "@id" in node)]

    flattened = [node for _, node in sorted(default_graph.items()) if not (len(node) == 1 and "@id" in node)]
    if context is not None:
        return compact(flattened, context, base=base, document_loader=document_loader)
    return flattened


def _quads_table(quads: Sequence[tuple[str, str, str, str]]) -> pa.Table:
    return pa.table(
        {
            "subject": pa.array([q[0] for q in quads], type=pa.string()),
            "predicate": pa.array([q[1] for q in quads], type=pa.string()),
            "object": pa.array([q[2] for q in quads], type=pa.string()),
            "graph": pa.array([q[3] for q in quads], type=pa.string()),
        }
    )


def _emit_list_quads(
    items: Sequence[Any],
    graph_name: str,
    issuer: _BNodeIssuer,
    quads: list[tuple[str, str, str, str]],
) -> str:
    if not items:
        return RDF_NIL
    head = issuer.issue()
    cur = head
    for idx, item in enumerate(items):
        obj = _object_to_rdf(item, graph_name, issuer, quads)
        if obj is not None:
            quads.append((cur, RDF_FIRST, obj, graph_name))
        if idx + 1 < len(items):
            nxt = issuer.issue()
            quads.append((cur, RDF_REST, nxt, graph_name))
            cur = nxt
        else:
            quads.append((cur, RDF_REST, RDF_NIL, graph_name))
    return head


def _escape_rdf_literal(lexical: str) -> str:
    return (
        lexical.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    )


def _unescape_rdf_literal(lexical: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(lexical):
        ch = lexical[i]
        if ch != "\\" or i + 1 >= len(lexical):
            out.append(ch)
            i += 1
            continue
        nxt = lexical[i + 1]
        mapping = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}
        out.append(mapping.get(nxt, nxt))
        i += 2
    return "".join(out)


def encode_rdf_literal(
    value: Any,
    *,
    language: str | None = None,
    datatype: str | None = None,
) -> str:
    """Serialize a JSON-LD value object as an N-Triples literal in the object column."""
    if isinstance(value, bool):
        lexical = "true" if value else "false"
    else:
        lexical = str(value)
    encoded = f'"{_escape_rdf_literal(lexical)}"'
    if language:
        return f"{encoded}@{language}"
    if datatype and datatype != f"{XSD_NS}string":
        return f"{encoded}^^<{datatype}>"
    return encoded


def parse_rdf_object(obj: str) -> dict[str, Any]:
    """Decode an RDF object column value into a JSON-LD node reference or value object."""
    if obj.startswith('"'):
        i = 1
        raw: list[str] = []
        while i < len(obj):
            ch = obj[i]
            if ch == "\\" and i + 1 < len(obj):
                raw.append(ch)
                raw.append(obj[i + 1])
                i += 2
                continue
            if ch == '"':
                rest = obj[i + 1 :]
                lexical = _unescape_rdf_literal("".join(raw))
                entry: dict[str, Any] = {"@value": lexical}
                if rest.startswith("@") and len(rest) > 1:
                    entry["@language"] = rest[1:].lower()
                    return entry
                if rest.startswith("^^"):
                    datatype = rest[2:]
                    if datatype.startswith("<") and datatype.endswith(">"):
                        datatype = datatype[1:-1]
                    if datatype:
                        entry["@type"] = datatype
                    return entry
                if rest == "":
                    return entry
                break
            raw.append(ch)
            i += 1
    if obj.startswith("_:") or _is_absolute_iri(obj):
        return {"@id": obj}
    return {"@value": obj}


def rdf_literal_lexical(obj: str) -> str:
    """Return the lexical form of an RDF object, stripping N-Triples literal syntax."""
    parsed = parse_rdf_object(obj)
    if "@value" in parsed:
        return str(parsed["@value"])
    return obj


def _object_to_rdf(
    item: Any,
    graph_name: str,
    issuer: _BNodeIssuer,
    quads: list[tuple[str, str, str, str]],
) -> str | None:
    if isinstance(item, Mapping):
        if "@list" in item:
            return _emit_list_quads(_as_list(item["@list"]), graph_name, issuer, quads)
        if "@value" in item:
            val = item["@value"]
            if item.get("@type") == "@json":
                lexical = json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                return encode_rdf_literal(lexical, datatype=f"{RDF_NS}JSON")
            if val is None:
                return None
            language = item.get("@language")
            datatype = item.get("@type")
            if isinstance(datatype, list) and len(datatype) == 1:
                datatype = datatype[0]
            return encode_rdf_literal(
                val,
                language=str(language) if isinstance(language, str) else None,
                datatype=str(datatype) if isinstance(datatype, str) else None,
            )
        if "@id" in item and isinstance(item["@id"], str):
            return item["@id"]
    return None


def to_rdf(
    document: Any,
    *,
    base: str | None = None,
    expand_context: Any = None,
    document_loader: DocumentLoader | None = None,
    use_native: bool = False,
) -> pa.Table:
    """W3C JSON-LD 1.1 Deserialize to RDF Quads (§9.1) as an Arrow table ``(subject, predicate, object, graph)``."""
    if use_native and base is None and expand_context is None and document_loader is None:
        from .native_graph import parse_tbox_native

        text = document if isinstance(document, str) else json.dumps(document)
        parsed = parse_tbox_native(text, fmt="jsonld")
        if parsed is not None:
            return parsed

    expanded = expand(document, expand_context=expand_context, base=base, document_loader=document_loader)
    node_map: dict[str, dict[str, dict[str, Any]]] = {"@default": {}}
    issuer = _BNodeIssuer()
    _generate_node_map(expanded, node_map, active_graph="@default", issuer=issuer)

    quads: list[tuple[str, str, str, str]] = []
    for graph_name, graph_nodes in node_map.items():
        g_col = "" if graph_name == "@default" else graph_name
        for subject, node in graph_nodes.items():
            for t in _as_list(node.get("@type", [])):
                quads.append((subject, RDF_TYPE, str(t), g_col))
            for prop, vals in node.items():
                if prop in {"@id", "@type", "@graph", "@included", "@reverse"}:
                    continue
                for val in _as_list(vals):
                    obj = _object_to_rdf(val, g_col, issuer, quads)
                    if obj is not None:
                        quads.append((subject, prop, obj, g_col))
    # Dropping @index (or direction) can collapse distinct expanded values
    # onto the same RDF quad. Deduplicate after list cells have identifiers.
    return _quads_table(list(dict.fromkeys(quads)))


def from_rdf(
    quads: pa.Table | Sequence[tuple[str, str, str, str]],
    *,
    use_native_types: bool = False,
) -> list[dict[str, Any]]:
    """W3C JSON-LD 1.1 Serialize RDF Quads to Expanded JSON-LD (§9.2)."""
    if isinstance(quads, pa.Table):
        rows: list[tuple[str, str, str, str]] = list(
            zip(
                quads.column("subject").to_pylist(),
                quads.column("predicate").to_pylist(),
                quads.column("object").to_pylist(),
                quads.column("graph").to_pylist(),
                strict=True,
            )
        )
    else:
        rows = list(quads)

    graphs: dict[str, dict[str, dict[str, Any]]] = {}
    for subj, pred, obj, graph in rows:
        gkey = "@default" if not graph else str(graph)
        gmap = graphs.setdefault(gkey, {})
        node = gmap.setdefault(str(subj), {"@id": str(subj)})
        if pred == RDF_TYPE:
            types: list[str] = node.setdefault("@type", [])
            if str(obj) not in types:
                types.append(str(obj))
        else:
            vals: list[dict[str, Any]] = node.setdefault(str(pred), [])
            obj_s = str(obj)
            parsed_obj = parse_rdf_object(obj_s)
            if "@id" in parsed_obj:
                entry = parsed_obj
            else:
                parsed_val: Any = parsed_obj.get("@value", obj_s)
                if use_native_types and isinstance(parsed_val, str):
                    if parsed_val == "true":
                        parsed_val = True
                    elif parsed_val == "false":
                        parsed_val = False
                    else:
                        try:
                            parsed_val = int(parsed_val)
                        except ValueError:
                            try:
                                parsed_val = float(parsed_val)
                            except ValueError:
                                pass
                entry = {"@value": parsed_val}
                if "@language" in parsed_obj:
                    entry["@language"] = parsed_obj["@language"]
                if "@type" in parsed_obj:
                    entry["@type"] = parsed_obj["@type"]
            if entry not in vals:
                vals.append(entry)

    default_nodes = graphs.get("@default", {})
    for gname, gnodes in sorted(graphs.items()):
        if gname == "@default":
            continue
        gentry = default_nodes.setdefault(gname, {"@id": gname})
        gentry["@graph"] = [gnodes[nid] for nid in sorted(gnodes)]
    return [default_nodes[nid] for nid in sorted(default_nodes)]
