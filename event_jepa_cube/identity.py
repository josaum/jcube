"""Versioned external identity primitives shared by materialization and training."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

IDENTITY_VERSION = "external-sha256-v1"

_URN_PREFIX = "urn:jcube:entity:v1:"
_LEGACY_ID_CD_RE = re.compile(r"^(?:(?P<scope>[^/]+)/)?ID_CD_(?P<etype>[A-Za-z0-9]+)_(?P<eid>.+)$")
_COLON_RE = re.compile(r"^(?:(?P<scope>[^:]+)/)?(?P<etype>[A-Za-z][A-Za-z0-9_.-]*):(?P<eid>.+)$")
_ID_PREFIX_RE = re.compile(r"^(?:(?P<scope>[^/]+)/)?ID_(?P<etype>[A-Za-z0-9]+)_(?P<eid>.+)$", re.IGNORECASE)
_UNDERSCORE_RE = re.compile(r"^(?:(?P<scope>[^/]+)/)?(?P<etype>[A-Za-z][A-Za-z0-9]*)_(?P<eid>.+)$")


@dataclass(frozen=True)
class ParsedNodeId:
    """Domain-agnostic structured decomposition of a graph node identifier."""

    raw: str
    entity_type: str | None
    entity_id: str | None
    scope: str | None = None
    schema: str | None = None
    table: str | None = None
    columns: tuple[str, ...] = ()
    node_kind: str = "other"


def stable_node_key(node_id: str) -> int:
    """Return a stable signed-int64-safe key, independent of vocabulary position.

    Hash-codebook collisions remain intentional model compression. A collision
    of these 63-bit identity keys is checked separately when loading a graph.
    """
    digest = hashlib.sha256((IDENTITY_VERSION + "\0" + node_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def entity_scope(namespace: str, schema: str, table: str, columns: tuple[str, ...]) -> str:
    """Encode a source/table/key domain without delimiter collisions."""
    return (
        _URN_PREFIX
        + json.dumps([namespace, schema, table, list(columns)], ensure_ascii=False, separators=(",", ":"))
        + ":"
    )


def parse_node_id(node_id: str) -> ParsedNodeId:
    """Parse any JCube or external node identifier without domain hardcoding.

    Supports:
    1. Canonical JCube URNs: ``urn:jcube:entity:v1:["ns","schema","table",["id"]]:["42"]``
    2. Legacy scoped/unscoped ``[scope/]ID_CD_<TYPE>_<ID>``
    3. Colon-typed ``[scope/]<type>:<id>`` (e.g. ``acme/orders:1042``, ``sensor:t01``)
    4. Path-typed ``<scope>/<type>/<id>`` (3+ segments)
    5. Underscore-typed ``[scope/]ID_<TYPE>_<ID>`` or ``[scope/]<type>_<id>``
    6. Two-segment path ``<type>/<id>``
    """
    text = str(node_id)
    if not text:
        return ParsedNodeId(raw=text, entity_type=None, entity_id=None, node_kind="other")

    # 1. Canonical entity_scope URN
    if text.startswith(_URN_PREFIX):
        rest = text[len(_URN_PREFIX) :]
        decoder = json.JSONDecoder()
        try:
            meta, idx = decoder.raw_decode(rest)
            if isinstance(meta, list) and len(meta) == 4 and idx < len(rest) and rest[idx] == ":":
                ns = str(meta[0]) if meta[0] else None
                schema = str(meta[1]) if meta[1] else None
                table = str(meta[2]) if meta[2] else None
                cols = tuple(str(c) for c in (meta[3] or ()))
                val_part = rest[idx + 1 :]
                try:
                    vals = json.loads(val_part)
                    if isinstance(vals, list) and len(vals) == 1:
                        eid = str(vals[0])
                    else:
                        eid = val_part
                except json.JSONDecodeError:
                    eid = val_part
                etype = table.upper() if table else (cols[0].upper() if cols else None)
                return ParsedNodeId(
                    raw=text,
                    entity_type=etype,
                    entity_id=eid or None,
                    scope=ns,
                    schema=schema,
                    table=table,
                    columns=cols,
                    node_kind="entity",
                )
        except json.JSONDecodeError:
            pass

    # 2. Legacy [scope/]ID_CD_<TYPE>_<ID>
    m_cd = _LEGACY_ID_CD_RE.match(text)
    if m_cd:
        return ParsedNodeId(
            raw=text,
            entity_type=m_cd.group("etype").upper(),
            entity_id=m_cd.group("eid"),
            scope=m_cd.group("scope"),
            node_kind="instance",
        )

    # 3. Colon-typed [scope/]<type>:<id> (skip URLs like https:// or urn:)
    if "://" not in text and not text.lower().startswith("urn:"):
        m_colon = _COLON_RE.match(text)
        if m_colon:
            raw_etype = m_colon.group("etype")
            etype_clean = raw_etype.split(".")[-1].upper()
            return ParsedNodeId(
                raw=text,
                entity_type=etype_clean,
                entity_id=m_colon.group("eid"),
                scope=m_colon.group("scope"),
                table=raw_etype,
                node_kind="entity",
            )

    # 4. Three-segment path <scope>/<type>/<id>
    if text.count("/") >= 2 and "://" not in text:
        parts = text.split("/")
        if len(parts) >= 3 and parts[-2] and parts[-1]:
            scope = "/".join(parts[:-2]) or None
            return ParsedNodeId(
                raw=text,
                entity_type=parts[-2].upper(),
                entity_id=parts[-1],
                scope=scope,
                table=parts[-2],
                node_kind="entity",
            )

    # 5. Underscore-typed [scope/]ID_<TYPE>_<ID> or [scope/]<type>_<id>
    m_id = _ID_PREFIX_RE.match(text)
    if m_id:
        return ParsedNodeId(
            raw=text,
            entity_type=m_id.group("etype").upper(),
            entity_id=m_id.group("eid"),
            scope=m_id.group("scope"),
            node_kind="entity",
        )

    m_us = _UNDERSCORE_RE.match(text)
    if m_us:
        return ParsedNodeId(
            raw=text,
            entity_type=m_us.group("etype").upper(),
            entity_id=m_us.group("eid"),
            scope=m_us.group("scope"),
            node_kind="entity",
        )

    # 6. Two-segment path <type>/<id>
    if text.count("/") == 1 and "://" not in text:
        lhs, rhs = text.split("/", 1)
        if lhs and rhs:
            return ParsedNodeId(
                raw=text,
                entity_type=lhs.upper(),
                entity_id=rhs,
                scope=None,
                table=lhs,
                node_kind="entity",
            )

    return ParsedNodeId(raw=text, entity_type=None, entity_id=None, node_kind="other")


def extract_entity_type(node_id: str) -> str | None:
    """Return the normalized uppercase entity type for *node_id*, or ``None``."""
    return parse_node_id(node_id).entity_type


def matches_entity_type(node_id: str, entity_type: str) -> bool:
    """Return True if *node_id* belongs to *entity_type* across any ID convention."""
    target = entity_type.strip().upper()
    if not target:
        return True
    parsed = parse_node_id(node_id)
    if parsed.entity_type == target:
        return True
    if parsed.table:
        tbl_upper = parsed.table.upper()
        if tbl_upper == target or tbl_upper.split(".")[-1] == target:
            return True
    raw_upper = str(node_id).upper()
    if f"_CD_{target}_" in raw_upper or raw_upper.startswith(f"{target}:") or f"/{target}:" in raw_upper:
        return True
    return parsed.entity_type is None and f"_{target}_" in raw_upper
