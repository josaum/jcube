"""Versioned external identity primitives shared by materialization and training."""

from __future__ import annotations

import hashlib
import json

IDENTITY_VERSION = "external-sha256-v1"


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
        "urn:jcube:entity:v1:"
        + json.dumps([namespace, schema, table, list(columns)], ensure_ascii=False, separators=(",", ":"))
        + ":"
    )
