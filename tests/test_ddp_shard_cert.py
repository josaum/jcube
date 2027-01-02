"""Parity tests linking jcube's V6Trainer DDP sharding to JCubeCert (Lean 4.37.1, 0 axioms)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from event_jepa_cube.ddp_shard import (
    v6_balanced_shard_range,
    v6_ddp_shard_range,
    verify_ddp_partition,
)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
@pytest.mark.parametrize("total", [0, 1, 2, 3, 7, 8, 9, 100, 35_200_000])
def test_v6_ddp_partition_invariants(total: int, world_size: int) -> None:
    ranges = verify_ddp_partition(total, world_size, mode="tail")
    assert ranges == [v6_ddp_shard_range(total, world_size, r) for r in range(world_size)]

    if total < world_size:
        for r in range(world_size - 1):
            assert ranges[r] == (0, 0)
        assert ranges[world_size - 1] == (0, total)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
@pytest.mark.parametrize("total", [0, 1, 2, 3, 7, 8, 9, 100, 35_200_000])
def test_v6_balanced_partition_invariants(total: int, world_size: int) -> None:
    ranges = verify_ddp_partition(total, world_size, mode="balanced")
    assert ranges == [v6_balanced_shard_range(total, world_size, r) for r in range(world_size)]

    sizes = [e - s for s, e in ranges]
    assert max(sizes) - min(sizes) <= 1


def test_ddp_shard_validation_errors() -> None:
    with pytest.raises(ValueError, match="world_size"):
        v6_ddp_shard_range(10, 0, 0)
    with pytest.raises(ValueError, match="rank"):
        v6_ddp_shard_range(10, 4, 4)
    with pytest.raises(ValueError, match="total"):
        v6_balanced_shard_range(-1, 2, 0)
    with pytest.raises(ValueError, match="Unsupported mode"):
        verify_ddp_partition(10, 2, mode="invalid")


def test_jcube_cert_manifest_zero_axioms() -> None:
    manifest = Path(__file__).resolve().parent.parent / "lean-cert" / "certs" / "jcube_cert_manifest.json"
    assert manifest.exists(), f"Missing {manifest}; run scripts/verify_lean_cert.sh"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["root_theorem_count"] == 10
    assert data["axioms"] == 0
    assert data["unsafe"] == 0
    assert data["emb128_int4_g64_max_acc"] == 130048
