"""Certified runtime DDP sharding helpers mirroring `JCubeCert/DDPShardCert.lean`.

Matches the exact zero-axiom Lean 4.37.1 definitions in `ZeroAxiom.NatC`:
- Tail-remainder DDP sharding (`ddpStart` / `ddpEnd`) used by `V6Trainer`.
- Balanced CSR-style sharding (`workerStart` / `workerEnd`) eliminating tail skew.
"""

from __future__ import annotations


def v6_ddp_shard_range(total: int, world_size: int, rank: int) -> tuple[int, int]:
    """Return `[start, end)` for tail-remainder DDP sharding (`ddpStart`/`ddpEnd`)."""
    if world_size <= 0:
        raise ValueError(f"world_size must be > 0, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must satisfy 0 <= rank < {world_size}, got {rank}")
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")

    per_rank = total // world_size
    start = rank * per_rank
    end = start + per_rank if rank < world_size - 1 else total
    return start, end


def v6_balanced_shard_range(total: int, world_size: int, rank: int) -> tuple[int, int]:
    """Return `[start, end)` for balanced CSR-style sharding (`workerStart`/`workerEnd`)."""
    if world_size <= 0:
        raise ValueError(f"world_size must be > 0, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must satisfy 0 <= rank < {world_size}, got {rank}")
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")

    start = (total * rank) // world_size
    end = (total * (rank + 1)) // world_size
    return start, end


def verify_ddp_partition(
    total: int,
    world_size: int,
    mode: str = "tail",
) -> list[tuple[int, int]]:
    """Compute and runtime-verify bounds, disjointness, completeness, and uniqueness."""
    if mode == "tail":
        fn = v6_ddp_shard_range
    elif mode == "balanced":
        fn = v6_balanced_shard_range
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'tail' or 'balanced'")

    ranges = [fn(total, world_size, r) for r in range(world_size)]

    for s, e in ranges:
        assert 0 <= s <= e <= total, f"Out-of-bounds shard {(s, e)} for total={total}"

    for i in range(world_size - 1):
        assert ranges[i][1] <= ranges[i + 1][0], f"Overlapping shards: {ranges[i]} and {ranges[i + 1]}"
        assert ranges[i][1] == ranges[i + 1][0], f"Gap between shards: {ranges[i]} and {ranges[i + 1]}"

    assert sum(e - s for s, e in ranges) == total, f"Incomplete partition for total={total}: {ranges}"
    if total > 0:
        assert ranges[0][0] == 0 and ranges[-1][1] == total
    return ranges
