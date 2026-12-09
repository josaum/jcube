"""Quality harness for the inductive v7 encoder.

This module scores the embeddings a live trainer produces. It does not train
and it does not allocate an O(N) parameter table. Collapse diagnostics come
from ``V7Trainer.embed_eval`` / ``node_embeddings``. Official link scores call
``V7Trainer.embed`` with the other endpoint excluded, the same view as
``link_loss``. Context is the training CSR, so a held-out edge is already
absent. ``link_auc`` uses the held-out edges. ``train_link_auc`` uses the
training edges and must not be the no-exclude cosine.

The checks are:

- ``link_auc``: probability that a held-out edge has a higher cosine than one
  non-edge drawn for its subject. 0.5 is chance. The cosine is untyped; the
  trained score is typed (see ``docs/v7-design.md``). The negative prefers
  the true object's type (``HOSP`` from ``HOSP/p1``, ``CODE`` from ``CODE_A``).
  A draw that is still the anchor or a true neighbor is dropped, not scored.
  An id with neither ``/`` nor ``_`` is untyped; that object has no type
  preference, and a failed draw is still dropped.
- ``cosine_margin``: mean edge cosine minus mean non-edge cosine.
- ``effective_rank`` and ``top_singular_energy``: collapse checks. A point
  cloud has effective rank near 1 and top-singular energy near 1.
- ``sigreg_statistic``: unwhitened sliced Epps-Pulley distance of one vector
  per node to N(0, I) (LeJEPA, arXiv:2511.08544). A diagnostic. It is not in
  the default loss. ``sigreg_per_node`` divides by the row count.
- ``alignment_mse``: mean squared gap between two independent neighbor draws
  of the same nodes. It measures sampling noise. Nothing trains it directly.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from event_jepa_cube.scale_pipeline_v7 import (
    GraphTensors,
    V7Trainer,
    _fixture_config,
    _lcg_u32,
    isotropic_gaussian_distance,
    write_hospital_fixture,
)

# Unique candidates tried before a negative draw is abandoned.
_NEGATIVE_DRAW_CAP = 128


def _node_type(node_id: str) -> str | None:
    """Leading token. ``HOSP/p1`` is ``HOSP``. ``CODE_A`` is ``CODE``.

    A slash wins over an underscore, so ``HOSP/p_1`` stays ``HOSP``. An id
    with neither delimiter is untyped. This is the whole type rule.
    """
    text = str(node_id)
    for separator in ("/", "_"):
        if separator in text:
            head = text.split(separator, 1)[0].strip()
            return head or None
    return None


def _scan_negative(
    anchor: int,
    obj: int,
    blocked: set[int],
    n_nodes: int,
    state: int,
    type_of: Callable[[int], str | None],
    *,
    match_type: bool,
) -> tuple[int, int | None]:
    """One non-neighbor. ``match_type`` keeps the object's type when it is set."""
    obj_type = type_of(obj) if match_type else None
    seen: set[int] = set()
    target = min(n_nodes, _NEGATIVE_DRAW_CAP)
    steps = 0
    max_steps = target * 16
    while len(seen) < target and steps < max_steps:
        state, raw = _lcg_u32(state)
        candidate = raw % n_nodes
        steps += 1
        if candidate in seen:
            continue
        seen.add(candidate)
        if obj_type is not None and type_of(candidate) != obj_type:
            continue
        if candidate == anchor or candidate == obj or candidate in blocked:
            continue
        return state, candidate
    return state, None


def _draw_negative(
    anchor: int,
    obj: int,
    blocked: set[int],
    n_nodes: int,
    state: int,
    type_of: Callable[[int], str | None],
) -> tuple[int, int | None]:
    """One non-neighbor of the object's type. ``None`` when no non-neighbor exists.

    ``type_of`` maps a node index to ``HOSP`` / ``CODE`` / ``None``. A typed
    object prefers that type. When the type has no other legal node, the draw
    falls back to any non-neighbor. A missing non-neighbor is not scored.
    """
    if n_nodes < 1:
        return state, None
    state, candidate = _scan_negative(anchor, obj, blocked, n_nodes, state, type_of, match_type=True)
    if candidate is not None or type_of(obj) is None:
        return state, candidate
    return _scan_negative(anchor, obj, blocked, n_nodes, state, type_of, match_type=False)


def _type_lookup(node_ids: Sequence[str] | None, n_nodes: int) -> Callable[[int], str | None]:
    """Resolve types lazily. ``None`` ids means the graph cannot be typed."""
    if node_ids is None:
        return lambda _index: None
    if len(node_ids) != n_nodes:
        raise ValueError(f"node_ids has {len(node_ids)} rows but the graph has {n_nodes} nodes")
    cache: dict[int, str | None] = {}

    def type_of(index: int) -> str | None:
        kind = cache.get(index)
        if index not in cache:
            kind = _node_type(node_ids[index])
            cache[index] = kind
        return kind

    return type_of


def _neighbor_sets(n_nodes: int, src: torch.Tensor, dst: torch.Tensor) -> list[set[int]]:
    neighbors: list[set[int]] = [set() for _ in range(n_nodes)]
    for left, right in zip(src.detach().cpu().tolist(), dst.detach().cpu().tolist(), strict=True):
        a = int(left)
        b = int(right)
        if a == b or not 0 <= a < n_nodes or not 0 <= b < n_nodes:
            continue
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def _auc(positive: list[float], negative: list[float]) -> float:
    """Mann-Whitney AUC. Ties count as one half."""
    if not positive or not negative:
        return float("nan")
    wins = 0.0
    for good in positive:
        for bad in negative:
            if good > bad:
                wins += 1.0
            elif good == bad:
                wins += 0.5
    return wins / float(len(positive) * len(negative))


def _unit_rows(embeddings: torch.Tensor) -> torch.Tensor:
    rows = embeddings.detach().float().cpu()
    norms = rows.norm(dim=1, keepdim=True).clamp_min(1e-8)
    unit: torch.Tensor = rows / norms
    return unit


def _pair_cosines(left: torch.Tensor, right: torch.Tensor) -> list[float]:
    """One cosine per row. Both sides are already the vectors being compared."""
    a = _unit_rows(left)
    b = _unit_rows(right)
    return [float(a[index].dot(b[index])) for index in range(int(a.shape[0]))]


def _link_report(positive: list[float], negative: list[float], offered: int, dropped: int) -> dict[str, float | int]:
    mean_pos = sum(positive) / len(positive) if positive else float("nan")
    mean_neg = sum(negative) / len(negative) if negative else float("nan")
    return {
        "link_auc": _auc(positive, negative),
        "mean_pos_cosine": mean_pos,
        "mean_neg_cosine": mean_neg,
        "cosine_margin": mean_pos - mean_neg,
        "n_edges": offered,
        "n_negatives": len(negative),
        "n_dropped": dropped,
    }


def _scored_edges(
    src: torch.Tensor,
    dst: torch.Tensor,
    seed: int,
    n_nodes: int,
    node_ids: Sequence[str] | None,
    observed_src: torch.Tensor | None,
    observed_dst: torch.Tensor | None,
) -> tuple[list[tuple[int, int]], list[int], int, int]:
    """Directed edges and one same-type non-neighbor each. Failed draws are dropped."""
    type_of = _type_lookup(node_ids, n_nodes)
    obs_src = src if observed_src is None else observed_src
    obs_dst = dst if observed_dst is None else observed_dst
    neighbors = _neighbor_sets(n_nodes, obs_src, obs_dst)
    scored: list[tuple[int, int]] = []
    negatives: list[int] = []
    dropped = 0
    offered = 0
    state = int(seed) & 0xFFFFFFFF
    pairs = zip(src.detach().cpu().tolist(), dst.detach().cpu().tolist(), strict=True)
    for left_raw, right_raw in pairs:
        left = int(left_raw)
        right = int(right_raw)
        if left == right:
            continue
        if not 0 <= left < n_nodes or not 0 <= right < n_nodes:
            raise IndexError(f"edge ({left}, {right}) is outside {n_nodes} nodes")
        offered += 1
        state, candidate = _draw_negative(left, right, neighbors[left], n_nodes, state, type_of)
        if candidate is None:
            dropped += 1
            continue
        scored.append((left, right))
        negatives.append(candidate)
    return scored, negatives, dropped, offered


def link_discrimination(
    embeddings: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    seed: int,
    node_ids: Sequence[str] | None = None,
    observed_src: torch.Tensor | None = None,
    observed_dst: torch.Tensor | None = None,
) -> dict[str, float | int]:
    """Cosine of each directed edge against one same-type non-neighbor.

    ``src`` and ``dst`` are the edges being scored. ``observed_*`` is the full
    neighborhood used to reject leaked negatives. When it is omitted, the
    scored edges themselves are the neighborhood. A failed draw increments
    ``n_dropped`` and is not scored. This reads one saved row per node, so a
    training edge is still visible to both endpoints.
    """
    n_nodes = int(embeddings.shape[0])
    scored, negatives, dropped, offered = _scored_edges(src, dst, seed, n_nodes, node_ids, observed_src, observed_dst)
    rows = _unit_rows(embeddings)
    positive = [float(rows[left].dot(rows[right])) for left, right in scored]
    negative = [float(rows[left].dot(rows[other])) for (left, _right), other in zip(scored, negatives, strict=True)]
    return _link_report(positive, negative, offered, dropped)


def _embed_excluded(trainer: V7Trainer, nodes: torch.Tensor, exclude: torch.Tensor) -> torch.Tensor:
    """``embed`` in eval mode. ``exclude`` hides one node per row, as in ``link_loss``."""
    was_training = trainer.model.training
    trainer.model.eval()
    rows: list[torch.Tensor] = []
    chunk = max(trainer.cfg.batch_size, 1024)
    seed = trainer.cfg.seed + 10_000
    nodes = nodes.to(dtype=torch.int64)
    exclude = exclude.to(dtype=torch.int64)
    with torch.no_grad():
        for start in range(0, int(nodes.numel()), chunk):
            stop = start + chunk
            rows.append(trainer.embed(nodes[start:stop], seed, exclude[start:stop]).cpu())
    if was_training:
        trainer.model.train()
    if not rows:
        return torch.zeros(0, trainer.cfg.latent_dim)
    return torch.cat(rows, dim=0)


def _excluded_cosines(
    trainer: V7Trainer, scored: list[tuple[int, int]], negatives: list[int]
) -> tuple[list[float], list[float]]:
    """Positive cosine hides the other endpoint. Negatives hide nobody."""
    left = torch.tensor([item[0] for item in scored], dtype=torch.int64)
    right = torch.tensor([item[1] for item in scored], dtype=torch.int64)
    other = torch.tensor(negatives, dtype=torch.int64)
    z_left = _embed_excluded(trainer, left, right)
    z_right = _embed_excluded(trainer, right, left)
    z_other = _embed_excluded(trainer, other, torch.full_like(other, -1))
    return _pair_cosines(z_left, z_right), _pair_cosines(z_left, z_other)


def score_links(
    trainer: V7Trainer,
    src: torch.Tensor,
    dst: torch.Tensor,
    seed: int,
    node_ids: Sequence[str] | None = None,
    observed_src: torch.Tensor | None = None,
    observed_dst: torch.Tensor | None = None,
) -> dict[str, float | int]:
    """Official link score. Each endpoint is embedded with the other end hidden.

    The draw matches ``link_discrimination``. The vectors do not: ``node_embeddings``
    leaves a training edge in the message, and this call does not.
    """
    n_nodes = trainer.graph.num_nodes
    scored, negatives, dropped, offered = _scored_edges(src, dst, seed, n_nodes, node_ids, observed_src, observed_dst)
    if scored:
        positive, negative = _excluded_cosines(trainer, scored, negatives)
    else:
        positive, negative = [], []
    return _link_report(positive, negative, offered, dropped)


def effective_rank(embeddings: torch.Tensor) -> float:
    """Exponential entropy of the singular-value spectrum. Ceiling is min(N, D)."""
    rows = embeddings.detach().float().cpu()
    centered = rows - rows.mean(dim=0, keepdim=True)
    spectrum = torch.linalg.svdvals(centered)
    total = spectrum.sum()
    if float(total) <= 0.0:
        return 0.0
    share = spectrum / total
    entropy = -(share * share.clamp_min(1e-12).log()).sum()
    return float(torch.exp(entropy))


def top_singular_energy(embeddings: torch.Tensor) -> float:
    """Share of squared singular mass in the first component. 1 means a line."""
    rows = embeddings.detach().float().cpu()
    centered = rows - rows.mean(dim=0, keepdim=True)
    spectrum = torch.linalg.svdvals(centered)
    energy = spectrum.square().sum()
    if float(energy) <= 0.0:
        return 1.0
    return float(spectrum[0].square() / energy)


def view_alignment(trainer: V7Trainer, step: int = 1_000_003) -> float:
    """MSE between two independent neighbor draws of the same nodes."""
    take = min(trainer.graph.num_nodes, max(trainer.cfg.batch_size, 1) * 8)
    seeds = torch.arange(take, dtype=torch.int64)
    was_training = trainer.model.training
    trainer.model.eval()
    with torch.no_grad():
        left, right = trainer.encode_views(seeds, step)
        value = float((left - right).square().mean())
    if was_training:
        trainer.model.train()
    return value


def evaluate_trainer(trainer: V7Trainer) -> dict[str, float | int]:
    """Score one live trainer. Link AUC is the held-out edges only."""
    embeddings = trainer.node_embeddings()
    n_rows = int(embeddings.shape[0])
    statistic = float(isotropic_gaussian_distance(embeddings, seed=trainer.cfg.seed).item())
    report: dict[str, float | int] = {
        "parameter_bytes": trainer.parameter_nbytes(),
        "num_nodes": trainer.graph.num_nodes,
        "latent_dim": int(embeddings.shape[1]),
        "sigreg_statistic": statistic,
        "sigreg_per_node": statistic / float(n_rows),
        "alignment_mse": view_alignment(trainer),
        "effective_rank": effective_rank(embeddings),
        "top_singular_energy": top_singular_energy(embeddings),
    }
    report.update(
        score_links(
            trainer,
            trainer.holdout.edge_src,
            trainer.holdout.edge_dst,
            trainer.cfg.seed + 7,
            trainer.holdout.node_ids,
            trainer.observed.edge_src,
            trainer.observed.edge_dst,
        )
    )
    trained = score_links(
        trainer,
        trainer.graph.edge_src,
        trainer.graph.edge_dst,
        trainer.cfg.seed + 7,
        trainer.graph.node_ids,
        trainer.observed.edge_src,
        trainer.observed.edge_dst,
    )
    report["train_link_auc"] = trained["link_auc"]
    return report


def format_report(title: str, report: dict[str, float | int]) -> str:
    """Stable key order for logs and the fixture transcript."""
    keys = (
        "parameter_bytes",
        "num_nodes",
        "latent_dim",
        "sigreg_statistic",
        "sigreg_per_node",
        "alignment_mse",
        "effective_rank",
        "top_singular_energy",
        "link_auc",
        "mean_pos_cosine",
        "mean_neg_cosine",
        "cosine_margin",
        "n_edges",
        "n_negatives",
        "n_dropped",
    )
    lines = [title]
    for key in keys:
        value = report[key]
        if isinstance(value, int) and not isinstance(value, bool):
            lines.append(f"{key}={value}")
        else:
            lines.append(f"{key}={float(value):.8f}")
    return "\n".join(lines)


def _sample_indices(count: int, take: int, seed: int) -> list[int]:
    if take >= count:
        return list(range(count))
    chosen: set[int] = set()
    state = int(seed) & 0xFFFFFFFF
    while len(chosen) < take:
        state, raw = _lcg_u32(state)
        chosen.add(raw % count)
    return sorted(chosen)


def _embed_ids(trainer: V7Trainer, node_ids: list[int]) -> torch.Tensor:
    """Evaluation embeddings for an explicit id list. Does not walk the whole graph."""
    if not node_ids:
        raise ValueError("node_ids is empty")
    return trainer.embed_eval(torch.tensor(node_ids, dtype=torch.int64))


def _csr_neighbors(graph: GraphTensors, node: int) -> set[int]:
    indptr = graph.indptr
    start = int(indptr[node])
    end = int(indptr[node + 1])
    return {int(item) for item in graph.indices[start:end].tolist()}


def evaluate_sample(trainer: V7Trainer, n_edges: int = 2048) -> dict[str, float | int]:
    """Quality on a fixed-size sample of held-out edges.

    The row count stays at the unique endpoints of the scored pairs, so this
    does not materialize one vector for every node. A failed negative draw is
    dropped and not embedded.
    """
    src = trainer.holdout.edge_src.detach().cpu()
    dst = trainer.holdout.edge_dst.detach().cpu()
    n_all = int(src.numel())
    if n_all < 1:
        raise ValueError("graph has no held-out edges")
    picked = _sample_indices(n_all, n_edges, trainer.cfg.seed + 11)
    pairs = [(int(src[index]), int(dst[index])) for index in picked]
    n_nodes = trainer.graph.num_nodes
    type_of = _type_lookup(trainer.holdout.node_ids, n_nodes)
    blocked: dict[int, set[int]] = {}
    state = (trainer.cfg.seed + 13) & 0xFFFFFFFF
    scored: list[tuple[int, int]] = []
    negatives: list[int] = []
    dropped = 0
    for left, right in pairs:
        if left == right:
            continue
        if left not in blocked:
            blocked[left] = _csr_neighbors(trainer.observed, left)
        state, candidate = _draw_negative(left, right, blocked[left], n_nodes, state, type_of)
        if candidate is None:
            dropped += 1
            continue
        scored.append((left, right))
        negatives.append(candidate)
    needed: list[int] = []
    local_of: dict[int, int] = {}
    for node in [node for pair in scored for node in pair] + negatives:
        if node not in local_of:
            local_of[node] = len(needed)
            needed.append(node)
    if needed:
        embeddings = _embed_ids(trainer, needed)
        if scored:
            positive, negative = _excluded_cosines(trainer, scored, negatives)
        else:
            positive, negative = [], []
        statistic = float(isotropic_gaussian_distance(embeddings, seed=trainer.cfg.seed).item())
        latent = int(embeddings.shape[1])
    else:
        positive = []
        negative = []
        statistic = float("nan")
        latent = trainer.cfg.latent_dim
        embeddings = torch.zeros(0, latent)
    mean_pos = sum(positive) / len(positive) if positive else float("nan")
    mean_neg = sum(negative) / len(negative) if negative else float("nan")
    n_rows = max(len(needed), 1)
    return {
        "parameter_bytes": trainer.parameter_nbytes(),
        "num_nodes": len(needed),
        "graph_num_nodes": trainer.graph.num_nodes,
        "latent_dim": latent,
        "sigreg_statistic": statistic,
        "sigreg_per_node": statistic / float(n_rows),
        "alignment_mse": view_alignment(trainer),
        "effective_rank": effective_rank(embeddings) if needed else float("nan"),
        "top_singular_energy": top_singular_energy(embeddings) if needed else float("nan"),
        "link_auc": _auc(positive, negative),
        "mean_pos_cosine": mean_pos,
        "mean_neg_cosine": mean_neg,
        "cosine_margin": mean_pos - mean_neg,
        "n_edges": len(pairs),
        "n_negatives": len(negatives),
        "n_dropped": dropped,
    }


def format_sample(report: dict[str, float | int]) -> str:
    """Prefix every key with ``sample_`` so none of them is the fixture claim line."""
    keys = (
        "parameter_bytes",
        "num_nodes",
        "graph_num_nodes",
        "latent_dim",
        "sigreg_statistic",
        "sigreg_per_node",
        "alignment_mse",
        "effective_rank",
        "top_singular_energy",
        "link_auc",
        "mean_pos_cosine",
        "mean_neg_cosine",
        "cosine_margin",
        "n_edges",
        "n_negatives",
        "n_dropped",
    )
    lines = []
    for key in keys:
        value = report[key]
        if isinstance(value, int) and not isinstance(value, bool):
            lines.append(f"sample_{key}={value}")
        else:
            lines.append(f"sample_{key}={float(value):.8f}")
    return "\n".join(lines)


def save_encoder(trainer: V7Trainer, path: str | Path) -> None:
    """Write the encoder state. The file does not grow with ``num_nodes``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": trainer.model.state_dict(),
            "num_nodes": trainer.graph.num_nodes,
            "parameter_bytes": trainer.parameter_nbytes(),
            "identity_version": trainer.cfg.identity_version,
        },
        target,
    )


def fixture_quality(root: str | Path, extra_patients: int = 5) -> tuple[dict[str, float | int], dict[str, float | int]]:
    """Init and trained reports on the doubled hospital fixture, same trainer.

    ``extra_patients=5`` is the doubled ``TestPostOntologyTrain`` graph
    (10 nodes). Training is ``_fixture_config``: the same link objective and
    code path a hospital graph runs. ``link_auc`` is the held-out edges.
    """
    root_path = Path(root)
    parquet_path, ontology_path, _hospital = write_hospital_fixture(root_path, extra_patients=extra_patients)
    trainer = V7Trainer(_fixture_config(root_path), parquet_path, ontology_path)
    before = evaluate_trainer(trainer)
    trainer.train(announce=False)
    after = evaluate_trainer(trainer)
    return before, after


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score a v7 encoder on the doubled hospital fixture")
    parser.add_argument("--root", default="artifacts/v7-quality")
    parser.add_argument("--extra-patients", type=int, default=5)
    args = parser.parse_args(argv)
    before, after = fixture_quality(args.root, extra_patients=args.extra_patients)
    print(format_report("init", before))
    print(format_report("trained", after))


if __name__ == "__main__":
    main()
