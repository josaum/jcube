"""Inductive typed temporal link encoder for a temporal knowledge graph (v7).

Design, sources and measurements: ``docs/v7-design.md``. Short form:

- Objective: masked-edge completion. For an edge ``(subject, predicate,
  object, t)``, rank the true object against sampled nodes and the true
  subject against sampled nodes (softmax cross-entropy, TNTComplEx
  arXiv:2004.04926 Eq. 2 with reciprocal queries; sampled negatives as in
  TGAT arXiv:2002.07962 Eq. 8). Neither endpoint sees the other among its
  neighbors while the edge is scored.
- Score: ``<z_s * w(predicate, t), z_o> / temperature`` on unit-norm
  embeddings. ``w`` is a positive diagonal relation weight modulated by the
  edge time (real-valued form of TNTComplEx Eq. 6).
- Encoder: a node is its identity vector mixed with the mean of typed, timed
  messages ``[neighbor | relation row | time features of that edge]`` (TGAT
  Eq. 7 rows; TGN arXiv:2006.10637 Eqs. 10-11). No per-node memory. The same
  function produces training and evaluation embeddings.
- Identity: instance nodes use a fixed-size signed multi-hash codebook.
  Ontology nodes use frozen BGE rows (a buffer, projected once, not trained).
- Trainable parameter bytes are flat in N. External identity metadata is O(N).
- Holdout: about 20% of edges, chosen from the trainer seed, are removed
  before training. The loss and the neighbor CSR both use the rest.
  ``v7_quality`` scores link AUC on the held-out edges only.

This is completion, not forecasting: a node's context includes edges later
than the one being scored. A first attempt restricted context to edges before
``t`` (TGAT section 3.2). It passed the fixture and failed a 20k-node check;
the design doc records why.

SIGReg (LeJEPA, arXiv:2511.08544) is not in the default loss. The unwhitened
paper statistic (official ``EppsPulley``: t in [0, 3], 17 knots, window
exp(-t^2/2), times N) is still computed here and reported as a diagnostic.
``sigreg_lambda > 0`` adds it to the link loss; that hybrid is not the LeJEPA
objective.

The earlier v7 loss (MSE between two random neighborhoods of one node plus
SIGReg) and its hand-written sequential float32 fixture epoch are removed.
Fixture and hospital graphs run the same torch code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import struct
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import NamedTuple, cast, overload

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn as nn

from event_jepa_cube import native_graph
from event_jepa_cube.identity import IDENTITY_VERSION, stable_node_key
from event_jepa_cube.training import CooldownSchedule

# Odd count: official Epps-Pulley trapezoid (lejepa.univariate.EppsPulley).
_SIGREG_POINTS = 17
_SIGREG_T_MAX = 3.0
_SIGREG_SLICES = 64
# Row counts at or under this evaluate the Epps-Pulley diagnostic in sequential
# float32 (``_epps_rows``). Training never takes that path.
_SIGREG_DECIMALS = 6
_SEQUENTIAL_EVAL_ROWS = 64
# Odd multipliers that fit in signed int64. The high bit of the usual
# splitmix constants is cleared so torch.tensor(..., dtype=int64) accepts them.
_HASH_PRIMES: tuple[int, ...] = (
    0x1E3779B185EBCA87,
    0x42B2AE3D27D4EB4F,
    0x165667B19E3779F9,
    0x05EBCA77C2B2AE63,
    0x27D4EB2F165667C5,
    0x14D049BB133111EB,
    0x3F58476D1CE4E5B9,
    0x369DEA0F31A53F85,
)


@dataclass
class V7Config:
    """Hyperparameters. None of them scale with num_nodes."""

    identity_version: str = IDENTITY_VERSION
    latent_dim: int = 32
    codebook_size: int = 256
    n_hashes: int = 4
    neighbor_k: int = 4
    batch_size: int = 4
    epochs: int = 1
    lr: float = 1e-2
    # 0 keeps SIGReg out of the loss. See docs/v7-design.md.
    sigreg_lambda: float = 0.0
    seed: int = 42
    bge_hidden_dim: int = 8
    bge_model: str = "BAAI/bge-m3"
    bge_revision: str = "main"
    bge_cache_dir: str = ""
    bge_max_length: int = 128
    bge_batch_size: int = 64
    hospital_filter: str = ""
    artifact_dir: str = "artifacts/tkg-v7"
    device: str = "cpu"
    require_native_graph: bool = False
    compact_graph_tensors: bool = False
    # None selects the fused native reduction on CUDA and the reference on CPU.
    fused_hash_embedding: bool | None = None
    # Wall-clock hospital run. 0 uses the epoch count.
    train_seconds: int = 0
    checkpoint_seconds: int = 900
    # Predicates are hashed into this many rows. Not sized by the vocabulary.
    relation_buckets: int = 4096
    time_frequencies: int = 8
    # Sampled candidate nodes per side of each edge.
    negatives: int = 8
    score_temperature: float = 0.1

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def _wrap_i64(value: int) -> int:
    """Python int reduced to the signed 64-bit value torch arithmetic would produce."""
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >= (1 << 63) else value


def _mix64(value: torch.Tensor) -> torch.Tensor:
    """Integer finalizer on int64 tensors. Same integers on every device."""
    value = (value ^ ((value >> 30) & 0x3FFFFFFFF)) * 0x3F58476D1CE4E5B9
    value = (value ^ ((value >> 27) & 0x1FFFFFFFFF)) * 0x14D049BB133111EB
    return value ^ ((value >> 31) & 0x1FFFFFFFF)


class _ArrowNodeIds(Sequence[str]):
    """Keep the sorted vocabulary in Arrow and decode individual IDs on demand."""

    def __init__(self, values: pa.Array) -> None:
        self.values = values

    def __len__(self) -> int:
        return len(self.values)

    @overload
    def __getitem__(self, index: int) -> str: ...

    @overload
    def __getitem__(self, index: slice) -> list[str]: ...

    def __getitem__(self, index: int | slice) -> str | list[str]:
        if isinstance(index, slice):
            return [self[pos] for pos in range(*index.indices(len(self)))]
        return cast(str, self.values[index].as_py())


class _Adjacency(NamedTuple):
    indptr: torch.Tensor
    indices: torch.Tensor
    relations: torch.Tensor
    times: torch.Tensor


class GraphTensors:
    """Edge list plus an incidence CSR. There is no node embedding table.

    ``indices[indptr[v]:indptr[v + 1]]`` are the other endpoints of the edges
    at ``v``. ``nbr_rel`` holds the relation row for the message (forward rows
    for the subject side, ``+ relation_buckets`` for the object side) and
    ``nbr_time`` the normalized edge time, in the same order.
    """

    def __init__(
        self,
        node_ids: Sequence[str],
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        onto_positions: torch.Tensor,
        onto_bge: torch.Tensor | None,
        edge_rel: torch.Tensor | None = None,
        edge_time: torch.Tensor | None = None,
        relation_buckets: int = 4096,
        identity_keys: torch.Tensor | None = None,
        *,
        build_csr: bool = True,
        compact: bool = False,
    ) -> None:
        self.node_ids = node_ids
        self.num_nodes = len(node_ids)
        if identity_keys is None:
            native_input = node_ids.values if isinstance(node_ids, _ArrowNodeIds) else node_ids
            native_keys = native_graph.identity_keys(native_input)
            if native_keys is not None:
                # Writable owned NumPy copy: Torch may safely retain this array.
                self.identity_keys = torch.from_numpy(native_keys.to_numpy().copy())
            else:
                keys = np.fromiter((stable_node_key(node) for node in node_ids), dtype=np.int64, count=self.num_nodes)
                self.identity_keys = torch.from_numpy(keys)
                if torch.unique(self.identity_keys).numel() != self.num_nodes:
                    raise ValueError("duplicate external IDs or stable identity hash collision")
        else:
            self.identity_keys = identity_keys
        self.compact = compact and self.num_nodes < (1 << 31)
        index_dtype = torch.int32 if self.compact else torch.int64
        self.edge_src = edge_src.to(index_dtype)
        self.edge_dst = edge_dst.to(index_dtype)
        self.onto_positions = onto_positions
        self.onto_bge = onto_bge
        self.relation_buckets = int(relation_buckets)
        n_edges = int(edge_src.numel())
        self.edge_rel = edge_rel if edge_rel is not None else torch.zeros(n_edges, dtype=torch.int64)
        self.edge_time = edge_time if edge_time is not None else torch.zeros(n_edges, dtype=torch.float32)
        if int(self.edge_rel.numel()) != n_edges or int(self.edge_time.numel()) != n_edges:
            raise ValueError("edge_rel and edge_time must have one row per edge")
        if build_csr:
            _ = self._adjacency, self.pair_keys

    @cached_property
    def _adjacency(self) -> _Adjacency:
        owner = torch.cat([self.edge_src, self.edge_dst], dim=0)
        other = torch.cat([self.edge_dst, self.edge_src], dim=0)
        rel = torch.cat([self.edge_rel, self.edge_rel + self.relation_buckets], dim=0)
        when = torch.cat([self.edge_time, self.edge_time], dim=0).to(torch.float32)
        order = torch.argsort(when, stable=True)
        order = order[torch.argsort(owner[order], stable=True)]
        counts = torch.bincount(owner, minlength=self.num_nodes)
        indptr = torch.zeros(self.num_nodes + 1, dtype=torch.int64, device=owner.device)
        indptr[1:] = counts.cumsum(0)
        return _Adjacency(indptr, other[order], rel[order], when[order])

    @property
    def indptr(self) -> torch.Tensor:
        return self._adjacency.indptr

    @property
    def indices(self) -> torch.Tensor:
        return self._adjacency.indices

    @property
    def nbr_rel(self) -> torch.Tensor:
        return self._adjacency.relations

    @property
    def nbr_time(self) -> torch.Tensor:
        return self._adjacency.times

    @cached_property
    def pair_keys(self) -> torch.Tensor:
        """Sorted int64 keys for true-neighbor filtering, independent of the CSR."""
        src, dst = self.edge_src.to(torch.int64), self.edge_dst.to(torch.int64)
        width = max(self.num_nodes, 1)
        keys: torch.Tensor = torch.unique(torch.cat((src * width + dst, dst * width + src)))
        return keys

    @property
    def n_edges(self) -> int:
        return int(self.edge_src.numel())

    def to(self, device: torch.device) -> GraphTensors:
        """Move the tensors that sampling reads. ``node_ids`` and the BGE cache stay put."""
        for name in (
            "edge_src",
            "edge_dst",
            "edge_rel",
            "edge_time",
            "identity_keys",
        ):
            setattr(self, name, getattr(self, name).to(device))
        if "_adjacency" in self.__dict__:
            self._adjacency = _Adjacency(*(part.to(device) for part in self._adjacency))
        if "pair_keys" in self.__dict__:
            self.pair_keys = self.pair_keys.to(device)
        return self

    def are_neighbors(self, anchors: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """True where ``candidates`` share any edge with ``anchors``, at any time."""
        if int(self.pair_keys.numel()) == 0:
            return torch.zeros_like(candidates, dtype=torch.bool)
        keys = anchors.to(torch.int64) * max(self.num_nodes, 1) + candidates.to(torch.int64)
        slot = torch.searchsorted(self.pair_keys, keys).clamp(max=int(self.pair_keys.numel()) - 1)
        found: torch.Tensor = self.pair_keys[slot] == keys
        return found


# Nearest 20% (half up) without a binary float. At least one edge stays in
# the loss, and at least one edge is held out, when the graph has both.
_HOLDOUT_FRACTION_NUM = 2
_HOLDOUT_FRACTION_DEN = 10


def holdout_edge_count(n_edges: int) -> int:
    """How many edges are held out of a graph with ``n_edges`` edges."""
    if n_edges <= 1:
        return 0
    n_hold = (n_edges * _HOLDOUT_FRACTION_NUM + _HOLDOUT_FRACTION_DEN // 2) // _HOLDOUT_FRACTION_DEN
    return min(max(n_hold, 1), n_edges - 1)


def holdout_edge_index(n_edges: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic train/holdout split. The seed is ``V7Config.seed``.

    Edges are ranked by ``_mix64(index, seed)``. The lowest ranks are held
    out. Returns ``(train_index, holdout_index)``, each sorted.
    """
    if n_edges < 0:
        raise ValueError("n_edges must be non-negative")
    n_hold = holdout_edge_count(n_edges)
    if n_hold == 0:
        return torch.arange(n_edges, dtype=torch.int64), torch.zeros(0, dtype=torch.int64)
    index = torch.arange(n_edges, dtype=torch.int64)
    keys = _mix64(index * _HASH_PRIMES[6] + _wrap_i64(int(seed) * _HASH_PRIMES[7]))
    order = torch.argsort(keys, stable=True)
    hold = torch.sort(order[:n_hold]).values
    train = torch.sort(order[n_hold:]).values
    return train, hold


def subset_graph(graph: GraphTensors, index: torch.Tensor, *, build_csr: bool = True) -> GraphTensors:
    """Copy the selected edges to CPU, retaining the shared node vocabulary."""
    index = index.detach().to(dtype=torch.int64, device=graph.edge_src.device)
    return GraphTensors(
        graph.node_ids,
        graph.edge_src.detach().index_select(0, index).cpu(),
        graph.edge_dst.detach().index_select(0, index).cpu(),
        graph.onto_positions,
        graph.onto_bge,
        graph.edge_rel.detach().index_select(0, index).cpu(),
        graph.edge_time.detach().index_select(0, index).cpu(),
        graph.relation_buckets,
        graph.identity_keys,
        build_csr=build_csr,
        compact=graph.compact,
    )


def sample_typed_neighbors(
    graph: GraphTensors,
    nodes: torch.Tensor,
    k: int,
    seed: int,
    exclude: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uniform draws, with replacement, from the edges at each node.

    Returns ``(neighbor ids, relation rows, edge times, mask)``, each
    ``(batch, k)``. ``exclude`` is one node id per row (or -1): draws that land
    on it are masked, which hides the edge being scored from its own
    endpoints. An isolated node has an all-False mask. Draws are an integer
    hash of ``(node, slot, seed)``, so they do not depend on batch layout and
    need no Python loop.
    """
    if k < 1:
        raise ValueError("k must be positive")
    nodes = nodes.to(torch.int64)
    start = graph.indptr[nodes]
    degree = graph.indptr[nodes + 1] - start
    slots = torch.arange(k, dtype=torch.int64, device=nodes.device)
    mixed = _mix64(
        graph.identity_keys[nodes].unsqueeze(1) * _HASH_PRIMES[0]
        + slots * _HASH_PRIMES[1]
        + _wrap_i64(int(seed) * _HASH_PRIMES[2])
    )
    draws = torch.remainder(mixed, degree.clamp_min(1).unsqueeze(1))
    mask = (degree > 0).unsqueeze(1).expand(-1, k)
    if int(graph.indices.numel()) == 0:
        zeros = torch.zeros_like(draws)
        return nodes.unsqueeze(1).expand(-1, k), zeros, zeros.to(torch.float32), mask
    position = (start.unsqueeze(1) + draws).clamp(max=int(graph.indices.numel()) - 1)
    neighbor = torch.where(mask, graph.indices[position], nodes.unsqueeze(1))
    if exclude is not None:
        mask = mask & (neighbor != exclude.to(torch.int64).unsqueeze(1))
    relation = torch.where(mask, graph.nbr_rel[position], torch.zeros_like(draws))
    when = torch.where(mask, graph.nbr_time[position], torch.zeros_like(graph.nbr_time[position]))
    return neighbor, relation, when.to(torch.float32), mask


class TemporalLinkEncoder(nn.Module):
    """Typed, timed neighborhood encoder with a fixed-size instance codebook.

    ``onto_emb`` is a frozen buffer of shape (n_ontology, latent_dim). It is
    not a parameter. The nonpersistent external identity map is O(N) graph
    metadata; trainable parameters remain independent of num_nodes.
    """

    hash_primes: torch.Tensor
    onto_emb: torch.Tensor
    onto_positions: torch.Tensor
    identity_keys: torch.Tensor | None

    def __init__(
        self,
        cfg: V7Config,
        onto_emb: torch.Tensor,
        onto_positions: torch.Tensor,
        identity_keys: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if cfg.n_hashes > len(_HASH_PRIMES):
            raise ValueError(f"n_hashes={cfg.n_hashes} exceeds {len(_HASH_PRIMES)} fixed primes")
        if cfg.n_hashes < 1:
            raise ValueError("n_hashes must be positive")
        dim = cfg.latent_dim
        self.latent_dim = dim
        self.codebook_size = cfg.codebook_size
        self.n_hashes = cfg.n_hashes
        self.relation_buckets = cfg.relation_buckets
        self.fused_hash_embedding = cfg.fused_hash_embedding
        self.codebook = nn.Embedding(cfg.codebook_size, dim)
        with torch.no_grad():
            filled = lcg_normal(cfg.codebook_size * dim, seed=cfg.seed + 17)
            self.codebook.weight.copy_(filled.view_as(self.codebook.weight))
        # Message rows: [0, buckets) for edges seen from the subject, [buckets, 2 * buckets) from the object.
        self.rel_codebook = nn.Embedding(2 * cfg.relation_buckets, dim)
        # TGAT Eq. 5 frequencies, trained. The octave start is a choice, not from the paper.
        start = torch.tensor([math.pi * float(2**i) for i in range(cfg.time_frequencies)], dtype=torch.float32)
        self.time_freq = nn.Parameter(start)
        time_dim = 2 * cfg.time_frequencies
        # TGN Eqs. 10-11: W1 on [neighbor | relation | edge time], W2 on [self | aggregate].
        self.message = nn.Linear(2 * dim + time_dim, dim, bias=False)
        self.mix = nn.Linear(2 * dim, dim, bias=False)
        # Score weight w(r, t) = softplus(static_r + temporal_r * time_proj(features(t))).
        self.score_static = nn.Embedding(cfg.relation_buckets, dim)
        self.score_temporal = nn.Embedding(cfg.relation_buckets, dim)
        self.time_proj = nn.Linear(time_dim, dim, bias=False)
        with torch.no_grad():
            # softplus(log(e - 1)) = 1, so the score starts as the plain cosine.
            self.score_static.weight.fill_(math.log(math.e - 1.0))
            self.score_temporal.weight.zero_()
        primes = torch.tensor(_HASH_PRIMES[: cfg.n_hashes], dtype=torch.int64)
        self.register_buffer("hash_primes", primes, persistent=True)
        # Graph metadata, not a trainable per-node table or checkpoint weight.
        self.register_buffer("identity_keys", identity_keys, persistent=False)
        positions = onto_positions.to(torch.int64)
        order = torch.argsort(positions)
        rows = onto_emb.float().detach().clone()
        if int(positions.numel()) > 0:
            rows = rows[order]
        self.register_buffer("onto_emb", rows, persistent=True)
        self.register_buffer("onto_positions", positions[order], persistent=True)
        self.onto_emb.requires_grad_(False)

    @property
    def uses_fused_hash_embedding(self) -> bool:
        return self.codebook.weight.is_cuda if self.fused_hash_embedding is None else self.fused_hash_embedding

    def hash_embed(self, node_ids: torch.Tensor) -> torch.Tensor:
        """Signed multi-hash into the codebook. ``node_ids`` is int64, shape (...)."""
        ids = node_ids.to(torch.int64)
        if self.identity_keys is not None:
            ids = self.identity_keys[ids]
        ids = ids.unsqueeze(-1)
        mixed = _mix64(ids ^ self.hash_primes)
        # torch.remainder folds negatives into [0, codebook_size).
        buckets = torch.remainder(mixed, self.codebook_size)
        signs = torch.where(mixed >= 0, 1.0, -1.0).to(self.codebook.weight.dtype)
        if self.uses_fused_hash_embedding:
            # Native weighted bag reduction avoids the (..., hashes, dim)
            # gathered tensor and its signed copy. Keep scaling outside the
            # reduction, as in the reference path, and retain dense gradients.
            summed = torch.nn.functional.embedding_bag(
                buckets.reshape(-1, self.n_hashes),
                self.codebook.weight,
                mode="sum",
                per_sample_weights=signs.reshape(-1, self.n_hashes),
            ).reshape(*node_ids.shape, self.latent_dim)
        else:
            rows = self.codebook(buckets)
            summed = (rows * signs.unsqueeze(-1)).sum(dim=-2)
        scaled: torch.Tensor = summed / math.sqrt(self.n_hashes)
        return scaled

    def embed_ids(self, node_ids: torch.Tensor) -> torch.Tensor:
        """Instance ids use the codebook. Ontology ids use the frozen BGE rows."""
        hashed = self.hash_embed(node_ids)
        n_onto = int(self.onto_positions.numel())
        if n_onto == 0:
            return hashed
        # Binary search in the sorted ontology positions. No (ids x n_ontology) mask.
        ids = node_ids.to(torch.int64).contiguous()
        slot = torch.searchsorted(self.onto_positions, ids).clamp(max=n_onto - 1)
        found = self.onto_positions[slot] == ids
        return torch.where(found.unsqueeze(-1), self.onto_emb[slot], hashed)

    def time_features(self, values: torch.Tensor) -> torch.Tensor:
        """TGAT Eq. 5: sqrt(1/d) [cos(w_i x), sin(w_i x)]. ``values`` has any shape."""
        angles = values.unsqueeze(-1).to(self.time_freq.dtype) * self.time_freq
        scale = 1.0 / math.sqrt(float(self.time_freq.numel()))
        return torch.cat([angles.cos(), angles.sin()], dim=-1) * scale

    def forward(
        self,
        nodes: torch.Tensor,
        neighbors: torch.Tensor,
        relations: torch.Tensor,
        edge_times: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Embed ``nodes`` (batch,) from ``(batch, k)`` typed, timed neighbor draws."""
        self_emb = self.embed_ids(nodes)
        rows = torch.cat(
            [self.embed_ids(neighbors), self.rel_codebook(relations), self.time_features(edge_times)],
            dim=-1,
        )
        keep = mask.to(self_emb.dtype).unsqueeze(-1)
        total = (self.message(rows) * keep).sum(dim=-2)
        aggregate = torch.relu(total / keep.sum(dim=-2).clamp_min(1.0))
        # Identity may scale the message only where the two agree. An opposing
        # identity cancels the message on a degree-1 holdout. No neighbor: identity.
        weight = self.mix.weight
        hash_part = torch.nn.functional.linear(self_emb, weight[:, : self.latent_dim])
        msg_part = torch.nn.functional.linear(aggregate, weight[:, self.latent_dim :])
        msg_sq = msg_part.square().sum(dim=-1, keepdim=True)
        coef = (hash_part * msg_part).sum(dim=-1, keepdim=True) / msg_sq.clamp_min(1e-8)
        along = coef.clamp(min=0) * msg_part
        present = msg_sq > 1e-12
        mixed = torch.where(present, msg_part + along, hash_part)
        return mixed

    def relation_weight(self, relations: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """Positive diagonal score weight for a predicate at an absolute time."""
        clock = self.time_proj(self.time_features(times))
        raw = self.score_static(relations) + self.score_temporal(relations) * clock
        return torch.nn.functional.softplus(raw)


class V7Trainer:
    """One-machine trainer. The encoder parameters do not grow with num_nodes."""

    def __init__(
        self,
        cfg: V7Config,
        parquet_path: str,
        ontology_path: str,
        *,
        completion_split: Callable[[GraphTensors, int], tuple[torch.Tensor, ...]] | None = None,
    ) -> None:
        self.cfg = cfg
        if cfg.identity_version != IDENTITY_VERSION:
            raise ValueError("unsupported identity version; legacy index-hashed weights need retraining")
        if cfg.require_native_graph and native_graph.backend_info()["engine"] != "rust-graph-v1":
            raise RuntimeError("native graph kernels required: build the pinned Rust crate or set JCUBE_RUST_LIB_PATH")
        if cfg.hospital_filter:
            safe = cfg.hospital_filter.replace("/", "_").replace(" ", "_")
            cfg.artifact_dir = cfg.artifact_dir + f"-{safe}"
        os.makedirs(cfg.artifact_dir, exist_ok=True)
        torch.manual_seed(cfg.seed)
        # Full edge set, then a seeded holdout. ``graph`` is the training CSR:
        # the loss and ``sample_typed_neighbors`` never read a held-out edge.
        # ``observed`` keeps every edge so a held-out pair is not trained as a negative.
        full = load_graph(cfg, parquet_path, ontology_path, build_csr=completion_split is None)
        self.completion_partitions: tuple[GraphTensors, GraphTensors, GraphTensors] | None = None
        if completion_split is None:
            train_index, hold_index = holdout_edge_index(full.n_edges, cfg.seed)
        else:
            train_index, hold_index, test_index = completion_split(full, cfg.seed)
        self.graph = subset_graph(full, train_index)
        self.holdout = subset_graph(full, hold_index, build_csr=completion_split is None)
        if completion_split is None:
            self.observed = full
        else:
            self.observed = self.graph
            self.completion_partitions = (full, self.holdout, subset_graph(full, test_index, build_csr=False))
        onto_emb = self._frozen_ontology_rows()
        self.device = torch.device(cfg.device)
        self.model = TemporalLinkEncoder(cfg, onto_emb, self.graph.onto_positions, self.graph.identity_keys).to(
            self.device
        )
        self.graph.to(self.device)
        if completion_split is None:
            self.observed.to(self.device)
            self.holdout.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=0.0)
        self.final_loss: float | None = None
        self.final_sigreg: float | None = None
        self.total_steps = 0

    def parameter_nbytes(self) -> int:
        return parameter_nbytes(self.model)

    def _frozen_ontology_rows(self) -> torch.Tensor:
        raw = self.graph.onto_bge
        n_onto = int(self.graph.onto_positions.numel())
        if n_onto == 0 or raw is None:
            return torch.zeros(0, self.cfg.latent_dim)
        if raw.shape[0] != n_onto:
            raise ValueError(f"BGE cache has {raw.shape[0]} rows but {n_onto} ontology nodes matched the graph")
        return project_frozen_bge(raw, self.cfg.latent_dim, self.cfg.seed)

    def embed(self, nodes: torch.Tensor, seed: int, exclude: torch.Tensor | None = None) -> torch.Tensor:
        """The one embedding entry point: training, ``node_embeddings`` and the harness.

        Training and official link scores pass ``exclude`` so an endpoint does
        not see the edge being scored. ``node_embeddings`` does not. Context is
        the training CSR: a held-out edge is not a neighbor.
        """
        nodes = nodes.to(device=self.device, dtype=torch.int64)
        drawn = sample_typed_neighbors(self.graph, nodes, self.cfg.neighbor_k, seed, exclude)
        encoded: torch.Tensor = self.model(nodes, *drawn)
        return encoded

    def embed_eval(self, nodes: torch.Tensor) -> torch.Tensor:
        """Evaluation embeddings for explicit ids, on CPU, no gradient. Fixed draw seed."""
        was_training = self.model.training
        self.model.eval()
        rows: list[torch.Tensor] = []
        chunk = max(self.cfg.batch_size, 1024)
        with torch.no_grad():
            for start in range(0, int(nodes.numel()), chunk):
                rows.append(self.embed(nodes[start : start + chunk], self.cfg.seed + 10_000).cpu())
        if was_training:
            self.model.train()
        if not rows:
            return torch.zeros(0, self.cfg.latent_dim)
        return torch.cat(rows, dim=0)

    def encode_views(self, seeds: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Two independent neighbor draws for the same nodes. A sampling-noise diagnostic."""
        first = self.embed(seeds, self.cfg.seed + step * 2 + 1)
        second = self.embed(seeds, self.cfg.seed + step * 2 + 2)
        return first, second

    def node_embeddings(self) -> torch.Tensor:
        """One evaluation embedding per node. Shape (num_nodes, D). O(N) memory: small graphs only."""
        return self.embed_eval(torch.arange(self.graph.num_nodes, dtype=torch.int64))

    def sigreg_diagnostic(self, max_rows: int = 4096) -> float:
        """Unwhitened paper Epps-Pulley statistic on up to ``max_rows`` evaluation embeddings."""
        count = self.graph.num_nodes
        if count <= max_rows:
            nodes = torch.arange(count, dtype=torch.int64)
        else:
            picks = _mix64(torch.arange(max_rows, dtype=torch.int64) * _HASH_PRIMES[3] + self.cfg.seed)
            nodes = torch.unique(torch.remainder(picks, count))
        return float(isotropic_gaussian_distance(self.embed_eval(nodes), seed=self.cfg.seed).item())

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def link_loss(self, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sampled softmax over objects and over subjects for a batch of edges.

        Returns ``(loss, raw anchor embeddings)``. ``edge_index`` addresses
        training edges only. The subject does not see the object among its
        neighbors and the object does not see the subject. A sampled node that
        is an observed neighbor, including a held-out edge, is masked, so the
        loss does not train that pair as a non-edge.
        """
        cfg = self.cfg
        graph = self.graph
        edge_index = edge_index.to(self.device)
        subject = graph.edge_src[edge_index]
        obj = graph.edge_dst[edge_index]
        relation = graph.edge_rel[edge_index]
        when = graph.edge_time[edge_index].to(torch.float32)
        batch = int(edge_index.numel())
        n_neg = cfg.negatives
        step_seed = cfg.seed + 1 + self.total_steps
        counter = torch.arange(batch * 2 * n_neg, dtype=torch.int64, device=self.device)
        sampled = torch.remainder(
            _mix64(
                counter * _HASH_PRIMES[4]
                + edge_index.repeat_interleave(2 * n_neg)
                + _wrap_i64(step_seed * _HASH_PRIMES[5])
            ),
            graph.num_nodes,
        ).view(batch, 2 * n_neg)
        for_object = sampled[:, :n_neg]
        for_subject = sampled[:, n_neg:]
        nodes = torch.cat([subject, obj, for_object.reshape(-1), for_subject.reshape(-1)], dim=0)
        nobody = torch.full((2 * batch * n_neg,), -1, dtype=torch.int64, device=self.device)
        raw = self.embed(nodes, step_seed, torch.cat([obj, subject, nobody], dim=0))
        unit = torch.nn.functional.normalize(raw, dim=-1)
        z_subject = unit[:batch]
        z_object = unit[batch : 2 * batch]
        z_for_object = unit[2 * batch : 2 * batch + batch * n_neg].view(batch, n_neg, -1)
        z_for_subject = unit[2 * batch + batch * n_neg :].view(batch, n_neg, -1)
        weight = self.model.relation_weight(relation, when)
        query_subject = z_subject * weight
        query_object = z_object * weight
        positive = (query_subject * z_object).sum(dim=-1, keepdim=True)
        object_scores = torch.einsum("bd,bqd->bq", query_subject, z_for_object)
        subject_scores = torch.einsum("bd,bqd->bq", query_object, z_for_subject)
        # A sampled node that is the anchor or an observed neighbor is not a negative.
        # Observed includes the holdout, so those edges are not pushed apart.
        object_bad = self.observed.are_neighbors(subject.unsqueeze(1), for_object) | (
            for_object == subject.unsqueeze(1)
        )
        subject_bad = self.observed.are_neighbors(obj.unsqueeze(1), for_subject) | (for_subject == obj.unsqueeze(1))
        floor = torch.finfo(positive.dtype).min
        object_logits = torch.cat([positive, object_scores.masked_fill(object_bad, floor)], dim=1)
        subject_logits = torch.cat([positive, subject_scores.masked_fill(subject_bad, floor)], dim=1)
        target = torch.zeros(batch, dtype=torch.int64, device=self.device)
        temperature = cfg.score_temperature
        loss = 0.5 * (
            torch.nn.functional.cross_entropy(object_logits / temperature, target)
            + torch.nn.functional.cross_entropy(subject_logits / temperature, target)
        )
        return loss, raw[: 2 * batch]

    def _edge_step(self, edge_index: torch.Tensor) -> dict[str, float]:
        """One AdamW step on a batch of edges."""
        cfg = self.cfg
        self.optimizer.zero_grad(set_to_none=True)
        link, anchors = self.link_loss(edge_index)
        loss = link
        reg = link.new_zeros(())
        if cfg.sigreg_lambda > 0.0:
            # Directions change every step, as in the official slicing wrapper.
            reg = _sigreg_torch(anchors, seed=cfg.seed + self.total_steps)
            loss = link + cfg.sigreg_lambda * reg
        loss.backward()
        self.optimizer.step()
        self.total_steps += 1
        return {
            "loss": float(loss.detach().cpu()),
            "link": float(link.detach().cpu()),
            "sigreg": float(reg.detach().cpu()),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }

    def _save_schedule_checkpoint(self, elapsed: float, epoch: int, stats: dict[str, float]) -> None:
        from event_jepa_cube.v7_quality import evaluate_sample, format_sample, save_encoder

        path = Path(self.cfg.artifact_dir) / "encoder.pt"
        save_encoder(self, path)
        print(
            f"schedule_elapsed_s={elapsed:.1f} schedule_epoch={epoch} schedule_step={self.total_steps} "
            f"schedule_loss={stats['loss']:.8f} schedule_link={stats['link']:.8f} "
            f"schedule_sigreg={stats['sigreg']:.8f} schedule_lr={stats['lr']:.6e}"
        )
        print(f"encoder_path={path}")
        print(format_sample(evaluate_sample(self)))

    def train(self, *, announce: bool = True) -> dict[str, float | int | None]:
        """Train the link objective. One code path for the fixture and for hospital graphs.

        ``train_seconds > 0`` runs on a wall clock with a cosine cooldown and
        checkpoints. Otherwise it runs ``epochs`` passes over the training
        edges at a constant learning rate. Held-out edges are not in that list.
        """
        cfg = self.cfg
        if self.graph.n_edges < 1:
            raise ValueError("graph has no edges")
        budget = float(cfg.train_seconds)
        schedule = CooldownSchedule(
            primary_steps=90,
            cooldown_steps=10,
            warmup_steps=5,
            warmup_lr_ratio=0.1,
            cooldown_start_lr_ratio=1.0,
            cooldown_end_lr_ratio=0.01,
        )
        if budget > 0:
            print(
                f"schedule_train_seconds={cfg.train_seconds} schedule_checkpoint_seconds={cfg.checkpoint_seconds} "
                f"schedule_sigreg_lambda={cfg.sigreg_lambda} schedule_negatives={cfg.negatives} "
                f"schedule_batch_size={cfg.batch_size} schedule_n_edges={self.graph.n_edges}"
            )
        self.model.train()
        shuffle = torch.Generator().manual_seed(cfg.seed)
        batch = max(cfg.batch_size, 1)
        stats = {"loss": 0.0, "link": 0.0, "sigreg": 0.0, "lr": cfg.lr}
        started = time.monotonic()
        deadline = started + budget
        next_ckpt = started + max(cfg.checkpoint_seconds, 1)
        epoch = 0
        previous_threads = torch.get_num_threads()
        previous_deterministic = torch.are_deterministic_algorithms_enabled()
        if self.device.type == "cpu":
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
        try:
            # On the doubled fixture the held-out margin is positive by epoch 2
            # and negative again once the link loss sits near 0 (epoch 11, and
            # still negative at epoch 49). Stop the epoch loop when a pass
            # mean falls under 5% of chance, after at least 3 passes.
            chance_link = math.log(1.0 + max(cfg.negatives, 1))
            while (time.monotonic() < deadline) if budget > 0 else (epoch < cfg.epochs):
                order = torch.randperm(self.graph.n_edges, generator=shuffle)
                link_sum = 0.0
                link_batches = 0
                for start in range(0, self.graph.n_edges, batch):
                    if budget > 0:
                        now = time.monotonic()
                        if now >= deadline:
                            break
                        fraction = min((now - started) / budget, 0.999)
                        self._set_lr(cfg.lr * schedule.get_lr_multiplier(int(fraction * 100)))
                    stats = self._edge_step(order[start : start + batch])
                    link_sum += stats["link"]
                    link_batches += 1
                    if budget > 0 and time.monotonic() >= next_ckpt:
                        self._save_schedule_checkpoint(time.monotonic() - started, epoch, stats)
                        next_ckpt += max(cfg.checkpoint_seconds, 1)
                epoch += 1
                if budget == 0 and link_batches > 0 and epoch >= 3:
                    if link_sum / link_batches < 0.05 * chance_link:
                        break
            if budget > 0:
                self._save_schedule_checkpoint(time.monotonic() - started, epoch, stats)
            self.final_loss = stats["loss"]
            self.final_sigreg = self.sigreg_diagnostic()
        finally:
            torch.set_num_threads(previous_threads)
            torch.use_deterministic_algorithms(previous_deterministic)
        result: dict[str, float | int | None] = {
            "parameter_bytes": self.parameter_nbytes(),
            "sigreg_diagnostic": self.final_sigreg,
            "final_loss": self.final_loss,
            "final_link_loss": stats["link"],
            "chance_link_loss": math.log(1.0 + cfg.negatives),
            "total_steps": self.total_steps,
            "num_nodes": self.graph.num_nodes,
        }
        if announce:
            print(
                f"parameter_bytes={result['parameter_bytes']} "
                f"loss={self.final_loss:.8f} "
                f"sigreg_diagnostic={format_sigreg(self.final_sigreg)} "
                f"num_nodes={self.graph.num_nodes} "
                f"steps={self.total_steps}"
            )
        return result


def load_graph(cfg: V7Config, parquet_path: str, ontology_path: str, *, build_csr: bool = True) -> GraphTensors:
    """Load edges with predicate and time, and match ontology ids. Does not allocate a node table."""
    schema_names = set(pq.read_schema(parquet_path).names)
    read_cols = [col for col in ("subject_id", "object_id", "predicate", "t_epoch") if col in schema_names]
    table = pq.read_table(parquet_path, columns=read_cols or None)
    hospital = cfg.hospital_filter
    if hospital:
        mask_s = pc.match_substring(table.column("subject_id"), hospital)
        mask_o = pc.match_substring(table.column("object_id"), hospital)
        table = table.filter(pc.or_(mask_s, mask_o))
    edge_rel, edge_time = _edge_attributes(table, cfg.relation_buckets)
    subj = table.column("subject_id")
    obj = table.column("object_id")
    del table

    unique_nodes = pc.unique(pa.chunked_array(subj.chunks + obj.chunks))
    if unique_nodes.null_count:
        raise ValueError("external node IDs must not be null")
    # Arrow unique order is not a contract across versions. Sort in Arrow C++ so
    # node indices are identical across machines without building O(N) Python dicts.
    order_arr = pc.sort_indices(unique_nodes)
    sorted_nodes = pc.take(unique_nodes, order_arr)
    if pa.types.is_string(sorted_nodes.type):
        sorted_nodes = pc.cast(sorted_nodes, pa.large_string())

    src_raw = pc.index_in(subj, value_set=unique_nodes).to_numpy(zero_copy_only=False)
    dst_raw = pc.index_in(obj, value_set=unique_nodes).to_numpy(zero_copy_only=False)
    del subj, obj, unique_nodes

    n_nodes = len(sorted_nodes)
    order_np = order_arr.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    del order_arr
    inv_order = np.empty(n_nodes, dtype=np.int64)
    inv_order[order_np] = np.arange(n_nodes, dtype=np.int64)
    del order_np

    idx_dtype = np.int32 if (cfg.compact_graph_tensors and n_nodes < (1 << 31)) else np.int64
    src = torch.from_numpy(inv_order[src_raw].astype(idx_dtype, copy=False))
    del src_raw
    dst = torch.from_numpy(inv_order[dst_raw].astype(idx_dtype, copy=False))
    del dst_raw, inv_order

    onto_positions: list[int] = []
    onto_texts: list[str] = []
    if ontology_path and os.path.exists(ontology_path):
        onto = pq.read_table(ontology_path)
        onto_id_col = onto.column("node_id")
        ids = onto_id_col.to_pylist()
        texts = onto.column("text_payload").to_pylist() if "text_payload" in onto.schema.names else [""] * len(ids)
        # Filter sorted_nodes against the small ontology table instead of building an O(N) Python vocab dict.
        onto_lookup: dict[str, int] = {}
        if ids and n_nodes > 0:
            onto_set = pc.cast(onto_id_col.combine_chunks(), sorted_nodes.type)
            hit_indices = pc.indices_nonzero(pc.is_in(sorted_nodes, value_set=onto_set)).to_pylist()
            if hit_indices:
                hit_ids = pc.take(sorted_nodes, pa.array(hit_indices, type=pa.int64())).to_pylist()
                onto_lookup = {str(nid): int(pos) for nid, pos in zip(hit_ids, hit_indices, strict=True)}
        matched: dict[str, str] = {}
        for nid, text in zip(ids, texts, strict=False):
            if nid in onto_lookup:
                payload = "" if text is None else str(text)
                if nid in matched and matched[nid] != payload:
                    raise ValueError("conflicting ontology payloads for the same external node ID")
                matched[nid] = payload
        for nid in sorted(matched):
            onto_positions.append(onto_lookup[nid])
            onto_texts.append(matched[nid])
    positions = torch.tensor(onto_positions, dtype=torch.int64)
    bge = _load_bge_rows(cfg, onto_texts)
    return GraphTensors(
        _ArrowNodeIds(sorted_nodes),
        src,
        dst,
        positions,
        bge,
        edge_rel,
        edge_time,
        cfg.relation_buckets,
        build_csr=build_csr,
        compact=cfg.compact_graph_tensors,
    )


def format_sigreg(value: float) -> str:
    """Fixed decimal form for the SIGReg diagnostic."""
    return f"{float(value):.{_SIGREG_DECIMALS}f}"


def _lcg_u32(state: int) -> tuple[int, int]:
    """Numerical Recipes LCG. Same uint32 stream on every platform."""
    state = (1664525 * (state & 0xFFFFFFFF) + 1013904223) & 0xFFFFFFFF
    return state, state


def lcg_normal(numel: int, seed: int) -> torch.Tensor:
    """Box-Muller N(0, 1) samples rounded to float32.

    The LCG stream is integer. ``math`` is only used on those exact dyadics,
    then each sample is packed to float32.
    """
    native = native_graph.lcg_samples(numel, seed, normal=True)
    if native is not None:
        return torch.from_numpy(native.to_numpy().copy())
    state = int(seed) & 0xFFFFFFFF
    values: list[float] = []
    while len(values) < numel:
        state, raw_u = _lcg_u32(state)
        state, raw_v = _lcg_u32(state)
        u1 = ((raw_u >> 8) + 1) / 16777216.0
        u2 = (raw_v >> 8) / 16777216.0
        radius = math.sqrt(-2.0 * math.log(u1))
        angle = 2.0 * math.pi * u2
        values.append(_f32(radius * math.cos(angle)))
        values.append(_f32(radius * math.sin(angle)))
    return torch.tensor(values[:numel], dtype=torch.float32)


def lcg_uniform_signed(numel: int, seed: int) -> torch.Tensor:
    """Float32 values in (-1, 1) on exact dyadics. No libm and no torch RNG."""
    native = native_graph.lcg_samples(numel, seed, normal=False)
    if native is not None:
        return torch.from_numpy(native.to_numpy().copy())
    state = int(seed) & 0xFFFFFFFF
    values: list[float] = []
    for _ in range(numel):
        state, raw = _lcg_u32(state)
        magnitude = (raw >> 9) & 0x7FFFFF
        sign = -1.0 if (raw & 1) else 1.0
        values.append(sign * (magnitude / 8388608.0))
    return torch.tensor(values, dtype=torch.float32)


def _f32(value: float) -> float:
    """Round to float32 with round-ties-to-even."""
    rounded: float = struct.unpack("f", struct.pack("f", float(value)))[0]
    return rounded


def _cos_f32(angle: float) -> float:
    """Taylor cosine after range reduction. Same bits on every IEEE platform."""
    pi = 3.1415927410125732  # float32 pi
    two_pi = _f32(2.0 * pi)
    reduced = _f32(angle)
    turns = math.floor((reduced + pi) / two_pi)
    reduced = _f32(reduced - _f32(turns * two_pi))
    square = _f32(reduced * reduced)
    term = 1.0
    acc = 1.0
    sign = -1.0
    for k in range(1, 10):
        term = _f32(term * square / _f32(float((2 * k - 1) * (2 * k))))
        acc = _f32(acc + _f32(sign * term))
        sign = -sign
    return acc


def _sin_f32(angle: float) -> float:
    pi = 3.1415927410125732
    return _cos_f32(_f32(angle - _f32(pi / 2.0)))


def _sqrt_f32(value: float) -> float:
    """Float32 square root from an integer seed plus Newton steps."""
    value = _f32(value)
    if value <= 0.0:
        return 0.0
    bits = struct.unpack("I", struct.pack("f", value))[0]
    guess_bits = ((bits >> 1) + (127 << 22)) & 0xFFFFFFFF
    guess: float = struct.unpack("f", struct.pack("I", guess_bits))[0]
    for _ in range(5):
        guess = _f32(_f32(0.5 * guess) + _f32(value / _f32(2.0 * guess)))
    return guess


def _exp_f32(value: float) -> float:
    value = _f32(value)
    term = 1.0
    acc = 1.0
    for k in range(1, 18):
        term = _f32(term * value / _f32(float(k)))
        acc = _f32(acc + term)
    return acc


def _matmul_f32(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """(n, k) @ (k, m) in sequential float32. Same bits on arm64 and x86."""
    left_rows = left.detach().float().cpu().tolist()
    right_rows = right.detach().float().cpu().tolist()
    width = len(right_rows[0])
    depth = len(right_rows)
    out: list[list[float]] = []
    for row in left_rows:
        acc_row: list[float] = []
        for col in range(width):
            acc = 0.0
            for k in range(depth):
                acc = _f32(acc + _f32(float(row[k]) * float(right_rows[k][col])))
            acc_row.append(acc)
        out.append(acc_row)
    return torch.tensor(out, dtype=torch.float32)


def parameter_nbytes(module: nn.Module) -> int:
    """Bytes of trainable (and frozen) parameters. Buffers are not counted."""
    total = 0
    for param in module.parameters():
        total += int(param.numel()) * int(param.element_size())
    return total


def _unit_directions(dim: int, num_slices: int, seed: int) -> list[list[float]]:
    flat = lcg_uniform_signed(dim * num_slices, seed=int(seed) + 99).tolist()
    directions: list[list[float]] = []
    for slice_index in range(num_slices):
        values = [_f32(float(flat[row * num_slices + slice_index])) for row in range(dim)]
        acc = 0.0
        for value in values:
            acc = _f32(acc + _f32(value * value))
        norm = _sqrt_f32(acc) if acc > 0.0 else 1.0
        directions.append([_f32(value / norm) for value in values])
    return directions


def _sigreg_grid(n_points: int, t_max: float) -> tuple[list[float], list[float], list[float]]:
    dt = _f32(t_max / float(n_points - 1))
    ts = [_f32(float(index) * dt) for index in range(n_points)]
    phis: list[float] = []
    weights: list[float] = []
    for index, tee in enumerate(ts):
        trap = dt if index == 0 or index == n_points - 1 else _f32(2.0 * dt)
        phi = _exp_f32(_f32(-0.5 * _f32(tee * tee)))
        phis.append(phi)
        weights.append(_f32(trap * phi))
    return ts, phis, weights


def _epps_rows(
    rows: list[list[float]],
    seed: int,
    num_slices: int = _SIGREG_SLICES,
    n_points: int = _SIGREG_POINTS,
    t_max: float = _SIGREG_T_MAX,
) -> float:
    """Sliced Epps-Pulley in sequential float32. Same bits on arm64 and x86."""
    count = len(rows)
    dim = len(rows[0])
    ts, phis, weights = _sigreg_grid(n_points, t_max)
    directions = _unit_directions(dim, num_slices, seed)
    slice_total = 0.0
    for direction in directions:
        projections: list[float] = []
        for row in rows:
            acc = 0.0
            for dim_index, value in enumerate(row):
                acc = _f32(acc + _f32(value * direction[dim_index]))
            projections.append(acc)
        slice_acc = 0.0
        for tee, phi, weight in zip(ts, phis, weights, strict=True):
            cos_acc = 0.0
            sin_acc = 0.0
            for projection in projections:
                phase = _f32(projection * tee)
                cos_acc = _f32(cos_acc + _cos_f32(phase))
                sin_acc = _f32(sin_acc + _sin_f32(phase))
            cos_mean = _f32(cos_acc / float(count))
            sin_mean = _f32(sin_acc / float(count))
            gap = _f32(cos_mean - phi)
            err = _f32(_f32(gap * gap) + _f32(sin_mean * sin_mean))
            slice_acc = _f32(slice_acc + _f32(err * weight))
        slice_total = _f32(slice_total + _f32(slice_acc * float(count)))
    return _f32(slice_total / float(len(directions)))


def isotropic_gaussian_distance(
    embeddings: torch.Tensor,
    *,
    num_slices: int = _SIGREG_SLICES,
    n_points: int = _SIGREG_POINTS,
    t_max: float = _SIGREG_T_MAX,
    seed: int = 0,
) -> torch.Tensor:
    """Paper SIGReg statistic: mean sliced Epps-Pulley distance to N(0, I).

    Matches ``lejepa.univariate.EppsPulley`` (t in [0, t_max], trapezoid weights
    folded across zero, Gaussian window phi(t)=exp(-t^2/2), statistic times N)
    averaged over ``num_slices`` unit directions. No pre-whitening: whitening
    would hide a failure to match N(0, I). Smaller is closer to the isotropic
    Gaussian. Directions are seeded so the A/B column is reproducible.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be (N, D), got {tuple(embeddings.shape)}")
    n, dim = embeddings.shape
    if n < 1 or dim < 1:
        raise ValueError(f"embeddings must be non-empty, got {tuple(embeddings.shape)}")
    if n_points % 2 == 0 or n_points < 3:
        raise ValueError("n_points must be odd and at least 3")
    if n <= _SEQUENTIAL_EVAL_ROWS:
        # Evaluation only. The result is a leaf tensor, not on any backward path.
        rows = [[_f32(float(item)) for item in row] for row in embeddings.detach().float().cpu().tolist()]
        stable = _epps_rows(rows, int(seed), num_slices, n_points, t_max)
        return torch.tensor(stable, dtype=torch.float32)
    return _sigreg_torch(
        embeddings,
        num_slices=num_slices,
        n_points=n_points,
        t_max=t_max,
        seed=seed,
    )


def _sigreg_torch(
    embeddings: torch.Tensor,
    *,
    num_slices: int = _SIGREG_SLICES,
    n_points: int = _SIGREG_POINTS,
    t_max: float = _SIGREG_T_MAX,
    seed: int = 0,
) -> torch.Tensor:
    """Differentiable sliced Epps-Pulley, unwhitened. Used when ``sigreg_lambda > 0`` and for large evaluations."""
    z = embeddings.float()
    n, dim = z.shape
    device = z.device
    t = torch.linspace(0.0, t_max, n_points, device=device, dtype=torch.float32)
    dt = t_max / (n_points - 1)
    trap = torch.full((n_points,), 2.0 * dt, device=device)
    trap[0] = dt
    trap[-1] = dt
    phi = torch.exp(-0.5 * t.square())
    weights = trap * phi

    raw = lcg_uniform_signed(dim * num_slices, seed=int(seed) + 99).view(dim, num_slices)
    columns: list[list[float]] = []
    for slice_index in range(num_slices):
        values = [float(item) for item in raw[:, slice_index].tolist()]
        acc = 0.0
        for value in values:
            acc = _f32(acc + _f32(value * value))
        norm = _f32(math.sqrt(acc)) if acc > 0.0 else 1.0
        columns.append([_f32(value / norm) for value in values])
    directions = torch.tensor(columns, dtype=torch.float32).transpose(0, 1).to(device)

    projected = z @ directions
    phases = projected.unsqueeze(-1) * t.view(1, 1, -1)
    cos_mean = torch.cos(phases).mean(dim=0)
    sin_mean = torch.sin(phases).mean(dim=0)
    err = (cos_mean - phi.view(1, -1)).square() + sin_mean.square()
    per_slice = (err * weights.view(1, -1)).sum(dim=-1) * float(n)
    return per_slice.mean()


def project_frozen_bge(raw: torch.Tensor, latent_dim: int, seed: int) -> torch.Tensor:
    """One-shot map from BGE rows to latent_dim. The map is not a parameter."""
    if raw.ndim != 2:
        raise ValueError(f"BGE cache must be (n_ontology, bge_dim), got {tuple(raw.shape)}")
    mapping = lcg_uniform_signed(int(raw.shape[1]) * latent_dim, seed=int(seed) + 3).view(raw.shape[1], latent_dim)
    # Column norms in sequential float32 so the frozen map matches across CPUs.
    normalized: list[torch.Tensor] = []
    for col in range(latent_dim):
        acc = 0.0
        values = mapping[:, col].tolist()
        for value in values:
            acc = _f32(acc + _f32(float(value) * float(value)))
        norm = _sqrt_f32(acc) if acc > 0.0 else 1.0
        scaled = [_f32(float(value) / norm) for value in values]
        normalized.append(torch.tensor(scaled, dtype=torch.float32))
    mapping = torch.stack(normalized, dim=1)
    source = raw.float().cpu()
    if source.shape[0] * latent_dim <= 8192:
        return _matmul_f32(source, mapping)
    return source @ mapping


def _predicate_bucket(text: str, buckets: int) -> int:
    """Stable bucket for a predicate string. Independent of Python's hash salt."""
    acc = 0
    for byte in text.encode("utf-8"):
        acc = (acc * 131 + byte) & 0x7FFFFFFFFFFFFFFF
    return acc % buckets


def _edge_attributes(table: pa.Table, buckets: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Relation bucket and time in ``[0, 1]`` for each edge, in table order."""
    n_edges = table.num_rows
    if "predicate" in table.schema.names and n_edges > 0:
        # Hash each distinct predicate once, then index. No per-edge Python loop.
        encoded = pc.dictionary_encode(pc.fill_null(table.column("predicate").cast(pa.string()), "")).combine_chunks()
        lookup = torch.tensor(
            [_predicate_bucket(str(item), buckets) for item in encoded.dictionary.to_pylist()],
            dtype=torch.int64,
        )
        codes = encoded.indices.to_numpy(zero_copy_only=False).astype("int64", copy=False)
        rel = lookup[torch.from_numpy(codes)]
    else:
        rel = torch.zeros(n_edges, dtype=torch.int64)
    if "t_epoch" in table.schema.names and n_edges > 0:
        column = table.column("t_epoch").to_numpy(zero_copy_only=False).astype("float64", copy=True)
        raw = torch.from_numpy(column)
        finite = torch.isfinite(raw)
        if bool(finite.any()):
            lo = raw[finite].min()
            hi = raw[finite].max()
        else:
            lo = torch.zeros((), dtype=raw.dtype)
            hi = torch.ones((), dtype=raw.dtype)
        span = torch.clamp(hi - lo, min=1.0)
        norm = torch.where(finite, (raw - lo) / span, torch.zeros_like(raw))
        times = norm.to(torch.float32)
    else:
        times = torch.zeros(n_edges, dtype=torch.float32)
    return rel, times


def _bge_cache_identity(cfg: V7Config, texts: list[str]) -> dict[str, object]:
    """Content/order and encoder recipe, without storing raw ontology text."""
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return {
        "schema": "jcube-bge-cache-v2",
        "text_sha256": digest.hexdigest(),
        "n_matched": len(texts),
        "bge_model": cfg.bge_model,
        "revision": cfg.bge_revision,
        "max_length": cfg.bge_max_length,
        "pooling": "last_hidden_state_cls_float32_v1",
    }


def _bge_cache_path(cfg: V7Config, identity: dict[str, object]) -> Path:
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return Path(cfg.bge_cache_dir or str(Path(cfg.artifact_dir) / ".bge-cache")) / (key + ".pt")


def _write_bge_cache(cfg: V7Config, texts: list[str], encoded: torch.Tensor) -> None:
    identity = _bge_cache_identity(cfg, texts)
    target = _bge_cache_path(cfg, identity)
    if encoded.ndim != 2 or encoded.shape[0] != len(texts) or encoded.shape[1] < 1:
        raise ValueError("BGE encoder returned an invalid row shape")
    if not bool(torch.isfinite(encoded).all()):
        raise ValueError("BGE encoder returned non-finite rows")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=target.stem + ".", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            rows = encoded.detach().float().cpu().contiguous()
            checksum = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
            torch.save({"identity": identity, "embeddings": rows, "embedding_sha256": checksum}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)


def _load_bge_rows(cfg: V7Config, texts: list[str]) -> torch.Tensor | None:
    """Only reuse complete content-addressed caches for an immutable encoder revision."""
    if not texts:
        return None
    # Resolve floating Hugging Face refs before consulting the cache. Pilots pin
    # an explicit commit so offline runs have no network dependency here.
    import re
    from dataclasses import replace

    if cfg.bge_model != "fixture" and not re.fullmatch(r"[0-9a-f]{40}", cfg.bge_revision):
        from huggingface_hub import HfApi

        revision = HfApi().model_info(cfg.bge_model, revision=cfg.bge_revision).sha
        if not revision:
            raise ValueError("cannot resolve immutable BGE model revision")
        cfg = replace(cfg, bge_revision=revision)
    identity = _bge_cache_identity(cfg, texts)
    path = _bge_cache_path(cfg, identity)
    if path.exists():
        try:
            payload = torch.load(path, weights_only=True, map_location="cpu")
            rows = payload["embeddings"]
            if (
                payload["identity"] == identity
                and isinstance(rows, torch.Tensor)
                and rows.ndim == 2
                and rows.shape[0] == len(texts)
                and rows.shape[1] > 0
                and bool(torch.isfinite(rows).all())
                and payload.get("embedding_sha256") == hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest()
            ):
                print(f"bge_cache=hit key={path.stem} rows={len(texts)} revision={cfg.bge_revision}", flush=True)
                return rows.float()
        except (OSError, EOFError, RuntimeError, ValueError, TypeError, KeyError, pickle.UnpicklingError):
            pass
    print(f"bge_cache=miss key={path.stem} rows={len(texts)} revision={cfg.bge_revision}", flush=True)
    encoded = _encode_bge(cfg, texts)
    _write_bge_cache(cfg, texts, encoded)
    return encoded.float().cpu()


def _encode_bge(cfg: V7Config, texts: list[str]) -> torch.Tensor:
    """CLS embeddings from the configured BGE model. Used only when the cache is absent."""
    from transformers import AutoModel, AutoTokenizer

    device = torch.device(cfg.device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.bge_model, revision=cfg.bge_revision)
    model = AutoModel.from_pretrained(cfg.bge_model, revision=cfg.bge_revision).to(device).eval()
    rows: list[torch.Tensor] = []
    step = max(cfg.bge_batch_size, 1)
    for start in range(0, len(texts), step):
        batch = texts[start : start + step]
        tokens = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.bge_max_length,
        ).to(device)
        with torch.no_grad():
            hidden = model(**tokens).last_hidden_state[:, 0, :]
        rows.append(hidden.float().cpu())
    del model, tokenizer
    return torch.cat(rows, dim=0)


def _config_from_args(args: argparse.Namespace) -> V7Config:
    cfg = V7Config(
        epochs=args.epochs,
        hospital_filter=args.hospital_filter,
        artifact_dir=args.artifact_dir,
        device=args.device,
        batch_size=args.batch_size,
    )
    if args.config:
        overrides = json.loads(args.config)
        for key, value in overrides.items():
            if key == "pipeline" or not hasattr(cfg, key):
                # The LAN job blob also carries V6 keys (use_compile, tgn_on_gpu).
                continue
            setattr(cfg, key, value)
    return cfg


def write_hospital_fixture(root: str | os.PathLike[str], extra_patients: int = 0) -> tuple[str, str, str]:
    """Tiny hospital tables shared with ``TestPostOntologyTrain``.

    Five edges, ontology codes ``CODE_A`` and ``CODE_ABSENT``, and a
    precomputed BGE cache with one matched row. Extra patients are instance
    nodes tied to ``HOSP/h1`` and ``CODE_A``, so the ontology match stays 1.
    """
    root_path = Path(root)
    subjects = ["HOSP/p1", "HOSP/p1", "HOSP/p2", "HOSP/p2", "HOSP/p3"]
    predicates = ["HAS_H", "HAS_CODE", "HAS_H", "HAS_CODE", "HAS_CODE"]
    objects = ["HOSP/h1", "CODE_A", "HOSP/h1", "CODE_A", "CODE_A"]
    times = [
        1_700_000_000.0,
        1_700_000_100.0,
        1_700_000_200.0,
        1_700_000_300.0,
        1_700_000_400.0,
    ]
    numbers = [1.5, 0.0, 2.5, 0.0, 3.0]
    for i in range(extra_patients):
        subjects.extend([f"HOSP/x{i}", f"HOSP/x{i}"])
        predicates.extend(["HAS_H", "HAS_CODE"])
        objects.extend(["HOSP/h1", "CODE_A"])
        times.extend([1_700_000_500.0 + i, 1_700_000_600.0 + i])
        numbers.extend([1.0, 0.0])

    edges = pa.table(
        {
            "subject_id": subjects,
            "predicate": predicates,
            "object_id": objects,
            "t_epoch": times,
            "numeric_value": numbers,
        }
    )
    root_path.mkdir(parents=True, exist_ok=True)
    parquet_path = root_path / "graph.parquet"
    pq.write_table(edges, parquet_path)
    onto = pa.table(
        {
            "node_id": ["CODE_A", "CODE_ABSENT"],
            "entity_type": ["CODE", "CODE"],
            "text_payload": ["<CODE> DS=alpha", "<CODE> DS=missing"],
        }
    )
    ontology_path = root_path / "ontology.parquet"
    pq.write_table(onto, ontology_path)

    hospital = "HOSP"
    art = root_path / f"art-{hospital}"
    art.mkdir(parents=True, exist_ok=True)
    _write_bge_cache(
        V7Config(bge_model="fixture", artifact_dir=str(art)),
        ["<CODE> DS=alpha"],
        lcg_uniform_signed(8, seed=0).view(1, 8),
    )
    # The shared fixture also exercises the unchanged V6 cache contract.
    torch.save(lcg_uniform_signed(8, seed=0).view(1, 8), art / "ontology_bge_embeddings.pt")
    (art / "ontology_bge_meta.json").write_text('{"n_matched": 1, "bge_model": "fixture"}')
    return str(parquet_path), str(ontology_path), hospital


# Cap. The epoch loop returns earlier once mean link loss is under 5% of chance.
_FIXTURE_EPOCHS = 50


def _fixture_config(root: str | os.PathLike[str]) -> V7Config:
    """The doubled-fixture config. CPU, seed 42, ``_FIXTURE_EPOCHS`` passes over the edges."""
    return V7Config(
        latent_dim=32,
        bge_hidden_dim=8,
        batch_size=4,
        epochs=_FIXTURE_EPOCHS,
        hospital_filter="HOSP",
        artifact_dir=str(Path(root) / "art"),
        device="cpu",
        seed=42,
        bge_model="fixture",
    )


def run_doubled_fixture_probe(root: str | os.PathLike[str]) -> dict[str, float | int | None]:
    """Train the doubled fixture on CPU and score it before and after.

    Parameter bytes are read from the live module at 5 nodes and at 10 nodes.
    The link AUC pair comes from ``v7_quality.evaluate_trainer`` on the same
    trainer, init then trained. The learning gate also reports the mean over
    predefined seeds 42-46, with individual results retained. No expected value
    is substituted for a measurement.
    """
    from event_jepa_cube.v7_quality import evaluate_trainer

    root_path = Path(root)
    base_parquet, base_ontology, _hospital = write_hospital_fixture(root_path / "base", extra_patients=0)
    base = V7Trainer(_fixture_config(root_path / "base"), base_parquet, base_ontology)
    extra = base.graph.num_nodes
    doubled_parquet, doubled_ontology, _hospital = write_hospital_fixture(root_path / "doubled", extra_patients=extra)
    doubled = V7Trainer(_fixture_config(root_path / "doubled"), doubled_parquet, doubled_ontology)
    if doubled.graph.num_nodes != base.graph.num_nodes * 2:
        raise RuntimeError(f"doubled fixture has {doubled.graph.num_nodes} nodes, expected {base.graph.num_nodes * 2}")
    if doubled.parameter_nbytes() != base.parameter_nbytes():
        raise RuntimeError(f"parameter bytes grew from {base.parameter_nbytes()} to {doubled.parameter_nbytes()}")
    before = evaluate_trainer(doubled)
    result = doubled.train(announce=False)
    after = evaluate_trainer(doubled)
    result["init_link_auc"] = float(before["link_auc"])
    result["trained_link_auc"] = float(after["link_auc"])
    # External hashing changes the old fixture-specific index mapping. Retain
    # every measured point; use the predefined pilot seeds for the learning gate.
    from dataclasses import replace

    by_seed: list[dict[str, float | int]] = [
        {"seed": 42, "init_link_auc": float(before["link_auc"]), "trained_link_auc": float(after["link_auc"])}
    ]
    for seed in (43, 44, 45, 46):
        trial = V7Trainer(replace(_fixture_config(root_path / "doubled"), seed=seed), doubled_parquet, doubled_ontology)
        initial = evaluate_trainer(trial)
        trial.train(announce=False)
        trained = evaluate_trainer(trial)
        by_seed.append(
            {"seed": seed, "init_link_auc": float(initial["link_auc"]), "trained_link_auc": float(trained["link_auc"])}
        )
    result["quality_seed_count"] = len(by_seed)
    result["mean_init_link_auc"] = sum(float(row["init_link_auc"]) for row in by_seed) / len(by_seed)
    result["mean_trained_link_auc"] = sum(float(row["trained_link_auc"]) for row in by_seed) / len(by_seed)
    (root_path / "fixture_quality_by_seed.json").write_text(json.dumps(by_seed, indent=2))
    print(
        f"fixture_parameter_bytes={result['parameter_bytes']} "
        f"fixture_num_nodes={result['num_nodes']} "
        f"fixture_steps={result['total_steps']} "
        f"fixture_loss={result['final_loss']:.8f}"
    )
    print(f"fixture_init_link_auc={result['init_link_auc']:.8f}")
    print(f"fixture_trained_link_auc={result['trained_link_auc']:.8f}")
    print(f"fixture_mean_init_link_auc={result['mean_init_link_auc']:.8f}")
    print(f"fixture_mean_trained_link_auc={result['mean_trained_link_auc']:.8f}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the inductive v7 temporal link encoder")
    parser.add_argument("--db", default="", help="DuckDB 2.0 file. Types and constraints become the graph.")
    parser.add_argument("--source-namespace", default="", help="Stable tenant/source identity for --db materialization")
    parser.add_argument("--parquet-path", default="")
    parser.add_argument("--ontology-path", default="")
    parser.add_argument("--artifact-dir", default="artifacts/tkg-v7")
    parser.add_argument("--hospital-filter", default="")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--config", default="", help="JSON overrides for V7Config")
    args = parser.parse_args(argv)
    if not args.db and (not args.parquet_path or not args.ontology_path):
        parser.error("pass --db, or both --parquet-path and --ontology-path")
    blob = json.loads(args.config) if args.config else {}
    # CPU fixture check first: flat parameter bytes and the init/trained link AUC pair.
    run_doubled_fixture_probe(Path(args.artifact_dir) / "fixture-probe")
    if blob.get("fixture_probe_only"):
        return
    if args.db:
        from event_jepa_cube.generic_materialize import materialize_generic

        produced = materialize_generic(
            args.db, Path(args.artifact_dir) / "from-database", source_namespace=args.source_namespace or None
        )
        parquet_path = produced.edges_path
        ontology_path = produced.ontology_path
    else:
        parquet_path = args.parquet_path
        ontology_path = args.ontology_path
    cfg = _config_from_args(args)
    trainer = V7Trainer(cfg, parquet_path, ontology_path)
    from event_jepa_cube.v7_quality import evaluate_sample, format_sample, save_encoder

    print("sample_stage=init")
    print(format_sample(evaluate_sample(trainer)))
    result = trainer.train(announce=False)
    encoder_path = Path(cfg.artifact_dir) / "encoder.pt"
    save_encoder(trainer, encoder_path)
    print(f"encoder_path={encoder_path}")
    print("sample_stage=trained")
    print(format_sample(evaluate_sample(trainer)))
    print(f"hospital_parameter_bytes={result['parameter_bytes']}")
    print(f"hospital_sigreg_diagnostic={result['sigreg_diagnostic']:.8f}")
    print(f"hospital_loss={result['final_loss']:.8f}")
    print(f"hospital_chance_link_loss={result['chance_link_loss']:.8f}")
    print(f"hospital_num_nodes={result['num_nodes']}")


if __name__ == "__main__":
    main()
