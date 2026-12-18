"""V6.2 Dense Temporal JEPA pipeline — Temporal Graph world model.

Builds on V5's 35.2M-node / 165M-edge healthcare TKG. Key changes from V5:
    - REMOVES all auxiliary topological losses (edge_type_pred, link_pred,
      temporal_ord, contrastive, dgi, dense_ctx, VICReg variance hinge)
    - ADDS Dense Temporal Lookahead: predict EMA representation of EACH future
      event individually, conditioned on context + time query
    - ADDS Weak-SIGReg: off-diagonal covariance penalty only (no variance hinge)
    - ADDS NumericEncoder: xVal-style Fourier encoding for billing amounts,
      quantities (VL_TOTAL etc.) — lost as text in V5
    - 2-phase curriculum (foundation without TGN, temporal with TGN)
    - latent_dim=128, edge_feat_dim=112 (64 pred + 16 time + 32 numeric)
    - V5 epoch 1 warm-start: pad 64-dim with zeros to 128-dim

Loss function:
    L = L_dense_lookahead + lambda * L_weak_sigreg

That's it. Two terms. Everything else is architectural.

Output contract:
    - (num_nodes, 128) tensor saved as node_embeddings.pt
    - node_vocab_sample.json for lightweight inspection
    - optional node_vocab_full.json for exact downstream symbol alignment

Usage:
    modal run --detach event_jepa_cube/scale_pipeline_v6.py --action full
    modal run --detach event_jepa_cube/scale_pipeline_v6.py --action train
    modal run event_jepa_cube/scale_pipeline_v6.py --action materialize
    modal run event_jepa_cube/scale_pipeline_v6.py --action train --config '{"epochs":3}'
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, TypedDict, cast

try:
    import modal
except ImportError:
    from event_jepa_cube.train_local import _install_modal_stub

    _install_modal_stub()
    import modal

if TYPE_CHECKING:
    import torch


class MaterializeStats(TypedDict):
    n_edges: int
    edge_file_mb: float
    edge_time_s: float
    n_ontology_nodes: int
    ontology_file_mb: float
    ontology_time_s: float


class TrainResult(TypedDict):
    total_steps: int
    final_loss: float | None
    final_dense_loss: float | None
    final_sigreg_loss: float | None
    train_time_s: float
    num_nodes: int
    num_edges: int
    num_predicates: int
    latent_dim: int
    epochs: int
    gps_layers: int


try:
    import duckdb
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
except ImportError:
    duckdb = None  # type: ignore
    pa = None  # type: ignore
    pc = None  # type: ignore
    pq = None  # type: ignore


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class V6Config:
    """All hyperparameters centralized for V6.2 Dense Temporal JEPA."""

    version: str = "v6.2"
    graph_mode: str = "temporal_graph"

    # Dimensions — 128 for single A100-80GB
    latent_dim: int = 128
    time_dim: int = 16
    numeric_dim: int = 32
    edge_feat_dim: int = 112  # pred_emb(64) + time(16) + numeric(32)
    pred_emb_dim: int = 64  # predicate embedding dimension for edge features
    rwse_dim: int = 16
    lappe_dim: int = 0  # disabled in V6 (simplification)

    # NumericEncoder
    numeric_n_frequencies: int = 16

    # GraphGPS
    gps_layers: int = 3
    gps_heads: int = 8
    gps_ffn_mult: int = 4
    gps_dropout: float = 0.1

    # GatedGCN
    gcn_bn: bool = True

    # TGN Memory
    tgn_dim: int = 64
    tgn_msg_dim: int = 64

    # Training
    batch_size: int = 512  # per GPU (effective = batch_size * num_gpus with DDP)
    epochs: int = 5  # V6.1: 5 full epochs > 10 subsampled epochs
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    emb_lr_mult: float = 10.0
    emb_momentum: float = 0.0
    emb_weight_decay: float = 0.0

    # EMA
    ema_tau_start: float = 0.996
    ema_tau_end: float = 0.9999

    # Dense Temporal Lookahead
    lookahead_steps: int = 5
    lookahead_decay: float = 0.8
    # "cross_entity": legacy V6.2 objective — batch seeds sorted by time, seed i
    #   predicts seed i+k's EMA representation (seeds are unrelated entities).
    # "same_entity": time-cutoff objective — online encoder sees only edges up
    #   to a per-batch cutoff t_c, and each seed predicts its OWN full-history
    #   EMA representation at dt = t_last - t_c. Causal and entity-grounded.
    lookahead_mode: str = "cross_entity"

    # Dense Temporal Predictor
    predictor_hidden_mult: int = 2

    # Weak-SIGReg
    sigreg_lambda: float = 0.04  # lambda for L_weak_sigreg

    # BGE-M3
    bge_model: str = "BAAI/bge-m3"
    bge_hidden_dim: int = 1024
    bge_max_length: int = 128
    bge_batch_size: int = 128

    # Encoder name for compatibility
    encoder_model: str = "BAAI/bge-m3"

    # Data paths
    parquet_path: str = "/data/jcube_graph_v6.parquet"
    ontology_path: str = "/data/ontology_nodes.parquet"
    artifact_dir: str = "/root/jepa-artifacts/tkg-v6.2"
    v5_artifact_dir: str = "/root/jepa-artifacts/tkg-v5"
    v6_artifact_dir: str = "/root/jepa-artifacts/tkg-v6"  # for warm-start from V6 epoch 3
    export_full_node_vocab: bool = False
    full_node_vocab_filename: str = "node_vocab_full.json"
    disable_warm_start: bool = False

    # AMP
    use_amp: bool = True
    amp_dtype: str = "bfloat16"

    # Workers
    num_workers: int = 8  # V6.1: more workers to saturate 4-GPU pipeline
    prefetch_factor: int = 4  # V6.1: deeper prefetch queue

    # Optional subgraph scope filter (domain-agnostic; hospital_filter kept as alias)
    scope_filter: str = ""  # e.g. "tenant_a" or "GHO-BRADESCO" — empty = all scopes
    hospital_filter: str = ""  # legacy alias for scope_filter
    tgn_from_epoch: int = 2  # V6.1: TGN on from epoch 2 (full epochs = faster convergence)

    def __post_init__(self) -> None:
        if self.scope_filter and not self.hospital_filter:
            self.hospital_filter = self.scope_filter
        elif self.hospital_filter and not self.scope_filter:
            self.scope_filter = self.hospital_filter

    @property
    def effective_scope_filter(self) -> str:
        """Return the active scope/tenant filter even if mutated after construction."""
        return self.scope_filter or self.hospital_filter

    # DDP (V6.1) & SharedGraphStore zero-copy multi-rank loading (TD-010)
    use_ddp: bool = True
    num_gpus: int = 4
    use_shared_graph_store: bool = True
    shared_graph_dir: str = ""  # empty = node-local temp dir shared by local DDP ranks
    use_compile: bool = True  # torch.compile on encoders
    tgn_on_gpu: bool = True  # H200 has 141GB — TGN memory fits on GPU

    # Logging
    log_every: int = 100  # V6.1: more steps/epoch, log less frequently

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, s: str) -> V6Config:
        return cls(**json.loads(s))


@dataclass
class CurriculumPhase:
    """Progressive training curriculum phase (V6: 2 phases only)."""

    name: str
    epoch_start: int
    epoch_end: int  # exclusive
    num_neighbors: list[int]
    tgn_enabled: bool = False
    node_sample_frac: float = 1.0


# V6 curriculum: 2 phases (foundation without TGN, temporal with TGN)
# Same two losses the entire time. Only change is TGN activation.
CURRICULUM_PHASES_V6: list[CurriculumPhase] = [
    CurriculumPhase(
        name="foundation",
        epoch_start=0,
        epoch_end=2,
        num_neighbors=[15, 10],
        tgn_enabled=False,
        node_sample_frac=1.0,  # V6.1: FULL epochs, no subsampling
    ),
    CurriculumPhase(
        name="temporal",
        epoch_start=2,
        epoch_end=5,
        num_neighbors=[15, 10, 5],
        tgn_enabled=True,
        node_sample_frac=1.0,  # V6.1: FULL epochs, no subsampling
    ),
]


# ---------------------------------------------------------------------------
# Timestamp priority for picking the best temporal column per table
# ---------------------------------------------------------------------------

TIMESTAMP_PRIORITY = [
    "DH_CADASTRO",
    "DH_REALIZACAO",
    "DH_INICIO",
    "DH_FIM",
    "DH_ATUALIZACAO",
    "DT_INTER",
    "DT_ALTA",
    "DT_NASC",
]

# Instance entity types get source_db prefix to avoid cross-hospital ID collisions.
# Ontology types (codes, categories, procedures) stay global.
INSTANCE_TYPES = {
    "PACIENTE",
    "INTERNACAO",
    "BENEFICIARIO",
    "FATURA",
    "PESSOA",
    "ORCAMENTO",
    "HOSPITAL",
    "COOPERADO",
    "EVOLUCAO",
    "COTACAO",
    "TERCEIRO",
    "RELATORIO",
    "AUDITORIA",
    "LEITO",
    "MEDICO",
    "RH",
    "LOGIN",
    "ACESSO",
    "PERMISSAO",
    "TICKETS",
    "LOG",
    "STATUS",
    "CONTROLE",
    "CAPTA",
    "PS",
    "ITEM",
    "AVEXAME",
    "AVESP",
    "ENVIO",
    "NEGOCIACAO",
    "OXITERAPIA",
    "VISITA",
    "FEEDBACK",
    "PROTOCOLO",
    "INTERACAO",
    "PRODUTO",
    "RESPOSTA",
    "QUESTIONARIO",
    "EQPMULTI",
    "CAMPO",
    "HISTORICO",
    "LOCALIZACAO",
    "DADO",
    "CONTATO",
    "ENDERECO",
    "TELEFONE",
    "EMAIL",
    "MENSAGEM",
    "ARQUIVO",
    "ARQ",
    "ANEXO",
    "EQUIPE",
    "SOLICITACAO",
    "DATA",
    "HEMOTERAPIA",
    "PREV",
    "PRE",
    "LANCAMENTO",
    "PARCELA",
    "CONTEXTO",
    "AUXILIAR",
    "SAIDAPRODS",
}

_TS_TYPES = {"TIMESTAMP", "TIMESTAMP WITH TIME ZONE", "DATE", "DATETIME", "TIMESTAMPTZ"}

# Numeric column extraction priority per table. Order is load-bearing:
# a table with several numeric columns always contributes the same one
# (totals before components, values before quantities). Iterating a set here
# would make the materialized graph depend on per-process hash randomization.
NUMERIC_PRIORITY: tuple[str, ...] = (
    "VL_TOTAL",
    "VL_COBRADO",
    "VL_UNITARIO",
    "VL_GLOSA",
    "VL_GLOSA_FECHAMENTO",
    "NR_QTD_GLOSADO",
    "NR_QTD",
)


_GENERIC_NUMERIC_PRIORITY: tuple[str, ...] = (
    "total_amount",
    "total_value",
    "total_price",
    "total_cost",
    "amount",
    "total",
    "revenue",
    "price",
    "value",
    "cost",
    "balance",
    "score",
    "quantity",
    "qty",
    "duration",
    "latency",
    "weight",
)


def _pick_numeric_column(
    col_names: list[str],
    *,
    col_types: dict[str, str] | None = None,
    priority: tuple[str, ...] | None = None,
) -> str | None:
    """Pick the numeric column a table contributes to edge features, deterministically.

    Respects explicit ``priority`` first, then legacy ``NUMERIC_PRIORITY`` (for
    backward compatibility), then universal domain-agnostic measure names, and
    finally the first floating/decimal column when ``col_types`` is supplied.
    """
    if priority is not None:
        for candidate in priority:
            if candidate in col_names:
                return candidate
    for candidate in NUMERIC_PRIORITY:
        if candidate in col_names:
            return candidate
    lower_map = {c.lower(): c for c in col_names}
    for hint in _GENERIC_NUMERIC_PRIORITY:
        if hint in lower_map:
            return lower_map[hint]
    if col_types:
        float_bases = {"DOUBLE", "FLOAT", "REAL", "DECIMAL", "NUMERIC", "FLOAT64", "FLOAT32"}
        for cname in col_names:
            base = str(col_types.get(cname, "")).upper().split("(")[0].strip()
            if base in float_bases:
                return cname
    return None


def _clean_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    """Strip torch.compile/DDP prefixes from checkpoint state-dict keys.

    Legacy V6.2 checkpoints were saved from compiled modules ("_orig_mod."
    prefix); current checkpoints are saved from bare modules. Accept both.
    """
    cleaned = {}
    for key, value in state.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


# ---------------------------------------------------------------------------
# Modal infrastructure
# ---------------------------------------------------------------------------

scale_app = modal.App("jcube-tkg-jepa-v6")

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
jepa_cache = modal.Volume.from_name("jepa-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("jcube-data", create_if_missing=True)

VOLUMES: Any = {
    "/root/.cache/huggingface": hf_cache,
    "/root/jepa-artifacts": jepa_cache,
    "/data": data_vol,
}

# CPU image for DuckDB materialization (no GPU needed)
cpu_image = modal.Image.debian_slim(python_version="3.12").pip_install("duckdb>=2.0", "pyarrow>=23.0.1")

# V6 GPU image — BGE-M3 via sentence-transformers, PyG
gpu_image_v6 = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .pip_install(
        "torch==2.12.0",
        "numpy>=2.0",
        "pyarrow>=23.0.1",
        "transformers>=4.50",
        "sentence-transformers>=3.0",
        "accelerate>=0.35",
        "huggingface-hub>=0.27",
    )
    .pip_install("torch_geometric>=2.6")
    .pip_install(
        "pyg_lib",
        find_links="https://data.pyg.org/whl/torch-2.12.0+cu130.html",
    )
)


# ---------------------------------------------------------------------------
# Remote DuckDB materialization — V6: adds numeric_value column
# ---------------------------------------------------------------------------


@scale_app.function(
    image=cpu_image,
    timeout=7200,
    volumes=VOLUMES,
    cpu=8,
    memory=32768,
)
def materialize_remote(
    catalog_json: str,
    db_path: str = "/data/aggregated_fixed_union.db",
    output_path: str = "/data/jcube_graph_v6.parquet",
    ontology_output_path: str = "/data/ontology_nodes.parquet",
) -> MaterializeStats:
    """Materialize edges inside Modal container.

    V6 change: adds numeric_value column to edges for xVal encoding.
    Edges from tables with VL_TOTAL etc. carry the numeric value;
    edges without numeric values get 0.0.
    """
    import json
    import time

    import duckdb
    import pyarrow.parquet as pq_local

    catalog = json.loads(catalog_json)
    tables = catalog.get("tables", [])

    ts_priority = [
        "DH_CADASTRO",
        "DH_REALIZACAO",
        "DH_INICIO",
        "DH_FIM",
        "DH_ATUALIZACAO",
        "DT_INTER",
        "DT_ALTA",
        "DT_NASC",
    ]
    ts_types = {"TIMESTAMP", "TIMESTAMP WITH TIME ZONE", "DATE", "DATETIME", "TIMESTAMPTZ"}

    selects = []
    for table in tables:
        t_name = table["name"]
        cols = table.get("columns", [])
        id_cols = [c["name"] for c in cols if c["name"].startswith("ID_CD_")]
        ts_cols = [
            c["name"]
            for c in cols
            if c.get("data_type", "") in ts_types or c["name"].startswith("DH_") or c["name"].startswith("DT_")
        ]
        if len(id_cols) < 2 or not ts_cols:
            continue
        t_col = ts_cols[0]
        col_names = [c["name"] for c in cols]
        for tp in ts_priority:
            if tp in col_names:
                t_col = tp
                break
        subject_col = id_cols[0]
        subj_type = subject_col.replace("ID_CD_", "")

        num_col = _pick_numeric_column(col_names)

        numeric_expr = f'COALESCE(CAST("{num_col}" AS DOUBLE), 0.0)' if num_col else "0.0"

        for obj_col in id_cols[1:]:
            obj_type = obj_col.replace("ID_CD_", "")
            pred_name = f"HAS_{obj_type}_VIA_{t_name}"

            if subj_type in INSTANCE_TYPES:
                subj_expr = f"source_db || '/' || '{subject_col}_' || CAST(\"{subject_col}\" AS VARCHAR)"
            else:
                subj_expr = f"'{subject_col}_' || CAST(\"{subject_col}\" AS VARCHAR)"

            if obj_type in INSTANCE_TYPES:
                obj_expr = f"source_db || '/' || '{obj_col}_' || CAST(\"{obj_col}\" AS VARCHAR)"
            else:
                obj_expr = f"'{obj_col}_' || CAST(\"{obj_col}\" AS VARCHAR)"

            selects.append(
                f"SELECT "
                f"{subj_expr} AS subject_id, "
                f"'{pred_name}' AS predicate, "
                f"{obj_expr} AS object_id, "
                f'EPOCH("{t_col}") AS t_epoch, '
                f"{numeric_expr} AS numeric_value "
                f'FROM "{t_name}" '
                f'WHERE "{subject_col}" IS NOT NULL '
                f'AND "{obj_col}" IS NOT NULL '
                f'AND "{t_col}" IS NOT NULL'
            )

    query = " UNION ALL ".join(selects)
    print(f"Query: {len(selects)} SELECT statements (V6 with numeric_value)")

    # Connect with out-of-core settings
    con = duckdb.connect(db_path, read_only=True)
    con.execute("PRAGMA temp_directory='/data/duckdb_temp'")
    con.execute("PRAGMA threads=8")
    con.execute("PRAGMA memory_limit='24GB'")

    # Materialize edges to Parquet
    import os

    edge_time = 0.0
    if os.path.exists(output_path) and os.path.getsize(output_path) > 100_000_000:
        meta = pq_local.read_metadata(output_path)
        # Check if V6 schema (has numeric_value column)
        schema = pq_local.read_schema(output_path)
        has_numeric = "numeric_value" in schema.names
        file_mb = os.path.getsize(output_path) / 1e6
        if has_numeric:
            print(f"  SKIP edges -- already materialized (V6): {meta.num_rows:,} edges ({file_mb:.1f} MB)")
            edge_time = 0.0
        else:
            print("  Existing file lacks numeric_value column, re-materializing...")
            os.remove(output_path)
            has_numeric = False
    else:
        has_numeric = False
        meta = None

    if not has_numeric or meta is None:
        print("Materializing edges to Parquet (ZSTD, out-of-core, V6 with numeric_value)...")
        t0 = time.time()
        con.execute(f"COPY ({query}) TO '{output_path}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)")
        edge_time = time.time() - t0
        meta = pq_local.read_metadata(output_path)
        file_mb = os.path.getsize(output_path) / 1e6
        print(f"  {meta.num_rows:,} edges in {edge_time:.1f}s ({file_mb:.1f} MB)")

    # ---------------------------------------------------------------
    # Extract ONTOLOGY node texts (same as V5)
    # ---------------------------------------------------------------
    print("\nExtracting ontology node texts from dictionary tables...")
    t1 = time.time()

    fk_usage: dict[str, int] = {}
    for t in tables:
        for c in t.get("columns", []):
            if c["name"].startswith("ID_CD_"):
                col_name = c["name"]
                fk_usage[col_name] = fk_usage.get(col_name, 0) + 1

    ontology_queries = []
    for t in tables:
        cols = t.get("columns", [])
        row_count = t.get("row_count", 0)
        id_cols_t = [c["name"] for c in cols if c["name"].startswith("ID_CD_")]
        name_cols = [c["name"] for c in cols if c["name"].startswith("NM_") or c["name"].startswith("DS_")]

        if len(id_cols_t) != 1 or not name_cols or row_count > 50000:
            continue
        entity_type = id_cols_t[0].replace("ID_CD_", "")
        if entity_type in INSTANCE_TYPES:
            continue
        refs = fk_usage.get(id_cols_t[0], 0)
        if refs < 3:
            continue

        text_parts = [f"'<{entity_type}>'"]
        for nc in name_cols[:4]:
            text_parts.append(f"' {nc}=' || COALESCE(CAST(\"{nc}\" AS VARCHAR), '')")
        text_expr = " || ".join(text_parts)

        ontology_queries.append(
            f"SELECT '{id_cols_t[0]}_' || CAST(\"{id_cols_t[0]}\" AS VARCHAR) AS node_id, "
            f"'{entity_type}' AS entity_type, "
            f"{text_expr} AS text_payload "
            f'FROM "{t["name"]}" '
            f'WHERE "{id_cols_t[0]}" IS NOT NULL'
        )

    ontology_path = ontology_output_path
    if ontology_queries:
        union_q = " UNION ALL ".join(ontology_queries)
        con.execute(f"""
            COPY ({union_q})
            TO '{ontology_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        onto_meta = pq_local.read_metadata(ontology_path)
        onto_mb = os.path.getsize(ontology_path) / 1e6
        text_time = time.time() - t1
        print(f"  {onto_meta.num_rows:,} ontology nodes in {text_time:.1f}s ({onto_mb:.1f} MB)")
        print(f"  From {len(ontology_queries)} dictionary tables")
    else:
        onto_meta = type("M", (), {"num_rows": 0})()
        onto_mb = 0.0
        text_time = 0.0
        print("  No ontology tables found")

    con.close()
    data_vol.commit()

    return {
        "n_edges": meta.num_rows,
        "edge_file_mb": file_mb,
        "edge_time_s": edge_time,
        "n_ontology_nodes": onto_meta.num_rows,
        "ontology_file_mb": onto_mb,
        "ontology_time_s": text_time,
    }


# ---------------------------------------------------------------------------
# BGE-M3 Ontology Encoder (Modal cls) — from V5, unchanged
# ---------------------------------------------------------------------------


@scale_app.cls(
    image=gpu_image_v6,
    gpu="A100-80GB",
    timeout=3600,
    volumes=VOLUMES,
)
class BGEM3Encoder:
    """BGE-M3 encoder for ontology node texts.

    Loads model once per container (via @modal.enter), then processes
    batches of unique texts. CLS pooling. Projects 1024 -> latent_dim.

    Caches embeddings to volume — skip on restart if file exists + count matches.
    """

    @modal.enter()
    def load_model(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = "cuda"
        model_name = "BAAI/bge-m3"

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        bge_dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: True)() else torch.float16
        self.model = (
            AutoModel.from_pretrained(
                model_name,
                torch_dtype=bge_dtype,
            )
            .to(self.device)
            .eval()
        )

    @modal.method()
    def embed_batch(
        self, node_ids: list[str], texts: list[str], max_length: int = 128
    ) -> list[tuple[str, list[float]]]:
        """Encode a batch of texts using BGE-M3 CLS pooling.

        Returns list of (node_id, embedding_1024d) pairs.
        """
        import torch

        bge_dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: True)() else torch.float16
        results = []
        bs = 64
        for i in range(0, len(texts), bs):
            batch_ids = node_ids[i : i + bs]
            batch_texts = texts[i : i + bs]

            tokens = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(self.device)

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=bge_dtype):
                outputs = self.model(
                    input_ids=tokens["input_ids"],
                    attention_mask=tokens["attention_mask"],
                )

            # CLS pooling (BGE-M3 is bidirectional — CLS token is index 0)
            cls_emb = outputs.last_hidden_state[:, 0, :]  # (B, 1024)

            for nid, emb in zip(batch_ids, cls_emb.cpu().float().tolist(), strict=False):
                results.append((nid, emb))

        return results


# ---------------------------------------------------------------------------
# Neural network modules (defined inside factory for Modal serialization)
# ---------------------------------------------------------------------------


def _build_nn_modules() -> dict[str, Any]:
    """Returns all nn.Module classes for V6. Called inside GPU context."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    # ------------------------------------------------------------------
    # ContinuousTemporalEncoder — from V4/V5, unchanged
    # ------------------------------------------------------------------

    class ContinuousTemporalEncoder(nn.Module):
        """Continuous Temporal Positional Encoding phi(delta_t).

        Learnable harmonic encoder maps continuous time deltas to dense vectors.
        Adapts to the specific temporal scales of hospital data (hours/days/months).
        """

        def __init__(self, time_dim: int):
            super().__init__()
            assert time_dim % 2 == 0, "time_dim must be even"
            self.time_dim = time_dim
            self.omega = nn.Parameter(torch.empty(1, time_dim // 2))
            self.phi = nn.Parameter(torch.empty(1, time_dim // 2))
            nn.init.xavier_uniform_(self.omega)
            nn.init.zeros_(self.phi)

        def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
            delta_t = delta_t.view(-1, 1).float()
            delta_t_days = delta_t / 86400.0
            phase = delta_t_days * self.omega + self.phi
            return torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)

    # ------------------------------------------------------------------
    # NumericEncoder — NEW: xVal-style Fourier for continuous values
    # ------------------------------------------------------------------

    class NumericEncoder(nn.Module):
        """xVal-style learnable Fourier encoding for continuous numeric values.

        Maps scalar values (billing amounts, quantities, lab results) to dense
        vectors using learnable frequency bases. Log-scale normalization handles
        the massive range (R$1 to R$48M) without explosion.

        Architecture:
            x -> log1p(|x|)*sign(x) -> phases = x_norm * freqs -> sin/cos -> proj -> out

        For edges without numeric values (value=0.0), the encoder produces a
        near-zero vector since log1p(0)=0.
        """

        def __init__(self, n_frequencies: int = 16, out_dim: int = 32):
            super().__init__()
            self.n_frequencies = n_frequencies
            self.out_dim = out_dim
            self.freqs = nn.Parameter(torch.randn(n_frequencies))
            self.proj = nn.Linear(n_frequencies * 2, out_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Encode scalar values to dense vectors.

            Args:
                x: (E,) or (E, 1) scalar values

            Returns:
                (E, out_dim) encoded numeric features
            """
            x = x.view(-1).float()
            # Log-scale normalization: handles R$1 to R$48M range
            x_norm = torch.log1p(x.abs()) * x.sign()
            # Fourier phases with learnable frequencies
            phases = x_norm.unsqueeze(-1) * self.freqs  # (E, n_freq)
            fourier = torch.cat([phases.sin(), phases.cos()], dim=-1)  # (E, n_freq*2)
            return cast("torch.Tensor", self.proj(fourier))  # (E, out_dim)

    # ------------------------------------------------------------------
    # GraphNorm (lightweight, per-graph normalization) — from V5
    # ------------------------------------------------------------------

    class GraphNorm(nn.Module):
        """Graph Normalization (Cai et al. 2021).

        Normalizes node features per subgraph with a learnable mean shift.
        """

        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.bias = nn.Parameter(torch.zeros(dim))
            self.mean_scale = nn.Parameter(torch.ones(1))

        def forward(self, x: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
            if batch is None:
                # Single graph — treat all nodes as one graph
                mean = x.mean(dim=0, keepdim=True)
                x = x - self.mean_scale * mean
                var = x.pow(2).mean(dim=0, keepdim=True)
                x = x / (var + 1e-6).sqrt()
                return x * self.weight + self.bias

            # Per-graph normalization (pure PyTorch — avoids PyG/torch.jit.script coupling on PyTorch 2.16+)
            n_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
            if n_graphs == 0:
                return x * self.weight + self.bias
            counts = torch.zeros(n_graphs, dtype=x.dtype, device=x.device)
            counts.index_add_(0, batch, torch.ones(batch.size(0), dtype=x.dtype, device=x.device))
            counts = counts.clamp(min=1.0).unsqueeze(-1)

            graph_sum = torch.zeros((n_graphs, x.size(-1)), dtype=x.dtype, device=x.device)
            graph_sum = graph_sum.index_add(0, batch, x)
            graph_mean = graph_sum / counts
            node_mean = graph_mean[batch]
            x = x - self.mean_scale * node_mean

            graph_sq = torch.zeros((n_graphs, x.size(-1)), dtype=x.dtype, device=x.device)
            graph_sq = graph_sq.index_add(0, batch, x.pow(2))
            graph_var = graph_sq / counts
            node_var = graph_var[batch]
            x = x / (node_var + 1e-6).sqrt()

            return x * self.weight + self.bias

    # ------------------------------------------------------------------
    # GatedGCNLayer — edge-gated local MPNN, from V5
    # ------------------------------------------------------------------

    class GatedGCNLayer(nn.Module):
        """Edge-Gated Graph Convolutional Layer (Bresson & Laurent 2017).

        h_i' = h_i + ReLU(BN(A*h_i + sum_j (sigma_ij * B*h_j)))
        sigma_ij = sigmoid(C*h_i + D*h_j + E*e_ij)
        e_ij' = e_ij + ReLU(BN(C*h_i + D*h_j + E*e_ij))
        """

        def __init__(self, dim: int, edge_dim: int, use_bn: bool = True, dropout: float = 0.1):
            super().__init__()
            self.A = nn.Linear(dim, dim, bias=False)
            self.B = nn.Linear(dim, dim, bias=False)
            self.C = nn.Linear(dim, dim, bias=False)
            self.D = nn.Linear(dim, dim, bias=False)
            self.E = nn.Linear(edge_dim, dim, bias=False)

            self.bn_node = nn.BatchNorm1d(dim) if use_bn else nn.Identity()
            self.edge_proj = nn.Linear(dim, edge_dim, bias=False) if dim != edge_dim else nn.Identity()
            self.bn_edge = nn.BatchNorm1d(edge_dim) if use_bn else nn.Identity()

            self.dropout = nn.Dropout(dropout)

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            src, dst = edge_index[0], edge_index[1]

            Ah = self.A(x)
            Bh = self.B(x)
            Ch = self.C(x)
            Dh = self.D(x)

            Ee = self.E(edge_attr)
            gate_input = Ch[src] + Dh[dst] + Ee
            sigma = torch.sigmoid(gate_input)

            messages = sigma * Bh[src]

            gate_sum = (
                torch.zeros((x.size(0), sigma.size(-1)), dtype=sigma.dtype, device=sigma.device)
                .index_add(0, dst, sigma)
                .clamp(min=1e-6)
            )
            msg_sum = torch.zeros(
                (x.size(0), messages.size(-1)), dtype=messages.dtype, device=messages.device
            ).index_add(0, dst, messages)

            agg = msg_sum / gate_sum

            h_new = x + F.relu(self.bn_node(Ah + agg))
            h_new = self.dropout(h_new)

            e_new = edge_attr + F.relu(self.bn_edge(self.edge_proj(gate_input)))
            e_new = self.dropout(e_new)

            return h_new, e_new

    # ------------------------------------------------------------------
    # GPSLayer — GatedGCN + global attention + FFN, from V5
    # ------------------------------------------------------------------

    class GPSLayer(nn.Module):
        """Graph-GPS Layer (Rampasek et al. 2022).

        Combines:
          1. GatedGCN for local message passing
          2. nn.MultiheadAttention for global attention within subgraph
          3. FFN (2-layer MLP with GELU)
          4. GraphNorm + residual connections
        """

        def __init__(
            self,
            dim: int,
            edge_dim: int,
            heads: int = 8,
            ffn_mult: int = 4,
            dropout: float = 0.1,
            use_bn: bool = True,
        ):
            super().__init__()
            self.local_norm = GraphNorm(dim)
            self.local_mpnn = GatedGCNLayer(dim, edge_dim, use_bn=use_bn, dropout=dropout)

            self.global_norm = GraphNorm(dim)
            self.global_attn = nn.MultiheadAttention(
                embed_dim=dim,
                num_heads=heads,
                dropout=dropout,
                batch_first=True,
            )

            self.ffn_norm = GraphNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * ffn_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim * ffn_mult, dim),
                nn.Dropout(dropout),
            )

            self.dropout = nn.Dropout(dropout)

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr: torch.Tensor,
            batch: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # 1. Local MPNN (GatedGCN) with pre-norm + residual
            h_local = self.local_norm(x, batch)
            h_local, edge_attr_new = self.local_mpnn(h_local, edge_index, edge_attr)
            x = x + self.dropout(h_local)

            # 2. Global attention within each subgraph
            h_global = self.global_norm(x, batch)

            if batch is not None:
                if batch.numel() == 0:
                    graphs: list[torch.Tensor] = []
                elif batch.numel() == 1 or bool((batch[1:] >= batch[:-1]).all()):
                    sizes = [int(s) for s in torch.bincount(batch).tolist() if s > 0]
                    graphs = list(torch.split(h_global, sizes, dim=0))
                else:
                    n_g = int(batch.max().item()) + 1
                    graphs = [h_global[batch == g_idx] for g_idx in range(n_g) if bool((batch == g_idx).any())]
                attn_out_parts = []
                for g in graphs:
                    g_unsq = g.unsqueeze(0)
                    ao, _ = self.global_attn(g_unsq, g_unsq, g_unsq)
                    attn_out_parts.append(ao.squeeze(0))
                attn_out = torch.cat(attn_out_parts, dim=0)
            else:
                h_unsq = h_global.unsqueeze(0)
                attn_out, _ = self.global_attn(h_unsq, h_unsq, h_unsq)
                attn_out = attn_out.squeeze(0)

            x = x + self.dropout(attn_out)

            # 3. FFN with pre-norm + residual
            h_ffn = self.ffn_norm(x, batch)
            h_ffn = self.ffn(h_ffn)
            x = x + h_ffn

            return x, edge_attr_new

    # ------------------------------------------------------------------
    # TGNMemory — per-node GRU memory on CPU, from V5
    # ------------------------------------------------------------------

    class TGNMemory(nn.Module):
        """Temporal Graph Network Memory (Rossi et al. 2020).

        V6.1: supports GPU-resident mode (H200 has 141GB — 9GB TGN fits easily).
        When gpu_resident=True, memory stays on GPU device — no PCIe bottleneck.
        Falls back to CPU mode for smaller GPUs.
        """

        def __init__(
            self,
            num_nodes: int,
            mem_dim: int,
            msg_dim: int,
            edge_feat_dim: int,
            gpu_resident: bool = False,
            device: torch.device | None = None,
        ):
            super().__init__()
            self.num_nodes = num_nodes
            self.mem_dim = mem_dim
            self.msg_dim = msg_dim
            self.gpu_resident = gpu_resident
            self._mem_device = device if gpu_resident and device else None

            self.memory: torch.Tensor
            self.last_update: torch.Tensor
            self.register_buffer("memory", torch.zeros(num_nodes, mem_dim), persistent=False)
            self.register_buffer("last_update", torch.zeros(num_nodes, dtype=torch.int64), persistent=False)

            # Message function: cat[mem_src, mem_dst, edge_feat] -> msg_dim
            self.msg_fn = nn.Linear(2 * mem_dim + edge_feat_dim, msg_dim)
            self.gru = nn.GRUCell(msg_dim, mem_dim)

        def move_memory_to_device(self, device: torch.device) -> None:
            """Move memory buffer to GPU (V6.1: H200 has enough VRAM)."""
            memory = cast(torch.Tensor, self.memory)
            last_update = cast(torch.Tensor, self.last_update)
            self.memory = memory.to(device)
            self.last_update = last_update.to(device)
            self.gpu_resident = True
            self._mem_device = device
            mem_gb = self.num_nodes * self.mem_dim * 4 / 1e9
            print(f"  TGN memory moved to {device} ({mem_gb:.1f} GB) — zero PCIe overhead")

        def get_memory(self, node_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
            """Gather memory for a batch of nodes. Returns (B, mem_dim) on device."""
            memory = cast(torch.Tensor, self.memory)
            if self.gpu_resident:
                return memory[node_ids.to(memory.device)]
            return memory[node_ids.cpu()].to(device)

        def integrate_batch(
            self,
            batch_memory: torch.Tensor,
            local_src: torch.Tensor,
            local_dst: torch.Tensor,
            edge_feat: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Integrate batch edges into memory WITH gradients.

            The returned batch memory participates in the current forward pass,
            so the loss trains msg_fn and the GRU. (The previous post-step
            update ran entirely under no_grad — msg_fn/GRU never learned.)

            Args:
                batch_memory: (N_batch, mem_dim) stale memory for batch nodes,
                    gathered as a constant (no grad).
                local_src, local_dst: (E,) LOCAL node indices into batch_memory.
                edge_feat: (E, edge_feat_dim) edge features (detached upstream).

            Returns:
                (updated_batch_memory, unique_local, new_mem) where
                updated_batch_memory carries gradients for msg_fn/GRU,
                unique_local indexes the updated rows, and new_mem is the
                updated memory for those rows (commit after the optimizer step
                via commit_batch).
            """
            msg_input = torch.cat([batch_memory[local_src], batch_memory[local_dst], edge_feat], dim=-1)
            messages = self.msg_fn(msg_input)

            all_local = torch.cat([local_src, local_dst])
            all_msgs = torch.cat([messages, messages], dim=0)
            unique_local, inverse = torch.unique(all_local, return_inverse=True)

            agg = torch.zeros(
                unique_local.size(0),
                self.msg_dim,
                device=all_msgs.device,
                dtype=all_msgs.dtype,
            )
            agg.scatter_reduce_(
                0,
                inverse.unsqueeze(-1).expand(-1, self.msg_dim),
                all_msgs,
                reduce="mean",
                include_self=False,
            )

            new_mem = self.gru(agg, batch_memory[unique_local])
            updated = batch_memory.clone()
            updated[unique_local] = new_mem
            return updated, unique_local, new_mem

        def commit_batch(self, global_ids: torch.Tensor, new_mem: torch.Tensor) -> None:
            """Persist detached batch memory updates into the memory buffer."""
            memory = cast(torch.Tensor, self.memory)
            values = new_mem.detach().float()
            if self.gpu_resident:
                memory[global_ids.to(memory.device)] = values.to(memory.device)
            else:
                memory[global_ids.cpu()] = values.cpu()

        def detach_memory(self) -> None:
            """Detach memory from computation graph (call between epochs)."""
            memory = cast(torch.Tensor, self.memory)
            memory.detach_()

        def reset_memory(self) -> None:
            """Zero out all memory (for fresh start)."""
            memory = cast(torch.Tensor, self.memory)
            last_update = cast(torch.Tensor, self.last_update)
            memory.zero_()
            last_update.zero_()

        def state_for_checkpoint(self) -> dict[str, torch.Tensor]:
            memory = cast(torch.Tensor, self.memory)
            last_update = cast(torch.Tensor, self.last_update)
            return {
                "memory": memory.clone(),
                "last_update": last_update.clone(),
            }

        def load_checkpoint_state(self, state: dict[str, torch.Tensor]) -> None:
            memory = cast(torch.Tensor, self.memory)
            last_update = cast(torch.Tensor, self.last_update)
            memory.copy_(state["memory"])
            last_update.copy_(state["last_update"])

    # ------------------------------------------------------------------
    # TemporalGPSEncoder — V6: edge_feat_dim=112 (pred 64 + time 16 + numeric 32)
    # ------------------------------------------------------------------

    class TemporalGPSEncoder(nn.Module):
        """GraphGPS encoder with temporal + numeric edge features.

        V6 changes from V5:
          - Edge features include numeric encoding: cat(pred_emb(64), phi(dt)(16), numeric(32)) = 112
          - latent_dim = 128 (up from 64)
          - No LapPE (removed for simplification)
        """

        def __init__(self, cfg: V6Config, num_predicates: int):
            super().__init__()
            self.cfg = cfg
            dim = cfg.latent_dim

            # Predicate embedding — 64-dim for edge features (not full latent_dim)
            self.pred_emb = nn.Embedding(num_predicates, cfg.pred_emb_dim)

            # Temporal encoder
            self.time_encoder = ContinuousTemporalEncoder(cfg.time_dim)

            # Numeric encoder (xVal Fourier)
            self.numeric_encoder = NumericEncoder(
                n_frequencies=cfg.numeric_n_frequencies,
                out_dim=cfg.numeric_dim,
            )

            # Edge feature projection:
            # cat(pred_emb(pred_emb_dim), phi(dt)(time_dim), numeric(numeric_dim)) -> edge_feat_dim
            raw_edge_dim = cfg.pred_emb_dim + cfg.time_dim + cfg.numeric_dim
            self.edge_proj = nn.Linear(raw_edge_dim, cfg.edge_feat_dim)

            # RWSE projection (optional positional encoding)
            self.rwse_proj = nn.Linear(cfg.rwse_dim, dim) if cfg.rwse_dim > 0 else None

            # GPS layers
            self.gps_layers = nn.ModuleList(
                [
                    GPSLayer(
                        dim=dim,
                        edge_dim=cfg.edge_feat_dim,
                        heads=cfg.gps_heads,
                        ffn_mult=cfg.gps_ffn_mult,
                        dropout=cfg.gps_dropout,
                        use_bn=cfg.gcn_bn,
                    )
                    for _ in range(cfg.gps_layers)
                ]
            )

            # Final norm
            self.final_norm = nn.LayerNorm(dim)

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr_idx: torch.Tensor,
            node_time: torch.Tensor | None = None,
            edge_time: torch.Tensor | None = None,
            edge_numeric: torch.Tensor | None = None,
            batch: torch.Tensor | None = None,
            rwse: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Forward pass through the V6 GPS encoder.

            Args:
                x: Node features (N, dim)
                edge_index: (2, E)
                edge_attr_idx: (E,) predicate type indices
                node_time: (N,) node timestamps
                edge_time: (E,) edge timestamps
                edge_numeric: (E,) numeric values for edges
                batch: (N,) graph membership
                rwse: (N, rwse_dim) random walk structural encoding

            Returns:
                (N, dim) encoded node representations
            """
            # Predicate embedding (64-dim)
            e = self.pred_emb(edge_attr_idx)

            # Temporal encoding
            if node_time is not None and edge_time is not None:
                target_nodes = edge_index[1]
                t_target = node_time[target_nodes]
                delta_t = t_target - edge_time

                # Recency guard: drop edges timestamped after the target
                # node's last event. NOTE: node_time is each node's MAX
                # incident edge time, so delta_t >= 0 holds by construction
                # and this mask is a no-op on real data — it does NOT provide
                # temporal causality. Causal context comes from
                # lookahead_mode="same_entity", which cuts edges at t_c
                # before this encoder runs.
                causal_mask = delta_t >= 0
                if not causal_mask.all():
                    edge_index = edge_index[:, causal_mask]
                    delta_t = delta_t[causal_mask]
                    e = e[causal_mask]
                    if edge_time is not None:
                        edge_time = edge_time[causal_mask]
                    if edge_numeric is not None:
                        edge_numeric = edge_numeric[causal_mask]

                phi_t = self.time_encoder(delta_t)  # (E, time_dim=16)
            else:
                phi_t = torch.zeros(e.shape[0], self.cfg.time_dim, device=e.device, dtype=e.dtype)

            # Numeric encoding
            if edge_numeric is not None:
                num_e = self.numeric_encoder(edge_numeric)  # (E, numeric_dim=32)
            else:
                num_e = torch.zeros(e.shape[0], self.cfg.numeric_dim, device=e.device, dtype=e.dtype)

            # Concatenate: pred(64) + time(16) + numeric(32) = 112
            e = torch.cat([e, phi_t, num_e], dim=-1)

            # Project edge features to edge_feat_dim
            e = self.edge_proj(e)

            # Add positional encodings to node features
            if rwse is not None and self.rwse_proj is not None:
                x = x + self.rwse_proj(rwse)

            # GPS layers
            for gps in self.gps_layers:
                x, e = gps(x, edge_index, e, batch=batch)

            return cast("torch.Tensor", self.final_norm(x))

    # ------------------------------------------------------------------
    # DenseTemporalPredictor — NEW: replaces GraphPredictor + MultiTaskHead
    # ------------------------------------------------------------------

    class DenseTemporalPredictor(nn.Module):
        """Predicts future state from context + time query.

        Given the context representation z_context (from the online encoder)
        and a temporal query q(dt) encoding the time offset, predicts what
        the EMA target representation should look like at that future time.

        Architecture:
            input = cat(z_context, q(dt)) -> MLP -> z_pred

        The time query uses the same ContinuousTemporalEncoder as the backbone,
        allowing the predictor to generate time-specific predictions.
        """

        def __init__(self, dim: int, time_dim: int, hidden_mult: int = 2):
            super().__init__()
            self.dim = dim
            self.time_dim = time_dim

            # Time query encoder (separate from backbone temporal encoder)
            self.query_encoder = ContinuousTemporalEncoder(time_dim)

            # Predictor MLP: cat(context, time_query) -> hidden -> output
            hidden_dim = dim * hidden_mult
            self.net = nn.Sequential(
                nn.Linear(dim + time_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, dim),
            )

        def forward(
            self,
            z_context: torch.Tensor,
            delta_t: torch.Tensor,
        ) -> torch.Tensor:
            """Predict future state from context + time query.

            Args:
                z_context: (B, dim) context representation from online encoder
                delta_t: (B,) time offsets in seconds

            Returns:
                z_pred: (B, dim) predicted future state
            """
            q = self.query_encoder(delta_t)  # (B, time_dim)
            h = torch.cat([z_context, q], dim=-1)  # (B, dim + time_dim)
            return cast("torch.Tensor", self.net(h))  # (B, dim)

    # ------------------------------------------------------------------
    # WeakSIGRegLoss — off-diagonal covariance penalty only
    # ------------------------------------------------------------------

    class WeakSIGRegLoss(nn.Module):
        """Weak SIGReg: off-diagonal covariance penalty.

        Only penalizes correlation between embedding dimensions (decorrelation).
        No variance hinge (that caused oscillation in V5).
        No invariance term (that's covered by the dense lookahead loss).

        L = sum(off_diag(cov(z))^2) / D
        """

        def __init__(self) -> None:
            super().__init__()

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            """Compute weak SIGReg loss.

            Args:
                z: (B, D) representations

            Returns:
                scalar loss
            """
            B, D = z.shape
            if B < 2:
                return torch.tensor(0.0, device=z.device, dtype=z.dtype)

            z_c = z - z.mean(dim=0)
            cov = (z_c.T @ z_c) / (B - 1)
            off_diag = cov - torch.diag(cov.diag())
            return off_diag.pow(2).sum() / D

    return {
        "ContinuousTemporalEncoder": ContinuousTemporalEncoder,
        "NumericEncoder": NumericEncoder,
        "GraphNorm": GraphNorm,
        "GatedGCNLayer": GatedGCNLayer,
        "GPSLayer": GPSLayer,
        "TGNMemory": TGNMemory,
        "TemporalGPSEncoder": TemporalGPSEncoder,
        "DenseTemporalPredictor": DenseTemporalPredictor,
        "WeakSIGRegLoss": WeakSIGRegLoss,
    }


# ---------------------------------------------------------------------------
# V6 Trainer
# ---------------------------------------------------------------------------

# Fixture graphs (a handful of nodes, a few edges) may copy the whole graph
# into each batch. Anything larger needs pyg-lib or torch-sparse: the Python
# path reorders every node and every edge for every seed batch.
_FULL_GRAPH_LOADER_MAX_NODES = 4096
_FULL_GRAPH_LOADER_MAX_EDGES = 100_000


def neighbor_sampler_ready() -> bool:
    """True when NeighborLoader can sample without copying the whole graph."""
    try:
        from torch_geometric.typing import WITH_PYG_LIB, WITH_TORCH_SPARSE
    except Exception:  # noqa: BLE001 — a broken PyG install means the sampler is missing
        return False
    return bool(WITH_PYG_LIB or WITH_TORCH_SPARSE)


def require_neighbor_sampler(num_nodes: int, n_edges: int | None = None) -> None:
    """Exit before a full-graph batch on a graph past the fixture cap.

    A graph at or under both caps may still use `_FullGraphLoader`. When
    `n_edges` is None only the node cap applies. `train` and `_create_loader`
    always pass the edge count.
    """
    if neighbor_sampler_ready():
        return
    edges_ok = n_edges is None or n_edges <= _FULL_GRAPH_LOADER_MAX_EDGES
    if num_nodes <= _FULL_GRAPH_LOADER_MAX_NODES and edges_ok:
        return
    if n_edges is None:
        edge_text = "an unknown number of"
    else:
        edge_text = f"{n_edges:,}"
    raise RuntimeError(
        "Neighbor sampling needs pyg-lib or torch-sparse. "
        f"This graph has {num_nodes:,} nodes and {edge_text} edges, "
        f"above the full-graph cap of {_FULL_GRAPH_LOADER_MAX_NODES:,} nodes "
        f"and {_FULL_GRAPH_LOADER_MAX_EDGES:,} edges. "
        "Each batch would copy the whole graph. "
        "Install pyg-lib and confirm it with "
        "`python -m event_jepa_cube.train_local --check-image`."
    )


def _retain_latest_epoch_checkpoint(ckpt_dir: str, keep_name: str) -> int:
    """Delete other checkpoint_epoch_*.pt files once `keep_name` is on disk.

    Leaves checkpoint_latest.pt, node_emb_epoch_*.pt, and node_embeddings.pt
    alone. Those names are resume and probe inputs from earlier runs.
    Removes nothing when the kept file is missing.
    """
    keep_path = os.path.join(ckpt_dir, keep_name)
    if not os.path.isfile(keep_path):
        return 0
    removed = 0
    for name in os.listdir(ckpt_dir):
        if name == keep_name:
            continue
        if not (name.startswith("checkpoint_epoch_") and name.endswith(".pt")):
            continue
        path = os.path.join(ckpt_dir, name)
        if not os.path.isfile(path):
            continue
        os.remove(path)
        removed += 1
    return removed


@dataclass
class _GraphData:
    """Minimal pure-PyTorch stand-in for PyG Data when NeighborLoader is unused."""

    x: Any
    edge_index: Any
    edge_attr: Any
    edge_time: Any
    edge_numeric: Any
    node_time: Any
    num_nodes: int
    batch: Any = None
    batch_size: int = 0

    def to(self, device: Any, non_blocking: bool = False) -> _GraphData:
        def _mv(val: Any) -> Any:
            return val.to(device, non_blocking=non_blocking) if hasattr(val, "to") else val

        return _GraphData(
            x=_mv(self.x),
            edge_index=_mv(self.edge_index),
            edge_attr=_mv(self.edge_attr),
            edge_time=_mv(self.edge_time),
            edge_numeric=_mv(self.edge_numeric),
            node_time=_mv(self.node_time),
            num_nodes=self.num_nodes,
            batch=_mv(self.batch),
            batch_size=self.batch_size,
        )


class _FullGraphLoader:
    """NeighborLoader stand-in for a graph at or under the full-graph cap.

    Used only when pyg-lib and torch-sparse are both absent and
    `require_neighbor_sampler` has allowed the graph. Yields the whole graph
    with the requested seed nodes placed first, which is the contract
    `_train_step` relies on (`batch.x` are global ids, `edge_index` is local,
    `batch_size` is the seed count).
    """

    def __init__(self, data: Any, input_nodes: Any, batch_size: int) -> None:
        self.data = data
        self.input_nodes = input_nodes
        self.batch_size = max(int(batch_size), 1)

    def __iter__(self) -> Any:
        import torch

        data = self.data
        n = int(data.num_nodes)
        seeds = self.input_nodes
        start = 0
        total = int(seeds.numel())
        while start < total:
            seed = seeds[start : start + self.batch_size]
            start += self.batch_size
            seed_list = [int(i) for i in seed.tolist()]
            seed_set = set(seed_list)
            order_list = seed_list + [i for i in range(n) if i not in seed_set]
            order = torch.tensor(order_list, dtype=torch.long)
            inv = torch.empty(n, dtype=torch.long)
            inv[order] = torch.arange(order.numel())
            out = _GraphData(
                x=order,
                edge_index=inv[data.edge_index],
                edge_attr=data.edge_attr,
                edge_time=data.edge_time,
                edge_numeric=data.edge_numeric,
                node_time=data.node_time[order],
                num_nodes=int(order.numel()),
                batch=torch.zeros(order.numel(), dtype=torch.long),
                batch_size=int(seed.numel()),
            )
            yield out


class V6Trainer:
    """Orchestrates V6 training: graph loading, encoding, model init, training loop.

    Key differences from V5Trainer:
        - 2-phase curriculum (foundation + temporal), not 4
        - Dense Temporal Lookahead loss (predict EMA target per future event)
        - Weak-SIGReg loss (off-diagonal covariance only)
        - No VICReg, no MultiTaskHead, no auxiliary losses
        - NumericEncoder for edge numeric values
        - 128-dim latent (up from 64), V5 epoch 1 warm-start
    """

    def __init__(
        self,
        cfg: V6Config,
        nn_modules: dict,
        parquet_path: str,
        ontology_path: str,
        rank: int = 0,
        world_size: int = 1,
    ):
        import gc
        import random

        import numpy as np
        import torch

        # Single-hospital mode: isolate artifacts to avoid overwriting full-graph checkpoints
        if cfg.hospital_filter:
            safe_name = cfg.hospital_filter.replace("/", "_").replace(" ", "_")
            cfg.artifact_dir = cfg.artifact_dir + f"-{safe_name}"
            print(f"  Single-hospital mode: artifacts → {cfg.artifact_dir}")

        self.cfg = cfg
        self.nn = nn_modules
        self.rank = rank
        self.world_size = world_size
        self.is_main = rank == 0
        self._shared_graph_stores: dict[str, Any] = {}
        self._shared_graph_aux_paths: list[str] = []
        self._shared_graph_is_owner: bool = False
        # V6.1: each DDP rank gets its own local GPU
        if world_size > 1:
            self.local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.cuda.set_device(self.device)
        else:
            self.local_rank = 0
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        try:
            # Load graph (with numeric values)
            self._load_graph(parquet_path)

            # Build vocabulary (with caching, rank 0 writes)
            self._build_vocab_cached()

            # Encode ontology with BGE-M3 (with caching; rank 0 encodes, other
            # ranks wait at the barrier and read the cache — previously all ranks
            # encoded concurrently and raced jepa_cache.commit())
            self._barrier_non_main()
            self._encode_ontology_cached(ontology_path)
            self._barrier_main()

            # Init embeddings (with V5 warm-start)
            self._init_embeddings()

            # Build graph data object
            self._build_graph_data()

            # Create models
            self._create_models()

            # Create optimizer and scaler
            self._create_optimizer()

            # Training state
            self.start_epoch = 0
            self.total_steps = 0
            self.losses_log: list[dict[str, float]] = []

            # Try resume
            self._resume_checkpoint()
        except BaseException:
            # Clean up any published/attached SharedGraphStore mmaps on __init__
            # failure without blocking on dist.barrier() (prevents 6 GB leaks
            # and NCCL deadlocks).
            self.close_shared_graph_stores(sync=False)
            raise

        gc.collect()
        torch.cuda.empty_cache()

    def _read_graph_arrays(self, parquet_path: str) -> tuple[Any, Any, Any, Any, list[str], list[str]]:
        """Read and dictionary-encode V6 Parquet graph arrays on a single rank."""
        import numpy as np
        import pyarrow as pa_mod
        import pyarrow.compute as pc_mod
        import pyarrow.parquet as pq_mod

        hospital = self.cfg.effective_scope_filter
        label = f" [FILTER: {hospital}]" if hospital else ""
        print(f"Loading TKG from Parquet (V6 with numeric_value){label}...")
        t0 = time.time()

        table = pq_mod.read_table(parquet_path)

        # Single-hospital filter: keep only edges where subject OR object contains the hospital prefix
        if hospital:
            mask_s = pc_mod.match_substring(table.column("subject_id"), hospital)
            mask_o = pc_mod.match_substring(table.column("object_id"), hospital)
            table = table.filter(pc_mod.or_(mask_s, mask_o))
            print(f"  Filtered to {hospital}: {table.num_rows:,} edges (from full graph)")

        n_edges = table.num_rows
        print(f"  {n_edges:,} edges loaded in {time.time() - t0:.1f}s")

        # C++ fast path: PyArrow dictionary encoding
        print("  Dictionary encoding (C++)...")

        subj = table.column("subject_id")
        obj = table.column("object_id")
        all_nodes_chunked = pa_mod.chunked_array(subj.chunks + obj.chunks)
        unique_nodes = pc_mod.unique(all_nodes_chunked)
        node_list = [str(s) for s in unique_nodes.to_pylist()]
        print(f"  {len(node_list):,} unique nodes (C++ dedup)")

        src_idx = pc_mod.index_in(subj, value_set=unique_nodes).to_numpy(zero_copy_only=False).astype(np.int64)
        dst_idx = pc_mod.index_in(obj, value_set=unique_nodes).to_numpy(zero_copy_only=False).astype(np.int64)
        edge_index_np = np.stack([src_idx, dst_idx], axis=0)

        # Predicate encoding
        pred_chunked = table.column("predicate")
        pred_unique = pc_mod.unique(pa_mod.chunked_array(pred_chunked.chunks))
        pred_list = [str(p) for p in pred_unique.to_pylist()]
        attr_np = pc_mod.index_in(pred_chunked, value_set=pred_unique).to_numpy(zero_copy_only=False).astype(np.int64)

        # Timestamps
        time_parts = [chunk.to_numpy(zero_copy_only=False) for chunk in table.column("t_epoch").iterchunks()]
        time_np = np.concatenate(time_parts).astype(np.int64, copy=False) if time_parts else np.zeros(0, dtype=np.int64)
        del time_parts

        # Numeric values (V6 new column)
        has_numeric_col = "numeric_value" in table.schema.names
        if has_numeric_col:
            print("  Loading numeric_value column...")
            num_parts = [chunk.to_numpy(zero_copy_only=False) for chunk in table.column("numeric_value").iterchunks()]
            numeric_np = (
                np.concatenate(num_parts).astype(np.float32, copy=False) if num_parts else np.zeros(0, dtype=np.float32)
            )
            del num_parts
            n_nonzero = int(np.count_nonzero(numeric_np))
            print(f"  {n_nonzero:,} / {len(numeric_np):,} edges have nonzero numeric values")
        else:
            print("  WARNING: No numeric_value column in Parquet, using zeros")
            numeric_np = np.zeros(n_edges, dtype=np.float32)

        print(f"  {len(node_list):,} nodes, {len(pred_list)} predicates")
        print(f"  Loaded in {time.time() - t0:.1f}s")
        del table, subj, obj, src_idx, dst_idx
        return edge_index_np, attr_np, time_np, numeric_np, node_list, pred_list

    def _shared_graph_spec(self, parquet_path: str) -> tuple[str, str, bool]:
        """Resolve `(directory, store_prefix, is_publisher)` for SharedGraphStore DDP loading.

        When ``cfg.shared_graph_dir`` is set on a multi-node job, it must point
        to a filesystem shared across all ranks (global rank 0 publishes once).
        When left empty, files are placed under node-local ``/tmp/jcube_v6_shared``
        and each node's ``LOCAL_RANK == 0`` publishes once for its local ranks.
        """
        import hashlib
        import tempfile

        if self.cfg.shared_graph_dir:
            base_dir = os.path.abspath(self.cfg.shared_graph_dir)
            is_publisher = self.is_main
        else:
            base_dir = os.path.join(tempfile.gettempdir(), "jcube_v6_shared")
            local_rank = int(os.environ.get("LOCAL_RANK", str(getattr(self, "local_rank", self.rank))))
            is_publisher = local_rank == 0

        env_token = (
            os.environ.get("JCUBE_SHARED_GRAPH_RUN_ID")
            or os.environ.get("SLURM_JOB_ID")
            or os.environ.get("TORCHELASTIC_RUN_ID")
        )
        if env_token:
            run_token = env_token
        elif self.world_size <= 1:
            run_token = f"pid{os.getpid()}"
        elif self.cfg.shared_graph_dir:
            master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
            master_port = os.environ.get("MASTER_PORT", "29500")
            run_token = f"{master_addr}:{master_port}:{os.path.abspath(self.cfg.artifact_dir)}"
        else:
            master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
            master_port = os.environ.get("MASTER_PORT", "29500")
            run_token = f"{master_addr}:{master_port}:ppid{os.getppid()}"

        key_src = f"{os.path.abspath(parquet_path)}|{self.cfg.effective_scope_filter}|{run_token}"
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]
        prefix = f"v6_{digest}"
        return base_dir, prefix, is_publisher

    def _publish_shared_graph(self, parquet_path: str, base_dir: str, prefix: str) -> None:
        """Populate Arrow IPC SharedGraphStore files once on the publishing rank."""
        import gc

        import pyarrow as pa_mod
        import pyarrow.ipc as pa_ipc_mod

        from event_jepa_cube.evaluation import SharedGraphStore

        edge_index_np, attr_np, time_np, numeric_np, node_list, pred_list = self._read_graph_arrays(parquet_path)
        n_edges = int(attr_np.shape[0])
        if n_edges <= 0:
            raise ValueError(f"Cannot publish empty graph to SharedGraphStore: {parquet_path}")

        self.num_nodes = len(node_list)
        self.n_edges = n_edges
        self.node_list = node_list
        self.node_vocab = {s: i for i, s in enumerate(node_list)}
        self.pred_list = pred_list
        self.num_predicates = len(pred_list)

        os.makedirs(base_dir, exist_ok=True)
        stores: dict[str, SharedGraphStore] = {}
        nodes_file = f"{prefix}_nodes.arrow"
        nodes_path = os.path.join(base_dir, nodes_file)
        tmp_nodes = f"{nodes_path}.{os.getpid()}.tmp"
        meta_path = os.path.join(base_dir, f"{prefix}_meta.json")
        tmp_meta = f"{meta_path}.{os.getpid()}.tmp"
        try:
            specs = [
                ("edge_index", (2, n_edges), "int64", edge_index_np),
                ("edge_attr", (n_edges,), "int64", attr_np),
                ("edge_time", (n_edges,), "int64", time_np),
                ("edge_numeric", (n_edges,), "float32", numeric_np),
            ]
            for field_name, shape, dtype, arr in specs:
                store = SharedGraphStore(f"{prefix}_{field_name}", shape, dtype=dtype, create=True, directory=base_dir)
                store.to_numpy()[:] = arr
                store.flush()
                stores[field_name] = store

            # Store node_list in compact Arrow IPC instead of multi-GB JSON (TD-010).
            nodes_table = pa_mod.table({"node": pa_mod.array(self.node_list, type=pa_mod.large_string())})
            with pa_mod.OSFile(tmp_nodes, "wb") as sink:
                with pa_ipc_mod.new_file(sink, nodes_table.schema) as writer:
                    writer.write_table(nodes_table)
            os.replace(tmp_nodes, nodes_path)

            meta_payload = {
                "schema_version": 2,
                "prefix": prefix,
                "num_nodes": self.num_nodes,
                "n_edges": self.n_edges,
                "num_predicates": self.num_predicates,
                "pred_list": self.pred_list,
                "nodes_file": nodes_file,
            }
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(meta_payload, f)
            os.replace(tmp_meta, meta_path)
        except BaseException:
            for st in stores.values():
                try:
                    st.unlink()
                except (BufferError, OSError):
                    try:
                        st.path.unlink(missing_ok=True)
                    except OSError:
                        pass
            for stale_path in (tmp_nodes, tmp_meta, nodes_path, meta_path):
                try:
                    if os.path.exists(stale_path):
                        os.unlink(stale_path)
                except OSError:
                    pass
            raise

        self._shared_graph_stores = stores
        self._shared_graph_aux_paths = [nodes_path, meta_path]
        self._shared_graph_is_owner = True
        self.edge_index = stores["edge_index"].to_torch()
        self.edge_attr = stores["edge_attr"].to_torch()
        self.edge_time = stores["edge_time"].to_torch()
        self.edge_numeric = stores["edge_numeric"].to_torch()
        print(f"  [SharedGraphStore] Published {self.n_edges:,} edges to {base_dir}/{prefix}_*.arrow")

        del edge_index_np, attr_np, time_np, numeric_np
        gc.collect()

    def _attach_shared_graph(self, base_dir: str, prefix: str) -> None:
        """Attach a worker rank zero-copy (read-only mmap) to the publishing rank's SharedGraphStore."""
        import pyarrow as pa_mod
        import pyarrow.ipc as pa_ipc_mod

        from event_jepa_cube.evaluation import SharedGraphStore

        meta_path = os.path.join(base_dir, f"{prefix}_meta.json")
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

        self.num_nodes = int(meta["num_nodes"])
        self.n_edges = int(meta["n_edges"])
        if "nodes_file" in meta:
            nodes_path = os.path.join(base_dir, str(meta["nodes_file"]))
            with pa_mod.memory_map(nodes_path, "r") as src:
                node_col = pa_ipc_mod.open_file(src).read_all().column("node")
            self.node_list = [str(s) for s in node_col.to_pylist()]
        else:
            nodes_path = ""
            self.node_list = [str(s) for s in meta["node_list"]]
        self.node_vocab = {s: i for i, s in enumerate(self.node_list)}
        self.pred_list = [str(p) for p in meta["pred_list"]]
        self.num_predicates = int(meta["num_predicates"])

        stores: dict[str, SharedGraphStore] = {}
        try:
            for field_name, shape, dtype in (
                ("edge_index", (2, self.n_edges), "int64"),
                ("edge_attr", (self.n_edges,), "int64"),
                ("edge_time", (self.n_edges,), "int64"),
                ("edge_numeric", (self.n_edges,), "float32"),
            ):
                stores[field_name] = SharedGraphStore(
                    f"{prefix}_{field_name}",
                    shape,
                    dtype=dtype,
                    create=False,
                    directory=base_dir,
                    readonly=True,
                )
        except BaseException:
            for st in stores.values():
                try:
                    st.close()
                except (BufferError, OSError):
                    pass
            raise

        self._shared_graph_stores = stores
        self._shared_graph_aux_paths = [p for p in (nodes_path, meta_path) if p]
        self._shared_graph_is_owner = False
        self.edge_index = stores["edge_index"].to_torch()
        self.edge_attr = stores["edge_attr"].to_torch()
        self.edge_time = stores["edge_time"].to_torch()
        self.edge_numeric = stores["edge_numeric"].to_torch()
        print(f"  [SharedGraphStore] Rank {self.rank} attached zero-copy read-only ({self.n_edges:,} edges)")

    def close_shared_graph_stores(self, *, unlink: bool | None = None, sync: bool | None = None) -> None:
        """Release mmap-backed graph views cleanly and unlink owner files without masking errors.

        When unwinding an active exception (``sys.exc_info()[0] is not None``) or
        when ``sync=False``, skips ``dist.barrier()`` to avoid hanging peer ranks,
        catches ``BufferError`` if a live traceback frame still holds an exported
        mmap buffer, and still unlinks owner files on POSIX so disk space is
        reclaimed on process exit.
        """
        import gc

        stores = getattr(self, "_shared_graph_stores", None)
        aux_paths = list(getattr(self, "_shared_graph_aux_paths", []) or [])
        if not stores and not aux_paths:
            return

        in_exception = sys.exc_info()[0] is not None
        should_unlink = bool(getattr(self, "_shared_graph_is_owner", False)) if unlink is None else bool(unlink)
        should_sync = (not in_exception) if sync is None else bool(sync)

        # Drop tensor/PyG Data references holding exported mmap buffers before closing mmaps.
        for attr in ("graph_data", "edge_index", "edge_attr", "edge_time", "edge_numeric", "unique_src"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()

        if should_unlink:
            if should_sync:
                # Wait for worker ranks to close their mmap views before unlinking on owner rank.
                self._barrier_if_distributed()
            for st in (stores or {}).values():
                try:
                    st.unlink()
                except BufferError:
                    # Live exception traceback still holds an exported buffer; on POSIX
                    # unlinking the path is safe and frees storage when the process exits.
                    try:
                        st.path.unlink(missing_ok=True)
                    except OSError:
                        pass
                except OSError:
                    pass
            for aux_path in aux_paths:
                try:
                    if os.path.exists(aux_path):
                        os.unlink(aux_path)
                except OSError:
                    pass
        else:
            for st in (stores or {}).values():
                try:
                    st.close()
                except (BufferError, OSError):
                    pass
            if should_sync:
                self._barrier_if_distributed()

        self._shared_graph_stores = {}
        self._shared_graph_aux_paths = []
        self._shared_graph_is_owner = False

    def _barrier_if_distributed(self) -> None:
        """Run a torch.distributed barrier only when a distributed process group is active."""
        if self.world_size > 1:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist.barrier()

    def _load_graph(self, parquet_path: str) -> None:
        """Load the materialized TKG from Parquet, using zero-copy SharedGraphStore in DDP (TD-010)."""
        import gc

        import torch

        use_shared = bool(self.cfg.use_shared_graph_store) and (self.world_size > 1 or bool(self.cfg.shared_graph_dir))
        if use_shared:
            base_dir, prefix, is_publisher = self._shared_graph_spec(parquet_path)
            if is_publisher:
                self._publish_shared_graph(parquet_path, base_dir, prefix)
                self._barrier_if_distributed()
            else:
                self._barrier_if_distributed()
                self._attach_shared_graph(base_dir, prefix)
            return

        edge_index_np, attr_np, time_np, numeric_np, node_list, pred_list = self._read_graph_arrays(parquet_path)
        self.num_nodes = len(node_list)
        self.n_edges = int(attr_np.shape[0])
        self.node_list = node_list
        self.node_vocab = {s: i for i, s in enumerate(node_list)}
        self.pred_list = pred_list
        self.num_predicates = len(pred_list)

        self.edge_index = torch.from_numpy(edge_index_np).to(torch.int64)
        self.edge_attr = torch.from_numpy(attr_np).to(torch.int64)
        self.edge_time = torch.from_numpy(time_np).to(torch.int64)
        self.edge_numeric = torch.from_numpy(numeric_np).to(torch.float32)

        del edge_index_np, attr_np, time_np, numeric_np
        gc.collect()

    def _barrier_main(self) -> None:
        """Barrier reached by rank 0 AFTER doing shared cache work."""
        if self.world_size > 1 and self.is_main:
            import torch.distributed as dist

            dist.barrier()

    def _barrier_non_main(self) -> None:
        """Barrier where non-main ranks wait for rank 0's shared cache work."""
        if self.world_size > 1 and not self.is_main:
            import torch.distributed as dist

            dist.barrier()

    def _build_vocab_cached(self) -> None:
        """Build node vocabulary, caching to volume (rank 0 writes)."""
        import os

        cache_path = os.path.join(self.cfg.artifact_dir, "node_vocab.json")
        os.makedirs(self.cfg.artifact_dir, exist_ok=True)

        if os.path.exists(cache_path):
            with open(cache_path) as f:
                cached = json.load(f)
            if cached.get("num_nodes") == self.num_nodes:
                if self.is_main:
                    print(f"  Node vocab cache hit ({self.num_nodes:,} nodes)")
                return

        if not self.is_main:
            return
        print(f"  Caching node vocab ({self.num_nodes:,} nodes)...")
        with open(cache_path, "w") as f:
            json.dump({"num_nodes": self.num_nodes, "num_predicates": self.num_predicates}, f)
        jepa_cache.commit()

    def _encode_ontology_cached(self, ontology_path: str) -> None:
        """Encode ontology texts with BGE-M3, with caching to volume."""
        import os

        import pyarrow.parquet as pq_mod
        import torch

        cache_path = os.path.join(self.cfg.artifact_dir, "ontology_bge_embeddings.pt")
        cache_meta_path = os.path.join(self.cfg.artifact_dir, "ontology_bge_meta.json")

        # Load ontology texts
        self.onto_indices = []
        self.onto_texts_matched = []
        ontology_node_ids = []
        ontology_texts = []

        if os.path.exists(ontology_path):
            onto_table = pq_mod.read_table(ontology_path)
            ontology_node_ids = onto_table.column("node_id").to_pylist()
            ontology_texts = onto_table.column("text_payload").to_pylist()
            del onto_table
        n_onto = len(ontology_node_ids)

        # Match ontology nodes to graph
        for nid, txt in zip(ontology_node_ids, ontology_texts, strict=False):
            if nid in self.node_vocab:
                self.onto_indices.append(self.node_vocab[nid])
                self.onto_texts_matched.append(txt)

        n_matched = len(self.onto_indices)
        print(f"  {n_onto:,} ontology nodes in parquet, {n_matched:,} matched in graph")

        # Check cache
        if os.path.exists(cache_path) and os.path.exists(cache_meta_path):
            with open(cache_meta_path) as f:
                meta = json.load(f)
            if meta.get("n_matched") == n_matched:
                print(f"  Ontology BGE cache hit ({n_matched:,} embeddings)")
                self.onto_raw_embeddings = torch.load(cache_path, weights_only=True)
                return

        if n_matched == 0:
            self.onto_raw_embeddings = None
            return

        # Encode with BGE-M3 locally
        print(f"  Encoding {n_matched:,} ontology texts with BGE-M3...")
        from transformers import AutoModel, AutoTokenizer

        bf16_ok = self.cfg.amp_dtype == "bfloat16" and getattr(torch.cuda, "is_bf16_supported", lambda: True)()
        bge_dtype = torch.bfloat16 if bf16_ok else torch.float16
        tokenizer = AutoTokenizer.from_pretrained(self.cfg.bge_model)
        model = (
            AutoModel.from_pretrained(
                self.cfg.bge_model,
                torch_dtype=bge_dtype,
            )
            .to(self.device)
            .eval()
        )

        all_onto_embs = []
        bs = self.cfg.bge_batch_size
        t0 = time.time()
        for i in range(0, n_matched, bs):
            batch_texts = self.onto_texts_matched[i : i + bs]
            tokens = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.cfg.bge_max_length,
            ).to(self.device)

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=bge_dtype):
                out = model(**tokens)
                cls_emb = out.last_hidden_state[:, 0, :]
                all_onto_embs.append(cls_emb.cpu().float())

            if (i // bs) % 50 == 0 and i > 0:
                print(f"    {i:,}/{n_matched:,} encoded")

        self.onto_raw_embeddings = torch.cat(all_onto_embs, dim=0)
        print(f"  Ontology encoded: {self.onto_raw_embeddings.shape} in {time.time() - t0:.1f}s")

        # Cache to volume
        os.makedirs(self.cfg.artifact_dir, exist_ok=True)
        torch.save(self.onto_raw_embeddings, cache_path)
        with open(cache_meta_path, "w") as f:
            json.dump({"n_matched": n_matched, "bge_model": self.cfg.bge_model}, f)
        jepa_cache.commit()
        print(f"  Ontology embeddings cached to {cache_path}")

        # Free BGE-M3
        del model, tokenizer
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        print("  BGE-M3 freed from VRAM")

    def _init_embeddings(self) -> None:
        """Initialize node embedding table with warm-start.

        V6.1 warm-start priority:
            1. V6 epoch 3 (128-dim, best available checkpoint)
            2. V5 epoch 1 (64-dim, pad with zeros to 128)
            3. Xavier uniform (cold start)
        """
        import os

        import torch
        import torch.nn as nn

        dim = self.cfg.latent_dim  # 128

        # Create embedding table. sparse=True: a dense gradient here is an
        # 18 GB allocation per step (35M x 128 fp32); sparse grads only carry
        # the rows touched by the batch. Requires emb_momentum=0 and
        # emb_weight_decay=0 (SGD supports sparse grads only without them).
        self.node_emb = nn.Embedding(self.num_nodes, dim, sparse=True).to(self.device)
        nn.init.xavier_uniform_(self.node_emb.weight)

        # V6.1: try V6 epoch 3 first (same dim, better quality)
        v6_emb_path = os.path.join(self.cfg.v6_artifact_dir, "node_emb_epoch_3.pt")
        v6_emb_alt = os.path.join(self.cfg.v6_artifact_dir, "node_embeddings.pt")

        # V5 epoch 1 fallback
        v5_emb_path = os.path.join(self.cfg.v5_artifact_dir, "node_emb_epoch_1.pt")
        v5_emb_alt = os.path.join(self.cfg.v5_artifact_dir, "node_embeddings.pt")

        # Priority: V6 > V5 > cold
        if os.path.exists(v6_emb_path):
            warm_path = v6_emb_path
        elif os.path.exists(v6_emb_alt):
            warm_path = v6_emb_alt
        elif os.path.exists(v5_emb_path):
            warm_path = v5_emb_path
        elif os.path.exists(v5_emb_alt):
            warm_path = v5_emb_alt
        else:
            warm_path = None

        if self.cfg.disable_warm_start:
            if self.is_main:
                print("  Warm-start disabled by config")
        elif self.cfg.effective_scope_filter:
            if self.is_main:
                print(
                    f"  Scoped subgraph mode ({self.cfg.effective_scope_filter}) — "
                    "skipping warm-start (different node vocab)"
                )
        elif warm_path is not None and os.path.exists(warm_path):
            if self.is_main:
                print(f"  Loading warm-start embeddings from {warm_path}...")
            v5_state = torch.load(warm_path, weights_only=True, map_location="cpu")

            if isinstance(v5_state, dict) and "weight" in v5_state:
                v5_emb = v5_state["weight"]
            elif isinstance(v5_state, torch.Tensor):
                v5_emb = v5_state
            else:
                v5_emb = None
                if self.is_main:
                    print("  Warning: checkpoint format not recognized, skipping warm-start")

            if v5_emb is not None:
                v5_dim = v5_emb.shape[1]
                if v5_emb.shape[0] == self.num_nodes:
                    if v5_dim < dim:
                        if self.is_main:
                            print(f"  Warm-start: padding {v5_dim} -> {dim} with zeros")
                        frozen_set = set(self.onto_indices)
                        instance_mask = torch.ones(self.num_nodes, dtype=torch.bool)
                        if frozen_set:
                            for idx in self.onto_indices:
                                instance_mask[idx] = False

                        with torch.no_grad():
                            chunk_size = 500_000
                            for start in range(0, self.num_nodes, chunk_size):
                                end = min(start + chunk_size, self.num_nodes)
                                chunk_mask = instance_mask[start:end]
                                if chunk_mask.any():
                                    v5_chunk = v5_emb[start:end][chunk_mask].to(self.device)
                                    # Zero-pad: cat[v5_emb, zeros]
                                    padded = torch.cat(
                                        [
                                            v5_chunk,
                                            torch.zeros(v5_chunk.shape[0], dim - v5_dim, device=self.device),
                                        ],
                                        dim=1,
                                    )
                                    indices = torch.arange(start, end, device=self.device)[chunk_mask]
                                    self.node_emb.weight[indices] = padded.float()

                        n_warm = instance_mask.sum().item()
                        if self.is_main:
                            print(f"  Warm-start: {n_warm:,} instance nodes padded {v5_dim} -> {dim}")
                    elif v5_dim == dim:
                        # Same dim — direct copy (V6 epoch 3 → V6.1)
                        if self.is_main:
                            print(f"  Warm-start: same dim ({v5_dim}), direct copy")
                        frozen_set = set(self.onto_indices)
                        instance_mask = torch.ones(self.num_nodes, dtype=torch.bool)
                        for idx in self.onto_indices:
                            instance_mask[idx] = False
                        with torch.no_grad():
                            chunk_size = 500_000
                            for start in range(0, self.num_nodes, chunk_size):
                                end = min(start + chunk_size, self.num_nodes)
                                chunk_mask = instance_mask[start:end]
                                if chunk_mask.any():
                                    v5_chunk = v5_emb[start:end][chunk_mask].to(self.device)
                                    indices = torch.arange(start, end, device=self.device)[chunk_mask]
                                    self.node_emb.weight[indices] = v5_chunk.float()
                        n_warm = instance_mask.sum().item()
                        if self.is_main:
                            print(f"  Warm-start: {n_warm:,} instance nodes copied")
                    else:
                        if self.is_main:
                            print(f"  Source dim ({v5_dim}) > target dim ({dim}), skipping warm-start")
                elif v5_emb.shape[0] != self.num_nodes:
                    if self.is_main:
                        print(f"  Node count mismatch ({v5_emb.shape[0]} vs {self.num_nodes}), skipping warm-start")
                del v5_emb
        else:
            if self.is_main:
                print("  No warm-start embeddings found, using random init")

        # Ontology projection: BGE 1024 -> latent_dim with Xavier init
        self.onto_projection = nn.Linear(self.cfg.bge_hidden_dim, dim, bias=False).to(self.device)
        nn.init.xavier_uniform_(self.onto_projection.weight)

        # Overwrite ontology node embeddings with projected BGE vectors.
        # Index assignment on the Parameter itself is an inplace op on a grad
        # leaf (and, on CUDA, the index tensor must live on the weight's
        # device). Write the storage via .data.index_copy_.
        self.n_frozen = 0
        if self.onto_raw_embeddings is not None and len(self.onto_indices) > 0:
            onto_idx_tensor = torch.tensor(self.onto_indices, dtype=torch.long, device=self.device)
            with torch.no_grad():
                projected = self.onto_projection(self.onto_raw_embeddings.to(self.device)).float()
                self.node_emb.weight.data.index_copy_(0, onto_idx_tensor, projected)
            self.n_frozen = len(self.onto_indices)
            print(
                f"  {self.n_frozen:,} ontology nodes -> frozen BGE-M3 embeddings ({self.cfg.bge_hidden_dim} -> {dim})"
            )
            print(f"  {self.num_nodes - self.n_frozen:,} instance nodes -> learnable")
            del self.onto_raw_embeddings

        # Create frozen mask
        self.frozen_mask = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device)
        if self.onto_indices:
            self.frozen_mask[torch.tensor(self.onto_indices, dtype=torch.long, device=self.device)] = True

        # Cache frozen embeddings for hard-reset after each optimizer step
        # (AdamW weight decay + momentum would otherwise drift frozen nodes)
        self.frozen_embs_cache = self.node_emb.weight[self.frozen_mask].detach().clone()

    def _build_graph_data(self) -> None:
        """Build PyG Data (when NeighborLoader is ready) or pure-PyTorch _GraphData."""
        import torch

        # Compute node_time: max edge timestamp per node
        print("  Computing node timestamps (max edge time per node)...")
        self.node_time = torch.zeros(self.num_nodes, dtype=torch.int64)
        src_nodes = self.edge_index[0]
        dst_nodes = self.edge_index[1]
        self.node_time.scatter_reduce_(0, src_nodes, self.edge_time, reduce="amax", include_self=False)
        self.node_time.scatter_reduce_(0, dst_nodes, self.edge_time, reduce="amax", include_self=False)
        print(f"  Node time range: {self.node_time.min().item()} -- {self.node_time.max().item()}")

        graph_kwargs: dict[str, Any] = {
            "x": torch.arange(self.num_nodes),
            "edge_index": self.edge_index,
            "edge_attr": self.edge_attr,
            "edge_time": self.edge_time,
            "edge_numeric": self.edge_numeric,  # V6 new
            "node_time": self.node_time,
            "num_nodes": self.num_nodes,
        }
        if neighbor_sampler_ready():
            from torch_geometric.data import Data

            self.graph_data: Any = Data(**graph_kwargs)
        else:
            self.graph_data = _GraphData(**graph_kwargs)

        # Nodes with edges (for training)
        self.unique_src = torch.unique(self.edge_index[0])
        print(f"  Nodes with outgoing edges: {self.unique_src.shape[0]:,}")

    # NOTE: the former _build_csr_cache was removed — it saved only a marker
    # file (PyG builds sampling structures per NeighborLoader instance, in
    # process; nothing was ever cached or reused). Fast sampling depends on
    # pyg-lib or torch-sparse in the training image — verified by
    # `--action smoke`. Without either, `require_neighbor_sampler` refuses
    # a graph over the full-graph cap before the first epoch.

    def _create_models(self) -> None:
        """Instantiate all V6 neural network models."""
        import copy

        cfg = self.cfg
        M = self.nn

        # Online encoder (V6: edge_feat_dim=112 with numeric)
        self.online_encoder = M["TemporalGPSEncoder"](cfg, self.num_predicates).to(self.device)

        # Target encoder (EMA, no grad)
        self.target_encoder = copy.deepcopy(self.online_encoder).to(self.device)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # Dense Temporal Predictor (replaces GraphPredictor + MultiTaskHead)
        self.predictor = M["DenseTemporalPredictor"](
            dim=cfg.latent_dim,
            time_dim=cfg.time_dim,
            hidden_mult=cfg.predictor_hidden_mult,
        ).to(self.device)

        # Weak-SIGReg loss (replaces VICReg)
        self.sigreg = M["WeakSIGRegLoss"]().to(self.device)

        # TGN Memory — V6.1: GPU-resident if H200 (141GB VRAM)
        self.tgn = M["TGNMemory"](
            num_nodes=self.num_nodes,
            mem_dim=cfg.tgn_dim,
            msg_dim=cfg.tgn_msg_dim,
            edge_feat_dim=cfg.edge_feat_dim,
            gpu_resident=cfg.tgn_on_gpu,
            device=self.device,
        )
        # Keep TGN parameters on GPU for gradient computation
        self.tgn.msg_fn = self.tgn.msg_fn.to(self.device)
        self.tgn.gru = self.tgn.gru.to(self.device)
        # V6.1: Move TGN memory buffer to GPU (H200 has 141GB — 9GB TGN fits)
        if cfg.tgn_on_gpu:
            self.tgn.move_memory_to_device(self.device)

        # Parameter counts
        n_encoder = sum(p.numel() for p in self.online_encoder.parameters())
        n_predictor = sum(p.numel() for p in self.predictor.parameters())
        n_emb = self.node_emb.weight.numel()
        n_tgn = sum(p.numel() for p in self.tgn.parameters())
        n_onto_proj = sum(p.numel() for p in self.onto_projection.parameters())

        print(f"\n{'=' * 50}")
        print("V6 Dense Temporal JEPA — Model Summary")
        print(f"{'=' * 50}")
        print(f"  Online encoder:     {n_encoder:,} params")
        print(f"  Predictor:          {n_predictor:,} params")
        print(f"  Node embeddings:    {n_emb:,} params ({n_emb * 4 / 1e9:.2f} GB)")
        print(f"  Onto projection:    {n_onto_proj:,} params")
        print(f"  TGN:                {n_tgn:,} params")
        tgn_loc = "GPU" if cfg.tgn_on_gpu else "CPU"
        print(f"  TGN memory:         {self.num_nodes * cfg.tgn_dim * 4 / 1e9:.2f} GB ({tgn_loc})")
        total_trainable = n_encoder + n_predictor + n_emb + n_tgn + n_onto_proj
        print(f"  Total trainable:    {total_trainable:,} params")
        print(f"  Loss:               L_dense_lookahead + {cfg.sigreg_lambda} * L_weak_sigreg")
        print("  Curriculum:         2 phases (foundation, temporal)")
        print(
            "  Edge features:      "
            f"pred({cfg.pred_emb_dim}) + time({cfg.time_dim}) + "
            f"numeric({cfg.numeric_dim}) = {cfg.edge_feat_dim}"
        )

        # Forward wrappers. self.online_encoder / self.predictor stay BARE
        # modules (EMA, checkpointing, and submodule access use them); the
        # *_fwd attributes are what _train_step calls. In DDP mode the
        # wrappers synchronize encoder/predictor gradients across ranks —
        # without them each rank trains a divergent encoder and only rank 0's
        # survives in the checkpoint (the V6.1/V6.2 4-GPU runs did exactly
        # that; embedding deltas were summed across ranks under 4 different
        # encoders).
        import torch

        self.encoder_fwd: Any = self.online_encoder
        self.predictor_fwd: Any = self.predictor
        self.target_fwd: Any = self.target_encoder

        if self.world_size > 1:
            from torch.nn.parallel import DistributedDataParallel as DDP

            # find_unused_parameters: rwse_proj exists but rwse is never fed,
            # so the encoder has genuinely unused params each step.
            # The predictor is NOT DDP-wrapped: the legacy lookahead loop runs
            # several predictor forwards before one backward, which DDP's
            # reducer does not support — its (small) grads are all-reduced
            # manually in _train_step, alongside the TGN's.
            ddp_device_ids = [self.local_rank] if self.device.type == "cuda" else None
            self.encoder_fwd = DDP(self.online_encoder, device_ids=ddp_device_ids, find_unused_parameters=True)
            if self.is_main:
                print(
                    f"\n  DDP wrapper active: encoder grads sync across {self.world_size} ranks "
                    "(predictor/TGN grads all-reduced manually)"
                )

        # torch.compile AFTER DDP (Dynamo's DDPOptimizer splits graphs at
        # bucket boundaries only when compiling the DDP-wrapped module).
        if cfg.use_compile:
            try:
                print("\n  Compiling encoder forwards with torch.compile (mode=default)...")
                self.encoder_fwd = torch.compile(self.encoder_fwd, mode="default")
                self.target_fwd = torch.compile(self.target_fwd, mode="default")
                print("  Encoders compiled (first batch will be slow due to tracing)")
            except Exception as exc:
                print(f"  torch.compile unavailable ({exc}); running eager")
                self.encoder_fwd = self.online_encoder
                self.target_fwd = self.target_encoder
                self.cfg.use_compile = False

    def _create_optimizer(self) -> None:
        """Create split optimizers and AMP scaler.

        The embedding table is too large for AdamW state at 128 dims:
        35.2M x 128 parameters implies ~36 GB of optimizer buffers for
        exp_avg and exp_avg_sq alone. Keep `node_emb` on plain SGD and
        use AdamW only for the smaller neural modules.
        """
        import torch

        cfg = self.cfg
        self.emb_trainable = list(self.node_emb.parameters())
        self.net_trainable = (
            list(self.online_encoder.parameters())
            + list(self.predictor.parameters())
            + list(self.onto_projection.parameters())
            + list(self.tgn.msg_fn.parameters())
            + list(self.tgn.gru.parameters())
        )
        self.trainable = self.emb_trainable + self.net_trainable

        if cfg.emb_momentum != 0.0 or cfg.emb_weight_decay != 0.0:
            raise ValueError("node_emb uses sparse gradients; SGD requires emb_momentum=0 and emb_weight_decay=0")
        self.optimizer_emb = torch.optim.SGD(
            self.emb_trainable,
            lr=cfg.lr * cfg.emb_lr_mult,
            momentum=cfg.emb_momentum,
            weight_decay=cfg.emb_weight_decay,
        )
        self.optimizer_net = torch.optim.AdamW(
            self.net_trainable,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)

    def _get_phase(self, epoch: int) -> CurriculumPhase:
        """Return the current CurriculumPhase for the given epoch.

        In single-hospital mode (hospital_filter set), overrides:
        - TGN enabled from tgn_from_epoch (default 0 for fast test)
        - node_sample_frac = 1.0 (small graph, no sampling needed)
        """
        for phase in CURRICULUM_PHASES_V6:
            if phase.epoch_start <= epoch < phase.epoch_end:
                p = phase
                break
        else:
            p = CURRICULUM_PHASES_V6[-1]

        # Single-hospital override: TGN from epoch 0, 100% sampling
        if self.cfg.hospital_filter:
            p = CurriculumPhase(
                name=p.name,
                epoch_start=p.epoch_start,
                epoch_end=p.epoch_end,
                num_neighbors=p.num_neighbors,
                tgn_enabled=(epoch >= self.cfg.tgn_from_epoch),
                node_sample_frac=1.0,
            )
        return p

    def _create_loader(self, phase: CurriculumPhase) -> tuple[Any, Any]:
        """Create NeighborLoader with curriculum-appropriate hops.

        V6.1 DDP: each rank gets a disjoint shard of input_nodes.
        A graph over the full-graph cap refuses here when neither pyg-lib
        nor torch-sparse can sample, including a direct call that skipped
        `train`.
        """
        import torch

        require_neighbor_sampler(self.num_nodes, self.n_edges)

        input_nodes = self.unique_src
        if phase.node_sample_frac < 1.0:
            n_sample = int(len(input_nodes) * phase.node_sample_frac)
            perm = torch.randperm(len(input_nodes))[:n_sample]
            input_nodes = input_nodes[perm]
            if self.is_main:
                print(f"  Sampling {n_sample:,} / {len(self.unique_src):,} nodes for phase '{phase.name}'")

        # V6.1 DDP: shard input nodes across ranks
        if self.world_size > 1:
            total = len(input_nodes)
            per_rank = total // self.world_size
            start = self.rank * per_rank
            end = start + per_rank if self.rank < self.world_size - 1 else total
            input_nodes = input_nodes[start:end]
            if self.is_main:
                print(f"  DDP: rank {self.rank} gets {len(input_nodes):,} / {total:,} nodes")

        loader_kwargs: dict[str, Any] = {
            "num_neighbors": phase.num_neighbors,
            "batch_size": self.cfg.batch_size,
            "input_nodes": input_nodes,
            "shuffle": True,
            "num_workers": self.cfg.num_workers,
        }
        # prefetch_factor / persistent_workers are illegal when workers == 0
        # (DataLoader raises). pin_memory is only useful for a CUDA device.
        if self.cfg.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = self.cfg.prefetch_factor
            loader_kwargs["pin_memory"] = self.device.type == "cuda"
        if neighbor_sampler_ready():
            from torch_geometric.loader import NeighborLoader

            loader: Any = NeighborLoader(self.graph_data, **loader_kwargs)
        else:
            if self.is_main:
                print(
                    "  NeighborLoader sampler missing; full-graph batches stay "
                    f"under {_FULL_GRAPH_LOADER_MAX_NODES:,} nodes and "
                    f"{_FULL_GRAPH_LOADER_MAX_EDGES:,} edges"
                )
            loader = _FullGraphLoader(self.graph_data, input_nodes, self.cfg.batch_size)
        return loader, input_nodes

    def _lr_schedule(self, step: int, total_steps: int) -> float:
        """Warmup + cosine annealing LR schedule."""
        warmup_steps = int(total_steps * self.cfg.warmup_frac)
        warmup_steps = max(warmup_steps, 100)

        if step < warmup_steps:
            return 0.1 + 0.9 * (step / warmup_steps)
        else:
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))

    def _compute_dense_lookahead_loss(
        self,
        ctx_repr: torch.Tensor,
        ema_target: torch.Tensor,
        batch_node_time: torch.Tensor,
        B: int,
    ) -> torch.Tensor:
        """Compute the legacy cross-entity Dense Temporal Lookahead loss.

        Sorts the batch's seed nodes chronologically; seed i predicts the EMA
        representation of seed i+k at that seed's timestamp. NOTE: seeds are
        randomly sampled nodes, so consecutive-in-time seeds are generally
        UNRELATED entities — this objective predicts a time-conditioned
        population representation, not an entity's own future. Kept for
        continuity with the trained V6.2 checkpoints; lookahead_mode
        "same_entity" is the entity-grounded alternative (A/B before
        committing a full run to either).

        Args:
            ctx_repr: (N_batch, dim) online encoder output
            ema_target: (N_batch, dim) EMA target output (detached)
            batch_node_time: (N_batch,) node timestamps
            B: number of seed nodes

        Returns:
            dense_loss: scalar
        """
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        device = self.device

        ctx_B = ctx_repr[:B]  # (B, dim) — seed node context
        ema_B = ema_target[:B]  # (B, dim) — seed node EMA targets

        if B <= cfg.lookahead_steps:
            # Not enough nodes for multi-step prediction — single step
            dummy_dt = torch.ones(B, device=device) * 86400.0  # 1 day
            z_pred = self.predictor_fwd(ctx_B, dummy_dt)
            return F.mse_loss(z_pred, ema_B)

        total_loss = torch.tensor(0.0, device=device)
        n_terms = 0

        # Use node timestamps to compute realistic delta-t offsets
        # FIX: NeighborLoader uses shuffle=True — seed nodes are in random order.
        # Must sort chronologically before shifting, otherwise we predict random
        # patients' futures from unrelated patients' contexts.
        times_B = batch_node_time[:B].float()
        sorted_idx = torch.argsort(times_B)
        ctx_B = ctx_B[sorted_idx]
        ema_B = ema_B[sorted_idx]
        times_B = times_B[sorted_idx]

        for k in range(cfg.lookahead_steps):
            # Shift target by k positions (now correctly time-ordered)
            shift = k + 1
            if shift >= B:
                break

            # Target: EMA embeddings shifted by k positions
            shifted_target = ema_B[shift:]  # (B - shift, dim)
            context = ctx_B[: B - shift]  # (B - shift, dim)

            # Delta-t: time difference between context and shifted target
            dt = (times_B[shift:] - times_B[: B - shift]).clamp(min=1.0)  # (B - shift,)

            # Predict
            z_pred = self.predictor_fwd(context, dt)  # (B - shift, dim)

            # Continuous time decay: 7-day half-life
            # Each node gets its own weight based on actual chronological gap,
            # not array index. ICU events 10 min apart get ~1.0 weight;
            # outpatient visits 6 months apart get ~0.0 weight.
            half_life_sec = 7.0 * 86400.0  # 7 days
            decay_rate = math.log(2) / half_life_sec
            weights = torch.exp(-decay_rate * dt)  # (B - shift,)

            # Per-node weighted MSE (unreduced then weighted)
            step_loss = F.mse_loss(z_pred, shifted_target.detach(), reduction="none").mean(dim=-1)
            weighted_loss = (weights * step_loss).mean()
            total_loss = total_loss + weighted_loss
            n_terms += 1

        if n_terms > 0:
            total_loss = total_loss / n_terms

        return total_loss

    def _step_sparse_embeddings(self) -> None:
        """SGD step for the sparse node embedding, outside GradScaler.

        CUDA GradScaler unscale is implemented only for dense tensors. The
        embedding table is `sparse=True`, so its grad must be divided by the
        loss scale here and stepped with plain SGD.
        """
        import torch

        grad = self.node_emb.weight.grad
        if grad is None:
            return
        scale = 1.0
        if self.cfg.use_amp:
            scale = float(self.scaler.get_scale())
        if scale != 1.0 and math.isfinite(scale):
            if grad.is_sparse:
                coalesced = grad.coalesce()
                grad = torch.sparse_coo_tensor(
                    coalesced.indices(),
                    coalesced.values() / scale,
                    size=coalesced.size(),
                    device=coalesced.device,
                    dtype=coalesced.dtype,
                )
            else:
                grad = grad / scale
            self.node_emb.weight.grad = grad
        grad = self.node_emb.weight.grad
        if grad is None:
            return
        values = grad.coalesce().values() if grad.is_sparse else grad
        if not torch.isfinite(values).all():
            if self.is_main:
                print("  [emb] skipping sparse step; non-finite gradient")
            return
        self.optimizer_emb.step()

    def _train_step(
        self,
        batch: Any,
        phase: CurriculumPhase,
        total_steps: int,
        total_expected_steps: int,
    ) -> dict[str, float]:
        """Single training step: forward + loss + backward + EMA + TGN.

        V6 loss: L = L_dense_lookahead + lambda * L_weak_sigreg
        That's it. Two terms.
        """
        import torch
        import torch.nn as nn

        cfg = self.cfg
        device = self.device

        batch = batch.to(device, non_blocking=True)
        B = batch.batch_size

        # LR schedule
        lr_mult = self._lr_schedule(total_steps, total_expected_steps)
        for pg in self.optimizer_net.param_groups:
            pg["lr"] = cfg.lr * lr_mult
        for pg in self.optimizer_emb.param_groups:
            pg["lr"] = cfg.lr * cfg.emb_lr_mult * lr_mult

        # AMP context
        amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=cfg.use_amp):
            # Get node features from embedding table
            x = self.node_emb(batch.x.to(device))  # (N_batch, 128)

            # Temporal and numeric info
            batch_node_time = batch.node_time.to(device) if hasattr(batch, "node_time") else None
            batch_edge_time = batch.edge_time.to(device) if hasattr(batch, "edge_time") else None
            batch_edge_numeric = batch.edge_numeric.to(device) if hasattr(batch, "edge_numeric") else None
            batch_vec = (
                batch.batch.to(device)
                if getattr(batch, "batch", None) is not None
                else torch.zeros(x.shape[0], dtype=torch.long, device=device)
            )
            edge_index_dev = batch.edge_index.to(device)
            edge_attr_dev = batch.edge_attr.to(device)

            # Add TGN memory if enabled in this phase. The batch's edges are
            # integrated into memory INSIDE the gradient path so the loss
            # trains msg_fn/GRU (they previously only ran under no_grad and
            # stayed at random init); the buffer commit happens after the
            # optimizer step.
            tgn_commit: tuple[Any, Any] | None = None
            if phase.tgn_enabled:
                batch_node_ids = batch.x.to(device)
                tgn_mem = self.tgn.get_memory(batch_node_ids, device)  # stale, no grad
                if edge_index_dev.size(1) > 0:
                    # Edge features are detached: TGN trains via msg_fn/GRU
                    # only, so encoder submodules aren't used outside the DDP
                    # forward (which would break gradient bucketing).
                    with torch.no_grad():
                        pred_e = self.online_encoder.pred_emb(edge_attr_dev)
                        if batch_edge_time is not None and batch_node_time is not None:
                            dt_e = batch_node_time[edge_index_dev[1]] - batch_edge_time
                            phi_t = self.online_encoder.time_encoder(dt_e)
                        else:
                            phi_t = torch.zeros(pred_e.size(0), cfg.time_dim, device=device)
                        if batch_edge_numeric is not None:
                            num_e = self.online_encoder.numeric_encoder(batch_edge_numeric)
                        else:
                            num_e = torch.zeros(pred_e.size(0), cfg.numeric_dim, device=device)
                        edge_feat = self.online_encoder.edge_proj(torch.cat([pred_e, phi_t, num_e], dim=-1))
                    tgn_mem, unique_local, new_mem = self.tgn.integrate_batch(
                        tgn_mem, edge_index_dev[0], edge_index_dev[1], edge_feat
                    )
                    tgn_commit = (batch_node_ids[unique_local], new_mem)
                # Additive fusion: TGN 64-dim fills the tail "temporal slots"
                # of the 128-dim latent
                if tgn_mem.shape[1] < cfg.latent_dim:
                    tgn_mem_full = torch.cat(
                        [
                            torch.zeros(
                                tgn_mem.shape[0],
                                cfg.latent_dim - cfg.tgn_dim,
                                device=device,
                                dtype=tgn_mem.dtype,
                            ),
                            tgn_mem,
                        ],
                        dim=-1,
                    )
                else:
                    tgn_mem_full = tgn_mem
                x = x + tgn_mem_full

            if cfg.lookahead_mode == "same_entity":
                # Same-entity objective: the online encoder sees only edges up
                # to a per-batch cutoff t_c; each seed predicts its OWN
                # full-history EMA representation at dt = t_last - t_c. Causal
                # (context genuinely cannot see past t_c) and entity-grounded
                # (no cross-patient pairing).
                if batch_edge_time is not None and batch_edge_time.numel() > 0:
                    q = 0.3 + 0.4 * torch.rand((), device=device)
                    t_c = torch.quantile(batch_edge_time.float(), q)
                else:
                    t_c = torch.tensor(0.0, device=device)
                ctx_mask = (
                    batch_edge_time.float() <= t_c
                    if batch_edge_time is not None
                    else torch.ones(edge_index_dev.size(1), dtype=torch.bool, device=device)
                )

                ctx_repr = self.encoder_fwd(
                    x,
                    edge_index_dev[:, ctx_mask],
                    edge_attr_dev[ctx_mask],
                    node_time=batch_node_time,
                    edge_time=batch_edge_time[ctx_mask] if batch_edge_time is not None else None,
                    edge_numeric=batch_edge_numeric[ctx_mask] if batch_edge_numeric is not None else None,
                    batch=batch_vec,
                )
                with torch.no_grad():
                    x_target = self.node_emb(batch.x.to(device))
                    if phase.tgn_enabled:
                        x_target = x_target + tgn_mem_full.detach()
                    tgt_repr = self.target_fwd(
                        x_target,
                        edge_index_dev,
                        edge_attr_dev,
                        node_time=batch_node_time,
                        edge_time=batch_edge_time,
                        edge_numeric=batch_edge_numeric,
                        batch=batch_vec,
                    )

                seed_time = (
                    batch_node_time[:B].float()
                    if batch_node_time is not None
                    else torch.full((B,), float(t_c.item()), device=device)
                )
                dt = (seed_time - t_c).clamp(min=1.0)
                valid = (seed_time > t_c).float()
                z_pred = self.predictor_fwd(ctx_repr[:B], dt)
                per_seed = torch.nn.functional.mse_loss(z_pred, tgt_repr[:B].detach(), reduction="none").mean(dim=-1)
                dense_loss = (valid * per_seed).sum() / valid.sum().clamp(min=1.0)
            else:
                # Legacy cross-entity objective (V6.2): batch seeds sorted by
                # time; seed i predicts seed i+k's EMA representation.
                ctx_repr = self.encoder_fwd(
                    x,
                    edge_index_dev,
                    edge_attr_dev,
                    node_time=batch_node_time,
                    edge_time=batch_edge_time,
                    edge_numeric=batch_edge_numeric,
                    batch=batch_vec,
                )
                with torch.no_grad():
                    x_target = self.node_emb(batch.x.to(device))
                    if phase.tgn_enabled:
                        x_target = x_target + tgn_mem_full.detach()
                    tgt_repr = self.target_fwd(
                        x_target,
                        edge_index_dev,
                        edge_attr_dev,
                        node_time=batch_node_time,
                        edge_time=batch_edge_time,
                        edge_numeric=batch_edge_numeric,
                        batch=batch_vec,
                    )
                assert batch_node_time is not None
                dense_loss = self._compute_dense_lookahead_loss(ctx_repr, tgt_repr.detach(), batch_node_time, B)

            # LOSS 2: Weak-SIGReg (off-diagonal covariance only)
            sigreg_loss = self.sigreg(ctx_repr[:B])

            # TOTAL LOSS: L = L_dense + lambda * L_sigreg
            loss = dense_loss + cfg.sigreg_lambda * sigreg_loss

        # Backward with scaler
        self.optimizer_emb.zero_grad(set_to_none=True)
        self.optimizer_net.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        # GradScaler cannot unscale sparse CUDA embedding grads
        # ("_amp_foreach_non_finite_check_and_unscale_cuda" is dense-only).
        # Divide the sparse values by the current loss scale and step SGD
        # ourselves; the dense net stays on the scaler.
        self._step_sparse_embeddings()

        # V6.2 FIX: Gradient diagnostic — verify embeddings receive gradients
        if self.total_steps < 5 and self.is_main:
            g = self.node_emb.weight.grad
            if g is None:
                print(f"  [DIAG] step={self.total_steps} emb_grad=None (NO GRADIENT!)")
            elif g.is_sparse:
                gc_ = g.coalesce()
                print(
                    f"  [DIAG] step={self.total_steps} emb_grad_norm={gc_.values().norm().item():.6f} "
                    f"sparse_rows={gc_.indices().shape[1]:,}"
                )
            else:
                g_norm = g.norm().item()
                g_nnz_sample = (g[:1000] != 0).any(dim=1).sum().item()
                print(
                    f"  [DIAG] step={self.total_steps} emb_grad_norm={g_norm:.6f} "
                    f"nonzero_rows(sample 1K)={g_nnz_sample}/1000"
                )

        # DDP: encoder grads sync via the DDP wrapper; predictor and TGN
        # msg_fn/GRU run outside it — reduce their grads manually.
        if self.world_size > 1:
            import torch.distributed as dist

            manual_sync = list(self.predictor.parameters())
            if phase.tgn_enabled:
                manual_sync += list(self.tgn.msg_fn.parameters()) + list(self.tgn.gru.parameters())
            for p in manual_sync:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        self.scaler.unscale_(self.optimizer_net)
        nn.utils.clip_grad_norm_(self.net_trainable, cfg.grad_clip)
        self.scaler.step(self.optimizer_net)
        self.scaler.update()

        # FIX: Hard-reset frozen ontology nodes (zeroing grad is insufficient —
        # AdamW weight decay + momentum buffers still mutate frozen embeddings)
        if self.n_frozen > 0:
            with torch.no_grad():
                frozen = self.frozen_embs_cache.to(self.node_emb.weight.device)
                self.node_emb.weight.data[self.frozen_mask] = frozen

        # EMA update
        progress = total_steps / max(total_expected_steps, 1)
        tau = cfg.ema_tau_start + (cfg.ema_tau_end - cfg.ema_tau_start) * progress
        with torch.no_grad():
            for pe, po in zip(self.target_encoder.parameters(), self.online_encoder.parameters(), strict=False):
                pe.data.mul_(tau).add_(po.data, alpha=1 - tau)

        # TGN memory commit (integration happened in the gradient path above)
        if tgn_commit is not None:
            with torch.no_grad():
                self.tgn.commit_batch(tgn_commit[0], tgn_commit[1])

        metrics = {
            "total_loss": loss.item(),
            "dense_loss": dense_loss.item(),
            "sigreg_loss": sigreg_loss.item(),
            "lr": cfg.lr * lr_mult,
            "tau": tau,
        }
        return metrics

    def _checkpoint(self, epoch: int) -> None:
        """Save one full checkpoint and drop older checkpoint_epoch files.

        The embedding table stays inside the checkpoint so resume still
        restores it. A separate node_emb_epoch file is not written;
        node_embeddings.pt is written once by _save_final_artifacts.
        checkpoint_latest.json stays a pointer. checkpoint_latest.pt is
        not written.
        """
        import torch

        ckpt_dir = self.cfg.artifact_dir
        os.makedirs(ckpt_dir, exist_ok=True)

        ckpt = {
            "epoch": epoch,
            "total_steps": self.total_steps,
            "node_emb_weight": self.node_emb.weight.detach().cpu(),  # V6.2 FIX: persist embeddings
            "optimizer_emb": self.optimizer_emb.state_dict(),
            "optimizer_net": self.optimizer_net.state_dict(),
            "scaler": self.scaler.state_dict(),
            "online_encoder": self.online_encoder.state_dict(),
            "target_encoder": self.target_encoder.state_dict(),
            "predictor": self.predictor.state_dict(),
            "onto_projection": self.onto_projection.state_dict(),
            "tgn_msg_fn": self.tgn.msg_fn.state_dict(),
            "tgn_gru": self.tgn.gru.state_dict(),
            "tgn_memory": self.tgn.state_for_checkpoint(),
            "rng_cpu": torch.random.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            "losses_log": self.losses_log,
            "config": self.cfg.to_json(),
        }
        ckpt_name = f"checkpoint_epoch_{epoch + 1}.pt"
        torch.save(ckpt, os.path.join(ckpt_dir, ckpt_name))

        # Latest pointer is a tiny JSON, not a second copy of the checkpoint.
        # The pointer is written before older epoch files are removed, so a
        # crash during the save still leaves the previous checkpoint in place.
        with open(os.path.join(ckpt_dir, "checkpoint_latest.json"), "w") as f:
            json.dump({"checkpoint": ckpt_name, "epoch": epoch}, f)
        removed = _retain_latest_epoch_checkpoint(ckpt_dir, ckpt_name)

        # Save config
        with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
            f.write(self.cfg.to_json())

        jepa_cache.commit()
        print(f"  Checkpoint saved: epoch {epoch + 1} ({ckpt_name}, removed {removed} older)")

    def _resume_checkpoint(self) -> None:
        """Load and restore all state from checkpoint if available."""
        import torch

        if self.cfg.hospital_filter:
            print(f"  Single-hospital mode ({self.cfg.hospital_filter}) — skipping checkpoint resume")
            return

        # Prefer the JSON pointer; fall back to the legacy full-copy latest.
        pointer_path = os.path.join(self.cfg.artifact_dir, "checkpoint_latest.json")
        legacy_path = os.path.join(self.cfg.artifact_dir, "checkpoint_latest.pt")
        ckpt_path = None
        if os.path.exists(pointer_path):
            with open(pointer_path) as f:
                pointer = json.load(f)
            candidate = os.path.join(self.cfg.artifact_dir, pointer.get("checkpoint", ""))
            if os.path.exists(candidate):
                ckpt_path = candidate
        if ckpt_path is None and os.path.exists(legacy_path):
            ckpt_path = legacy_path
        if ckpt_path is None:
            print("  No checkpoint found, starting fresh")
            return

        print(f"  Resuming from checkpoint {os.path.basename(ckpt_path)}...")
        ckpt = torch.load(ckpt_path, weights_only=False)

        node_emb_weight = ckpt.get("node_emb_weight")
        if isinstance(node_emb_weight, torch.Tensor):
            expected_shape = tuple(self.node_emb.weight.shape)
            actual_shape = tuple(node_emb_weight.shape)
            if actual_shape != expected_shape:
                print(f"  Checkpoint shape mismatch ({actual_shape} vs {expected_shape}) — skipping checkpoint resume")
                return

        self.start_epoch = ckpt["epoch"] + 1
        self.total_steps = ckpt["total_steps"]
        self.losses_log = ckpt.get("losses_log", [])

        # V6.2 FIX: Restore node embeddings from checkpoint (fixes amnesia bug)
        if isinstance(node_emb_weight, torch.Tensor):
            with torch.no_grad():
                self.node_emb.weight.copy_(node_emb_weight.to(self.device))
            print(f"  Restored node_emb from checkpoint ({node_emb_weight.shape})")
        else:
            print("  WARNING: Checkpoint has no node_emb_weight — using warm-start (legacy V6 checkpoint)")

        # _clean_state_dict: current checkpoints save bare-module keys; legacy
        # V6.2 checkpoints carry "_orig_mod." (compiled) prefixes.
        self.online_encoder.load_state_dict(_clean_state_dict(ckpt["online_encoder"]))
        self.target_encoder.load_state_dict(_clean_state_dict(ckpt["target_encoder"]))
        self.predictor.load_state_dict(_clean_state_dict(ckpt["predictor"]))

        if "onto_projection" in ckpt:
            self.onto_projection.load_state_dict(ckpt["onto_projection"])

        self.tgn.msg_fn.load_state_dict(ckpt["tgn_msg_fn"])
        self.tgn.gru.load_state_dict(ckpt["tgn_gru"])

        if "tgn_memory" in ckpt:
            self.tgn.load_checkpoint_state(ckpt["tgn_memory"])

        if "optimizer_emb" in ckpt and "optimizer_net" in ckpt:
            self.optimizer_emb.load_state_dict(ckpt["optimizer_emb"])
            self.optimizer_net.load_state_dict(ckpt["optimizer_net"])
        else:
            print("  Legacy checkpoint optimizer state detected; reinitializing optimizers for SGD/AdamW split")
        self.scaler.load_state_dict(ckpt["scaler"])

        if "rng_cpu" in ckpt:
            torch.random.set_rng_state(ckpt["rng_cpu"])
        if "rng_cuda" in ckpt:
            torch.cuda.set_rng_state(ckpt["rng_cuda"])

        print(f"  Resumed from epoch {self.start_epoch}, step {self.total_steps}")

    def _save_epoch_start_emb(self) -> None:
        """V6.2: Snapshot embedding state at epoch start for delta sync.

        Stored on CPU to avoid GPU OOM (18GB on CPU is fine, on GPU it's tight).
        """
        if self.world_size <= 1:
            return
        self._epoch_start_emb = self.node_emb.weight.data.detach().cpu()

    def _sync_embeddings(self) -> None:
        """V6.2 DDP: delta-based sync — each rank contributes only its shard's updates.

        Each rank processes a disjoint shard of nodes. Simple AVG would dilute
        updates by world_size (each rank keeps 3/4 of nodes at warm-start).
        Instead: compute delta from epoch start, SUM deltas, apply in-place.

        Memory-safe: snapshot on CPU, delta computed in chunks to avoid 3x GPU copy.
        """
        import torch
        import torch.distributed as dist

        if self.world_size <= 1:
            return

        with torch.no_grad():
            # Chunked sub/add to avoid 18GB temp allocation on GPU
            CHUNK = 2_000_000  # ~1GB per chunk at 128-dim float32
            W = self.node_emb.weight.data
            S = self._epoch_start_emb
            N = W.shape[0]

            # Step 1: W = W - S (delta, in chunks)
            for i in range(0, N, CHUNK):
                W[i : i + CHUNK].sub_(S[i : i + CHUNK].to(self.device))

            # Step 2: SUM deltas across ranks
            dist.all_reduce(W, op=dist.ReduceOp.SUM)

            # Step 3: W = S + W (base + summed deltas, in chunks)
            for i in range(0, N, CHUNK):
                W[i : i + CHUNK].add_(S[i : i + CHUNK].to(self.device))

            # Free the CPU snapshot
            del self._epoch_start_emb

    def _sync_tgn_memory(self) -> None:
        """V6.1 DDP: all-reduce TGN memory across ranks at epoch boundaries."""
        import torch
        import torch.distributed as dist

        if self.world_size <= 1:
            return

        memory = cast(torch.Tensor, self.tgn.memory)
        with torch.no_grad():
            dist.all_reduce(memory, op=dist.ReduceOp.AVG)

    def train(self) -> TrainResult:
        """Main training loop over epochs/batches with 2-phase curriculum.

        DDP: each rank processes a shard of input nodes. Encoder grads sync
        per step via the DDP wrapper; predictor/TGN grads are all-reduced
        manually in _train_step; embeddings + TGN memory sync at epoch
        boundaries via all-reduce.

        Refuses before the first epoch when the graph is over the full-graph
        cap and neither pyg-lib nor torch-sparse can sample neighborhoods.
        """
        require_neighbor_sampler(self.num_nodes, self.n_edges)
        cfg = self.cfg

        # Estimate total steps (per rank)
        steps_per_epoch = len(self.unique_src) // cfg.batch_size
        steps_per_rank = steps_per_epoch // max(self.world_size, 1)
        total_expected_steps = cfg.epochs * steps_per_rank

        if self.is_main:
            print(f"\n{'=' * 60}")
            header = (
                "V6.1 Dense Temporal JEPA Training (DDP)"
                if self.world_size > 1
                else "V6.1 Dense Temporal JEPA Training"
            )
            print(header)
            print(f"{'=' * 60}")
            print(f"  Nodes:          {self.num_nodes:,}")
            print(f"  Edges:          {self.n_edges:,}")
            print(f"  Predicates:     {self.num_predicates}")
            print(f"  Latent dim:     {cfg.latent_dim}")
            print(
                f"  Edge feat dim:  {cfg.edge_feat_dim} "
                f"(pred={cfg.pred_emb_dim} + time={cfg.time_dim} + num={cfg.numeric_dim})"
            )
            print(f"  GPS layers:     {cfg.gps_layers}")
            print(f"  GPS heads:      {cfg.gps_heads}")
            eff_bs = cfg.batch_size * self.world_size
            print(f"  Batch size:     {cfg.batch_size} × {self.world_size} GPUs = {eff_bs} effective")
            print(f"  Epochs:         {cfg.epochs} (starting from {self.start_epoch})")
            print(f"  Est. steps/ep:  {steps_per_rank:,} per rank ({steps_per_epoch:,} total)")
            print(f"  Est. total:     {total_expected_steps:,} per rank")
            print(f"  AMP:            {cfg.use_amp} ({cfg.amp_dtype})")
            print(f"  Frozen onto:    {self.n_frozen:,}")
            print(f"  SIGReg lambda:  {cfg.sigreg_lambda}")
            print(f"  DDP:            {self.world_size} GPUs")
            print(f"  torch.compile:  {cfg.use_compile}")
            print(f"  TGN on GPU:     {cfg.tgn_on_gpu}")
            ep_foundation = CURRICULUM_PHASES_V6[0].epoch_end
            ep_temporal = CURRICULUM_PHASES_V6[1].epoch_end
            print(
                f"  Curriculum:     foundation (ep 0-{ep_foundation - 1}, no TGN) "
                f"-> temporal (ep {ep_foundation}-{ep_temporal - 1}, TGN on)"
            )

        t_train = time.time()
        current_phase_name = None

        for epoch in range(self.start_epoch, cfg.epochs):
            phase = self._get_phase(epoch)

            # Phase transition logging
            if phase.name != current_phase_name:
                current_phase_name = phase.name
                if self.is_main:
                    print(f"\n>>> Phase: {phase.name} (epochs {phase.epoch_start}-{phase.epoch_end - 1})")
                    print(f"    Hops: {phase.num_neighbors}")
                    print(f"    TGN:  {phase.tgn_enabled}")
                    print(f"    Loss: L_dense_lookahead + {cfg.sigreg_lambda} * L_weak_sigreg")

                # Detach TGN memory at phase transition if newly enabled
                if phase.tgn_enabled and epoch == phase.epoch_start:
                    self.tgn.detach_memory()

            # V6.2: Snapshot embeddings for delta sync at epoch end
            self._save_epoch_start_emb()

            # Create loader for this phase (auto-sharded by rank)
            loader: Any = None
            batch: Any = None
            epoch_batches = 0
            epoch_t0 = time.time()
            try:
                loader, _ = self._create_loader(phase)
                for batch in loader:
                    metrics = self._train_step(batch, phase, self.total_steps, total_expected_steps)

                    self.total_steps += 1
                    epoch_batches += 1
                    self.losses_log.append(metrics)

                    # Logging every N batches (rank 0 only)
                    if self.is_main and epoch_batches % cfg.log_every == 0:
                        elapsed = time.time() - epoch_t0
                        batch_per_s = epoch_batches / elapsed if elapsed > 0 else 0

                        parts = [
                            f"epoch {epoch + 1} batch {epoch_batches}",
                            f"total={metrics['total_loss']:.4f}",
                            f"dense={metrics['dense_loss']:.4f}",
                            f"sigreg={metrics['sigreg_loss']:.4f}",
                            f"lr={metrics['lr']:.2e}",
                            f"{batch_per_s:.1f} b/s",
                            f"phase={phase.name}",
                        ]
                        if self.world_size > 1:
                            parts.append(f"rank=0/{self.world_size}")
                        print("  " + " | ".join(parts))
            finally:
                # Release NeighborLoader and last batch before unwinding so
                # SharedGraphStore mmap views do not hit BufferError on error exit.
                loader = None
                batch = None

            # End of epoch
            epoch_elapsed = time.time() - epoch_t0

            # V6.1 DDP: sync embeddings and TGN memory across ranks
            self._sync_embeddings()
            if phase.tgn_enabled:
                self._sync_tgn_memory()

            if self.is_main:
                avg_total = 0.0
                avg_dense = 0.0
                avg_sigreg = 0.0
                if epoch_batches > 0 and self.losses_log:
                    recent = self.losses_log[-epoch_batches:]
                    avg_total = sum(m["total_loss"] for m in recent) / epoch_batches
                    avg_dense = sum(m["dense_loss"] for m in recent) / epoch_batches
                    avg_sigreg = sum(m["sigreg_loss"] for m in recent) / epoch_batches

                print(
                    f"  Epoch {epoch + 1}/{cfg.epochs}: "
                    f"total={avg_total:.4f} dense={avg_dense:.4f} sigreg={avg_sigreg:.4f} "
                    f"({epoch_batches} batches × {self.world_size} GPUs, {epoch_elapsed:.0f}s)"
                )

            # Detach TGN memory between epochs
            if phase.tgn_enabled:
                self.tgn.detach_memory()

            # DDP barrier before checkpoint
            if self.world_size > 1:
                import torch.distributed as dist

                dist.barrier()

            # Checkpoint (rank 0 only)
            if self.is_main:
                self._checkpoint(epoch)

            # DDP barrier after checkpoint
            if self.world_size > 1:
                import torch.distributed as dist

                dist.barrier()

        train_time = time.time() - t_train
        if self.is_main:
            print(f"\nTraining complete: {self.total_steps} steps × {self.world_size} GPUs in {train_time:.1f}s")
            self._save_final_artifacts(train_time)

        return {
            "total_steps": self.total_steps * self.world_size,
            "final_loss": self.losses_log[-1]["total_loss"] if self.losses_log else None,
            "final_dense_loss": self.losses_log[-1]["dense_loss"] if self.losses_log else None,
            "final_sigreg_loss": self.losses_log[-1]["sigreg_loss"] if self.losses_log else None,
            "train_time_s": train_time,
            "num_nodes": self.num_nodes,
            "num_edges": self.n_edges,
            "num_predicates": self.num_predicates,
            "latent_dim": self.cfg.latent_dim,
            "epochs": self.cfg.epochs,
            "gps_layers": self.cfg.gps_layers,
        }

    def _save_final_artifacts(self, train_time: float) -> None:
        """Save final model artifacts."""
        import torch

        artifact_dir = self.cfg.artifact_dir
        os.makedirs(artifact_dir, exist_ok=True)

        # Bare tensor for probe compatibility (num_nodes, 128)
        torch.save(
            self.node_emb.weight.detach().cpu(),
            os.path.join(artifact_dir, "node_embeddings.pt"),
        )

        # Model state dicts
        torch.save(
            self.online_encoder.cpu().state_dict(),
            os.path.join(artifact_dir, "encoder.pt"),
        )
        torch.save(
            self.predictor.cpu().state_dict(),
            os.path.join(artifact_dir, "predictor.pt"),
        )
        torch.save(
            self.onto_projection.cpu().state_dict(),
            os.path.join(artifact_dir, "onto_projection.pt"),
        )

        # Config
        with open(os.path.join(artifact_dir, "config.json"), "w") as f:
            f.write(self.cfg.to_json())

        # Loss log
        with open(os.path.join(artifact_dir, "losses.json"), "w") as f:
            json.dump(self.losses_log, f)

        # Training summary
        with open(os.path.join(artifact_dir, "summary.json"), "w") as f:
            json.dump(
                {
                    "version": self.cfg.version,
                    "architecture": "Dense Temporal JEPA",
                    "graph_mode": self.cfg.graph_mode,
                    "num_nodes": self.num_nodes,
                    "num_predicates": self.num_predicates,
                    "latent_dim": self.cfg.latent_dim,
                    "edge_feat_dim": self.cfg.edge_feat_dim,
                    "n_edges": self.n_edges,
                    "n_ontology_frozen": self.n_frozen,
                    "n_instance_learnable": self.num_nodes - self.n_frozen,
                    "epochs": self.cfg.epochs,
                    "total_steps": self.total_steps,
                    "train_time_s": train_time,
                    "gps_layers": self.cfg.gps_layers,
                    "losses": ["dense_lookahead", "weak_sigreg"],
                    "sigreg_lambda": self.cfg.sigreg_lambda,
                    "curriculum_phases": [p.name for p in CURRICULUM_PHASES_V6],
                    "numeric_encoding": True,
                    "warm_start": None if self.cfg.disable_warm_start else "v5_epoch1_zeropad",
                },
                f,
                indent=2,
            )

        # Node vocabulary for downstream
        vocab_path = os.path.join(artifact_dir, "node_vocab_sample.json")
        sample_vocab = dict(list(self.node_vocab.items())[:10000])
        with open(vocab_path, "w") as f:
            json.dump(sample_vocab, f)

        if self.cfg.export_full_node_vocab:
            full_vocab_path = os.path.join(artifact_dir, self.cfg.full_node_vocab_filename)
            with open(full_vocab_path, "w") as f:
                json.dump(self.node_vocab, f)
            print(f"  Exported full node vocab to {full_vocab_path} ({len(self.node_vocab):,} ids)")

        jepa_cache.commit()
        print(f"  Final artifacts saved to {artifact_dir}")


# ---------------------------------------------------------------------------
# Image smoke check — run BEFORE paying for H100 hours
# ---------------------------------------------------------------------------


@scale_app.function(image=gpu_image_v6, gpu="L4", timeout=900, volumes=VOLUMES)
def smoke_check_image() -> dict[str, Any]:
    """Cheap pre-flight: verify the training image actually works.

    The image check requires pyg_lib. Without pyg-lib and without
    torch-sparse, a graph over the full-graph cap refuses to start. A missing
    sampler used to copy the whole graph into every batch (the V5 Python
    sampler, about 10x slower). Also runs one tiny NeighborLoader batch.
    """
    import torch

    result: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import torch_geometric

        result["torch_geometric"] = torch_geometric.__version__
        result["with_pyg_lib"] = bool(torch_geometric.typing.WITH_PYG_LIB)
        result["with_torch_sparse"] = bool(getattr(torch_geometric.typing, "WITH_TORCH_SPARSE", False))
    except Exception as exc:  # noqa: BLE001 — report, don't crash the smoke
        result["torch_geometric_error"] = repr(exc)
        return result
    try:
        import pyg_lib  # type: ignore[import-not-found]

        result["pyg_lib"] = getattr(pyg_lib, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        result["pyg_lib_error"] = repr(exc)

    try:
        from torch_geometric.data import Data
        from torch_geometric.loader import NeighborLoader

        n = 1000
        edge_index = torch.randint(0, n, (2, 5000))
        data = Data(
            x=torch.arange(n),
            edge_index=edge_index,
            edge_attr=torch.randint(0, 10, (5000,)),
            edge_time=torch.randint(0, 10_000, (5000,)),
            edge_numeric=torch.rand(5000),
            node_time=torch.randint(0, 10_000, (n,)),
            num_nodes=n,
        )
        loader = NeighborLoader(data, num_neighbors=[5, 5], batch_size=32, input_nodes=torch.arange(64))
        batch = next(iter(loader))
        result["sampler_ok"] = int(batch.x.shape[0]) > 0
    except Exception as exc:  # noqa: BLE001
        result["sampler_error"] = repr(exc)

    return result


# ---------------------------------------------------------------------------
# Modal GPU training function
# ---------------------------------------------------------------------------


def _ddp_worker(
    rank: int,
    world_size: int,
    cfg: V6Config,
    parquet_path: str,
    ontology_path: str,
    result_dict: dict,
) -> None:
    """V6.1 DDP worker — one per GPU. Launched via mp.spawn."""
    import torch
    import torch.distributed as dist

    # Init process group
    dist.init_process_group(
        backend="nccl",
        init_method="tcp://127.0.0.1:29500",
        world_size=world_size,
        rank=rank,
    )
    torch.cuda.set_device(rank)

    if rank == 0:
        print(f"\n  DDP initialized: {world_size} GPUs via NCCL")
        for i in range(world_size):
            name = torch.cuda.get_device_name(i)
            vram = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"    GPU {i}: {name} ({vram:.0f} GB)")

    # Build nn modules inside worker (local classes can't be pickled across spawn)
    nn_modules = _build_nn_modules()

    # Create trainer on this rank's device
    trainer: V6Trainer | None = None
    try:
        trainer = V6Trainer(cfg, nn_modules, parquet_path, ontology_path, rank=rank, world_size=world_size)
        result = trainer.train()

        # Only rank 0 returns result
        if rank == 0:
            result_dict.update(result)
    finally:
        if trainer is not None:
            trainer.close_shared_graph_stores()
        dist.destroy_process_group()


def _train_tkg_jepa_v6_impl(
    parquet_path: str = "/data/jcube_graph_v6.parquet",
    ontology_path: str = "/data/ontology_nodes.parquet",
    config_json: str | None = None,
    *,
    run_profile: str,
) -> TrainResult:
    """Train V6.1 Dense Temporal JEPA on the full TKG with DDP.

    V6.1: 4x H100/H200, torch.compile, TGN on GPU, full epochs.
    Architecture: 3-layer GraphGPS + TGN + Dense Lookahead + Weak-SIGReg.

    Loss: L = L_dense_lookahead + lambda * L_weak_sigreg
    """
    import torch
    import torch.multiprocessing as mp

    print("=" * 60)
    if run_profile == "codebase":
        print("V6.2 Dense Temporal JEPA — codebase profile on 1x H100")
    else:
        print("V6.1 Dense Temporal JEPA — DDP on 4x H100/H200")
    print("=" * 60)

    # Parse config
    if config_json:
        cfg = V6Config.from_json(config_json)
    else:
        cfg = V6Config()

    if run_profile == "codebase":
        cfg.use_ddp = False
        cfg.num_gpus = 1
        cfg.disable_warm_start = True

    cfg.parquet_path = parquet_path
    cfg.ontology_path = ontology_path

    num_gpus = torch.cuda.device_count()
    print(f"Config: {cfg.to_json()}")
    print(f"GPUs available: {num_gpus}")
    for i in range(num_gpus):
        print(
            f"  GPU {i}: {torch.cuda.get_device_name(i)} "
            f"({torch.cuda.get_device_properties(i).total_memory / 1e9:.0f} GB)"
        )

    # Build nn modules (deferred import pattern for Modal serialization)
    nn_modules = _build_nn_modules()

    if num_gpus > 1 and cfg.use_ddp:
        # V6.1: DDP with mp.spawn
        cfg.num_gpus = num_gpus
        mp.set_start_method("spawn", force=True)

        # Shared dict for result from rank 0
        manager = mp.Manager()
        result_dict = manager.dict()
        prev_run_id = os.environ.get("JCUBE_SHARED_GRAPH_RUN_ID")
        if prev_run_id is None:
            os.environ["JCUBE_SHARED_GRAPH_RUN_ID"] = f"spawn-{os.getpid()}-{time.time_ns()}"
        try:
            mp.spawn(
                _ddp_worker,
                args=(num_gpus, cfg, parquet_path, ontology_path, result_dict),
                nprocs=num_gpus,
                join=True,
            )
        finally:
            if prev_run_id is None:
                os.environ.pop("JCUBE_SHARED_GRAPH_RUN_ID", None)

        result: TrainResult = dict(result_dict)  # type: ignore
    else:
        # Fallback: single GPU (disable DDP features that need dist)
        cfg.use_ddp = False
        cfg.tgn_on_gpu = True  # Still use GPU TGN on H200
        trainer = V6Trainer(cfg, nn_modules, parquet_path, ontology_path)
        try:
            result = trainer.train()
        finally:
            trainer.close_shared_graph_stores()

    return result


@scale_app.function(
    image=gpu_image_v6,
    gpu="H100:4",  # hospital-scale temporal graph default
    timeout=86400,
    volumes=VOLUMES,
    memory=204800,
)
def train_tkg_jepa_v6(
    parquet_path: str = "/data/jcube_graph_v6.parquet",
    ontology_path: str = "/data/ontology_nodes.parquet",
    config_json: str | None = None,
) -> TrainResult:
    return _train_tkg_jepa_v6_impl(
        parquet_path=parquet_path,
        ontology_path=ontology_path,
        config_json=config_json,
        run_profile="default",
    )


@scale_app.function(
    image=gpu_image_v6,
    gpu="H100",  # codebase-scale temporal graph profile
    timeout=86400,
    volumes=VOLUMES,
    memory=131072,
)
def train_tkg_jepa_v6_codebase(
    parquet_path: str = "/data/jcube_graph_v6.parquet",
    ontology_path: str = "/data/ontology_nodes.parquet",
    config_json: str | None = None,
) -> TrainResult:
    return _train_tkg_jepa_v6_impl(
        parquet_path=parquet_path,
        ontology_path=ontology_path,
        config_json=config_json,
        run_profile="codebase",
    )


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------


@scale_app.local_entrypoint()
def main(
    action: str = "full",
    catalog_path: str = "data/ai_friendly_catalog.json",
    parquet_path: str = "/data/jcube_graph_v6.parquet",
    ontology_path: str = "/data/ontology_nodes.parquet",
    train_profile: str = "default",
    config: str = "",
) -> None:
    """V6 Dense Temporal JEPA pipeline (all heavy work on Modal).

    Actions:
        smoke       -- Verify the training image (pyg_lib!) on a cheap GPU first
        materialize -- DuckDB -> Parquet edges + ontology texts + numeric values (Modal CPU)
        train       -- Train V6 Dense Temporal JEPA (Modal GPU, H100:4 default)
        full        -- All steps end-to-end

    Usage:
        modal run event_jepa_cube/scale_pipeline_v6.py --action smoke
        modal run --detach event_jepa_cube/scale_pipeline_v6.py --action full
        modal run --detach event_jepa_cube/scale_pipeline_v6.py --action train
        modal run event_jepa_cube/scale_pipeline_v6.py --action train --config '{"epochs":1,"gps_layers":2}'
        modal run event_jepa_cube/scale_pipeline_v6.py --action train --train-profile codebase
        modal run event_jepa_cube/scale_pipeline_v6.py --action train \
            --parquet-path /data/leio-code/jcube_graph_v1.parquet \
            --ontology-path /data/leio-code/ontology_nodes_v1.parquet
        modal run event_jepa_cube/scale_pipeline_v6.py --action materialize

    Prerequisites:
        - DB uploaded to Modal volume:
          modal volume put jcube-data data/aggregated_fixed_union.db /aggregated_fixed_union.db
        - Catalog uploaded: modal volume put jcube-data data/ai_friendly_catalog.json /ai_friendly_catalog.json
    """
    import json
    import sys

    sys.path.insert(0, ".")

    # Parse config overrides
    config_json = None
    if config:
        base = V6Config()
        overrides = json.loads(config)
        for k, v in overrides.items():
            if hasattr(base, k):
                setattr(base, k, v)
        config_json = base.to_json()
        print(f"Config overrides: {overrides}")

    if action == "smoke":
        print("=" * 60)
        print("SMOKE: verifying training image on a cheap GPU")
        print("=" * 60)
        smoke = smoke_check_image.remote()
        for k, v in smoke.items():
            print(f"  {k}: {v}")
        if not smoke.get("with_pyg_lib"):
            print(
                "\n  *** pyg_lib is not active. This check requires pyg_lib. "
                f"A graph over {_FULL_GRAPH_LOADER_MAX_NODES:,} nodes or "
                f"{_FULL_GRAPH_LOADER_MAX_EDGES:,} edges refuses to start "
                "when torch-sparse is also missing."
            )
            print(
                "  *** A missing sampler used to copy the whole graph into every "
                "batch (the V5 Python sampler, about 10x slower). DO NOT launch training."
            )
        elif not smoke.get("sampler_ok"):
            print("\n  *** Sampler smoke failed — DO NOT launch training.")
        else:
            print("\n  Image OK — safe to launch training.")
        return

    if action in ("materialize", "full"):
        print("=" * 60)
        print("STEP 1: Materialize TKG on Modal (V6 with numeric_value column)")
        print("=" * 60)

        with open(catalog_path) as f:
            catalog_json_str = f.read()

        stats = materialize_remote.remote(
            catalog_json=catalog_json_str,
            output_path=parquet_path,
            ontology_output_path=ontology_path,
        )
        print(f"\n  {stats['n_edges']:,} edges ({stats['edge_file_mb']:.1f} MB)")
        print(f"  {stats['n_ontology_nodes']:,} ontology nodes ({stats['ontology_file_mb']:.1f} MB)")

        if action == "materialize":
            return

    if action in ("train", "full"):
        ep_foundation = CURRICULUM_PHASES_V6[0].epoch_end
        ep_total = CURRICULUM_PHASES_V6[-1].epoch_end
        print("\n" + "=" * 60)
        print("STEP 2: Train V6 Dense Temporal JEPA on Modal GPUs")
        print("  Loss: L_dense_lookahead + lambda * L_weak_sigreg")
        print(f"  Curriculum: foundation ({ep_foundation} ep) -> temporal ({ep_total - ep_foundation} ep)")
        print(f"  Train profile: {train_profile}")
        print("=" * 60)

        train_fn = train_tkg_jepa_v6_codebase if train_profile == "codebase" else train_tkg_jepa_v6
        result = train_fn.remote(
            parquet_path=parquet_path,
            ontology_path=ontology_path,
            config_json=config_json,
        )

        print(f"\n{'=' * 60}")
        print("RESULTS -- V6 Dense Temporal JEPA")
        print(f"{'=' * 60}")
        print(f"  Steps:        {result['total_steps']:,}")
        print(f"  Final loss:   {result['final_loss']}")
        print(f"  Dense loss:   {result['final_dense_loss']}")
        print(f"  SIGReg loss:  {result['final_sigreg_loss']}")
        print(f"  Train time:   {result['train_time_s']:.1f}s")
        print(f"  Nodes:        {result['num_nodes']:,}")
        print(f"  Edges:        {result['num_edges']:,}")
        print(f"  Predicates:   {result['num_predicates']}")
        print(f"  Latent dim:   {result['latent_dim']}")
        print(f"  GPS layers:   {result['gps_layers']}")


# ---------------------------------------------------------------------------
# CLI for local-only usage
# ---------------------------------------------------------------------------


def _run_local_cli(argv: list[str] | None = None) -> int:
    """Local CLI entrypoint for V6 materialization and Modal usage guidance."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="V6 Dense Temporal JEPA Pipeline")
    parser.add_argument("--action", choices=["smoke", "materialize", "train", "full"], default="full")
    parser.add_argument("--catalog", default="data/ai_friendly_catalog.json")
    parser.add_argument("--db-path", default="data/aggregated_fixed_union.db")
    parser.add_argument("--parquet-path", default="data/jcube_graph_v6.parquet")
    parser.add_argument("--ontology-path", default="data/ontology_nodes.parquet")
    parser.add_argument(
        "--scope-filter",
        default="",
        help="optional tenant/scope substring pushdown during materialize (domain-agnostic)",
    )
    parser.add_argument("--hospital-filter", default="", help="legacy alias for --scope-filter")
    parser.add_argument(
        "--tenant-column",
        default=None,
        help="optional tenant/partition column name for generic database materialization",
    )
    parser.add_argument("--train-profile", choices=["default", "codebase"], default="default")
    parser.add_argument("--config", default="", help="JSON config overrides (Modal train only)")
    args = parser.parse_args(argv)

    if args.action == "materialize":
        if args.config:
            print(
                "Error: --config is not supported with local --action materialize "
                "(pass --scope-filter / --hospital-filter or use "
                "`python -m event_jepa_cube.train_local --materialize`).",
                file=sys.stderr,
            )
            return 2

        from event_jepa_cube.train_local import materialize_local

        eff_scope = args.scope_filter or args.hospital_filter
        materialize_local(
            catalog_path=args.catalog,
            db_path=args.db_path,
            output_path=args.parquet_path,
            ontology_output_path=args.ontology_path,
            hospital_filter=eff_scope,
            scope_filter=eff_scope,
            tenant_column=args.tenant_column,
        )
        return 0

    print(
        f"Action --action {args.action} requires Modal (or use `python -m event_jepa_cube.train_local`). "
        "Modal usage: modal run event_jepa_cube/scale_pipeline_v6.py "
        "--action smoke | --action train [--parquet-path ... --ontology-path ...]",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(_run_local_cli())
