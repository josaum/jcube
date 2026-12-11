"""Core classes for Event-JEPA-Cube framework."""

__version__ = "0.4.1"

from .embedding_cube import EmbeddingCube
from .event_jepa import EventJEPA
from .identity import IDENTITY_VERSION, entity_scope, stable_node_key
from .registry import register_embedding_type, register_model
from .sequence import Entity, EventSequence
from .training import CooldownSchedule

__all__ = [
    "__version__",
    "EventSequence",
    "Entity",
    "EventJEPA",
    "EmbeddingCube",
    "register_embedding_type",
    "register_model",
    "CooldownSchedule",
    "IDENTITY_VERSION",
    "entity_scope",
    "stable_node_key",
]

# Regularizers are optional (require PyTorch)
try:
    from .regularizers import (
        CorrelatedSIGReg,
        NormReg,
        RDMReg,
        SACReg,
        SIGReg,
        SubSIGReg,
        TemporalDifferenceReg,
        WeakSIGReg,
        effective_rank,
    )

    __all__ += [
        "SIGReg",
        "WeakSIGReg",
        "RDMReg",
        "NormReg",
        "SACReg",
        "SubSIGReg",
        "TemporalDifferenceReg",
        "CorrelatedSIGReg",
        "effective_rank",
    ]
except ImportError:
    pass

# Predictors are optional (require PyTorch)
try:
    from .predictors import MLPPredictor, PredictorTrainer, TransformerPredictor

    __all__ += ["MLPPredictor", "TransformerPredictor", "PredictorTrainer"]
except ImportError:
    pass

# Bidirectional cycle-consistent JEPA training is optional (requires PyTorch)
try:
    from .bijepa import BiJEPATrainer

    __all__ += ["BiJEPATrainer"]
except ImportError:
    pass

# DuckDB connector is optional (requires duckdb)
try:
    from .duckdb_connector import DuckDBConnector

    __all__ += ["DuckDBConnector"]
except ImportError:
    pass

# Arrow-native universal database connectors with automatic ODBC fallback
from .db_connectors import (
    DatabaseConnector,
    TableRef,
    TabularArrowAdapter,
    available_db_drivers,
    coerce_to_arrow,
    connect,
)

__all__ += [
    "DatabaseConnector",
    "TableRef",
    "TabularArrowAdapter",
    "available_db_drivers",
    "coerce_to_arrow",
    "connect",
]

# Ultracompatible Databricks integration (Arrow-native first, Spark/SQL/SDK/REST/ODBC/UC/MLflow/Lakebase)
from .databricks import (
    DatabricksConfig,
    DatabricksConnector,
    DatabricksTableRef,
    TailFlowMLflowModel,
    available_databricks_drivers,
    connect_databricks,
    connect_lakebase,
    log_tailflow_to_mlflow,
    quote_uc_identifier,
    score_spark_dataframe,
)

__all__ += [
    "DatabricksConfig",
    "DatabricksConnector",
    "DatabricksTableRef",
    "TailFlowMLflowModel",
    "available_databricks_drivers",
    "connect_databricks",
    "connect_lakebase",
    "log_tailflow_to_mlflow",
    "quote_uc_identifier",
    "score_spark_dataframe",
]

# Generic DuckDB 2.0 graph materializer (requires duckdb + pyarrow; quad_fast at call time)
try:
    from .generic_materialize import MaterializeResult, materialize_generic, require_duckdb_2

    __all__ += ["MaterializeResult", "materialize_generic", "require_duckdb_2"]
except ImportError:
    pass

# Trigger engine is optional (requires duckdb)
try:
    from .triggers import AlertRule, StopHandle, TriggerEngine, make_evt_alert_rule, register_action

    __all__ += ["TriggerEngine", "AlertRule", "StopHandle", "make_evt_alert_rule", "register_action"]
except ImportError:
    pass

# Cascade pipeline is optional (requires duckdb)
try:
    from .cascade import CascadeLevel, ForecastCascade

    __all__ += ["CascadeLevel", "ForecastCascade"]
except ImportError:
    pass

# Mycelia store connector (no external deps — uses stdlib urllib)
from .mycelia_store import MyceliaError, MyceliaStore

__all__ += ["MyceliaStore", "MyceliaError"]

# LEIO/Code ingestion adapters (no external deps)
from .code_ingestion import (
    build_code_symbol_payloads,
    build_embeddings_by_symbol_from_vocab,
    infer_code_language,
    load_embedding_matrix,
    load_leio_query_cache,
    load_node_vocab,
    sync_leio_query_cache_from_artifacts,
    sync_leio_query_cache_to_mycelia,
)

__all__ += [
    "load_leio_query_cache",
    "load_node_vocab",
    "load_embedding_matrix",
    "infer_code_language",
    "build_code_symbol_payloads",
    "build_embeddings_by_symbol_from_vocab",
    "sync_leio_query_cache_from_artifacts",
    "sync_leio_query_cache_to_mycelia",
]

# Streaming JEPA (no external deps)
from .streaming import StreamBuffer, StreamingJEPA

__all__ += ["StreamingJEPA", "StreamBuffer"]

# Leakage-aware evaluation and relation-aware graph experiments
from .evaluation import SharedGraphStore, temporal_probe_split, truncate_sequence_at_time
from .masking import relation_aware_mask

__all__ += ["SharedGraphStore", "temporal_probe_split", "truncate_sequence_at_time", "relation_aware_mask"]

# Low-level Arrow IPC engine (Rust + PyArrow IPC)
from .arrow_bridge import (
    ArrowBatchLoader,
    ArrowCSRSequence,
    arrow_array_to_numpy,
    arrow_array_to_torch,
    encode_string_list_arrow,
    fixed_size_list_to_numpy,
    fixed_size_list_to_torch,
    list_array_to_csr_torch,
    mmap_arrow_ipc,
    numpy_to_fixed_size_list,
    query_arrow,
    read_arrow_ipc_mmap,
    stream_arrow,
    torch_to_fixed_size_list,
    transform_arrow_sql,
    write_arrow_ipc,
)
from .arrow_ipc import (
    ArrowIpcSharedTensor,
    ArrowIpcTensorView,
    backend_info,
    batch_cosine_similarity_arrow_ipc,
    centroid_anomalies_arrow_ipc,
    compute_trend_arrow_ipc,
    has_rust_arrow_ipc,
    matrix_from_ipc_stream,
    matrix_to_ipc_stream,
    sequence_from_ipc_stream,
    sequence_to_ipc_stream,
    streaming_ema_batch_arrow_ipc,
    top_k_cosine_arrow_ipc,
    vector_from_ipc_stream,
    vector_to_ipc_stream,
    weighted_aggregate_arrow_ipc,
)

# Numpy-accelerated ops and mmap store (numpy optional)
from .numpy_ops import HAS_NUMPY, MmapEmbeddingStore

__all__ += [
    "HAS_NUMPY",
    "MmapEmbeddingStore",
    "ArrowIpcSharedTensor",
    "ArrowIpcTensorView",
    "backend_info",
    "has_rust_arrow_ipc",
    "sequence_to_ipc_stream",
    "sequence_from_ipc_stream",
    "matrix_to_ipc_stream",
    "matrix_from_ipc_stream",
    "vector_to_ipc_stream",
    "vector_from_ipc_stream",
    "weighted_aggregate_arrow_ipc",
    "compute_trend_arrow_ipc",
    "streaming_ema_batch_arrow_ipc",
    "batch_cosine_similarity_arrow_ipc",
    "top_k_cosine_arrow_ipc",
    "centroid_anomalies_arrow_ipc",
    "ArrowBatchLoader",
    "ArrowCSRSequence",
    "arrow_array_to_numpy",
    "arrow_array_to_torch",
    "encode_string_list_arrow",
    "fixed_size_list_to_numpy",
    "fixed_size_list_to_torch",
    "list_array_to_csr_torch",
    "mmap_arrow_ipc",
    "numpy_to_fixed_size_list",
    "query_arrow",
    "read_arrow_ipc_mmap",
    "stream_arrow",
    "torch_to_fixed_size_list",
    "transform_arrow_sql",
    "write_arrow_ipc",
]

# Taleb SCFT fat-tail analytics, multivariate extremes, and POT-JEPA heads
from .tail_analytics import (
    AngularArchetype,
    AngularArchetypeResult,
    ConditionalGPDHead,
    EVTAnomalyResult,
    EVTEnsembleResult,
    GPDFit,
    HillEstimate,
    MultiChannelEVTDetector,
    StreamingEVTAlert,
    StreamingEVTDetector,
    TailDependenceResult,
    TailProfile,
    compute_surprise_trajectory,
    dual_log_transform,
    equivalent_gaussian_n,
    evt_calibrate_scores,
    fit_conditional_gpd_head,
    fit_evt_ensemble,
    fit_gpd_mle,
    hill_estimator,
    inverse_dual_log_transform,
    max_to_sum_ratios,
    multivariate_angular_archetypes,
    residualize_against_covariate,
    rolling_evt_calibrate_scores,
    spherical_knn_anomaly_scores,
    tail_profile,
    taleb_kappa,
    upper_tail_dependence_matrix,
)

__all__ += [
    "AngularArchetype",
    "AngularArchetypeResult",
    "ConditionalGPDHead",
    "EVTAnomalyResult",
    "EVTEnsembleResult",
    "GPDFit",
    "HillEstimate",
    "MultiChannelEVTDetector",
    "StreamingEVTAlert",
    "StreamingEVTDetector",
    "TailDependenceResult",
    "TailProfile",
    "compute_surprise_trajectory",
    "dual_log_transform",
    "equivalent_gaussian_n",
    "evt_calibrate_scores",
    "fit_conditional_gpd_head",
    "fit_evt_ensemble",
    "fit_gpd_mle",
    "hill_estimator",
    "inverse_dual_log_transform",
    "max_to_sum_ratios",
    "multivariate_angular_archetypes",
    "residualize_against_covariate",
    "rolling_evt_calibrate_scores",
    "spherical_knn_anomaly_scores",
    "tail_profile",
    "taleb_kappa",
    "upper_tail_dependence_matrix",
]

# Mycelia Flight bridge helper
from .jcube_bridge import BridgeConfig, push_hyper_encodings_to_mycelia

__all__ += ["BridgeConfig", "push_hyper_encodings_to_mycelia"]

# Bandit client (no external deps — uses stdlib urllib)
from .bandit import BanditClient, BanditError, CascadeBandit

__all__ += ["BanditClient", "BanditError", "CascadeBandit"]

# GEPA search (no external deps — uses stdlib urllib)
from .gepa import GEPAError, GEPAResult, GEPASearch

__all__ += ["GEPASearch", "GEPAResult", "GEPAError"]

# Arrow Flight transfer is optional (requires pyarrow)
try:
    from .flight_transfer import FlightTransfer

    __all__ += ["FlightTransfer"]
except ImportError:
    pass

# Pipeline orchestrator is optional (requires duckdb)
try:
    from .orchestrator import Pipeline, PipelineError

    __all__ += ["Pipeline", "PipelineError"]
except ImportError:
    pass

# Digital Twin is optional (requires duckdb + pyarrow)
try:
    from .digital_twin import DigitalTwin, TwinSnapshot

    __all__ += ["DigitalTwin", "TwinSnapshot"]
except ImportError:
    pass

# Materializer is optional (requires duckdb + pyarrow)
try:
    from .materializer import MaterializationResult, Materializer, result_to_mycelia_payloads

    __all__ += ["Materializer", "MaterializationResult", "result_to_mycelia_payloads"]
except ImportError:
    pass

# HyperPlatonic-JEPA encoder is optional (requires PyTorch)
try:
    from .hyper_encoder import (
        CompiledCodebook,
        CompiledSchema,
        FastWeightTemporalMemory,
        HyperEncodingResult,
        HyperPlatonicEncoder,
        PerceiverLoRAHypernet,
        SchemaToWeightHypernet,
        TemporalJEPAPredictor,
        hyper_platonic_loss,
    )

    __all__ += [
        "CompiledCodebook",
        "CompiledSchema",
        "FastWeightTemporalMemory",
        "HyperEncodingResult",
        "HyperPlatonicEncoder",
        "PerceiverLoRAHypernet",
        "SchemaToWeightHypernet",
        "TemporalJEPAPredictor",
        "hyper_platonic_loss",
    ]
except ImportError:
    pass

# TailFlow unified normalizing flow is optional (requires PyTorch)
try:
    from .tail_flow import (
        GPDMarginalPIT,
        TailFlow,
        TailFlowConfig,
        TailFlowOutput,
    )

    __all__ += [
        "GPDMarginalPIT",
        "TailFlow",
        "TailFlowConfig",
        "TailFlowOutput",
    ]
except ImportError:
    pass

# HyperTailFlow schema-agnostic meta-flow is optional (requires PyTorch)
try:
    from .hyper_tail_flow import (
        ColumnCardExtractor,
        CompiledTableFlow,
        HyperTailFlow,
        HyperTailFlowConfig,
        HyperTailFlowOutput,
        IrregularFastWeightContext,
        PerceiverFlowHypernet,
    )

    __all__ += [
        "ColumnCardExtractor",
        "CompiledTableFlow",
        "HyperTailFlow",
        "HyperTailFlowConfig",
        "HyperTailFlowOutput",
        "IrregularFastWeightContext",
        "PerceiverFlowHypernet",
    ]
except ImportError:
    pass
