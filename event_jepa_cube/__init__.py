"""Core classes for Event-JEPA-Cube framework."""

__version__ = "0.9.0"

from .embedding_cube import EmbeddingCube
from .event_jepa import EventJEPA
from .hyper_tail_flow import HyperTailFlow, HyperTailFlowConfig
from .identity import (
    IDENTITY_VERSION,
    ParsedNodeId,
    entity_scope,
    extract_entity_type,
    matches_entity_type,
    parse_node_id,
    stable_node_key,
)
from .jsonld import (
    JCUBE_MEASURE_CONTEXT,
    JCUBE_MEASURE_CONTEXT_URL,
    W3C_RECOMMENDED_CONTEXT,
    W3C_RECOMMENDED_CONTEXT_URLS,
    ActiveContext,
    JsonLdError,
    TermDefinition,
)
from .jsonld import (
    compact as jsonld_compact,
)
from .jsonld import (
    compact_iri as jsonld_compact_iri,
)
from .jsonld import (
    expand as jsonld_expand,
)
from .jsonld import (
    expand_iri as jsonld_expand_iri,
)
from .jsonld import (
    flatten as jsonld_flatten,
)
from .jsonld import (
    from_rdf as jsonld_from_rdf,
)
from .jsonld import (
    process_context as jsonld_process_context,
)
from .jsonld import (
    recommended_context as jsonld_recommended_context,
)
from .jsonld import (
    to_rdf as jsonld_to_rdf,
)
from .native_learning import (
    CalibratedTailFlow,
    GraphFit,
    predict_sequence,
    project_embeddings,
    representation_health,
    train_graph,
)
from .registry import register_embedding_type, register_model
from .sequence import Entity, EventSequence
from .temporal_loss import TemporalDifferenceResult, temporal_difference_loss
from .training import CooldownSchedule

__all__ = [
    "__version__",
    "CalibratedTailFlow",
    "HyperTailFlow",
    "HyperTailFlowConfig",
    "GraphFit",
    "train_graph",
    "predict_sequence",
    "project_embeddings",
    "representation_health",
    "EventSequence",
    "Entity",
    "EventJEPA",
    "EmbeddingCube",
    "register_embedding_type",
    "register_model",
    "CooldownSchedule",
    "TemporalDifferenceResult",
    "temporal_difference_loss",
    "IDENTITY_VERSION",
    "ParsedNodeId",
    "entity_scope",
    "extract_entity_type",
    "matches_entity_type",
    "parse_node_id",
    "stable_node_key",
    "JCUBE_MEASURE_CONTEXT",
    "JCUBE_MEASURE_CONTEXT_URL",
    "W3C_RECOMMENDED_CONTEXT",
    "W3C_RECOMMENDED_CONTEXT_URLS",
    "ActiveContext",
    "JsonLdError",
    "TermDefinition",
    "jsonld_compact",
    "jsonld_compact_iri",
    "jsonld_expand",
    "jsonld_expand_iri",
    "jsonld_flatten",
    "jsonld_from_rdf",
    "jsonld_process_context",
    "jsonld_recommended_context",
    "jsonld_to_rdf",
]

# Optional PyTorch exports are resolved lazily via PEP 562 __getattr__ below
# so importing event_jepa_cube never eagerly loads torch.
_LAZY_TORCH_EXPORTS: dict[str, tuple[str, str]] = {
    # regularizers
    "SIGReg": (".regularizers", "SIGReg"),
    "WeakSIGReg": (".regularizers", "WeakSIGReg"),
    "RDMReg": (".regularizers", "RDMReg"),
    "NormReg": (".regularizers", "NormReg"),
    "SACReg": (".regularizers", "SACReg"),
    "SubSIGReg": (".regularizers", "SubSIGReg"),
    "TemporalDifferenceReg": (".regularizers", "TemporalDifferenceReg"),
    "CorrelatedSIGReg": (".regularizers", "CorrelatedSIGReg"),
    "effective_rank": (".regularizers", "effective_rank"),
    # predictors
    "MLPPredictor": (".predictors", "MLPPredictor"),
    "TransformerPredictor": (".predictors", "TransformerPredictor"),
    "PredictorTrainer": (".predictors", "PredictorTrainer"),
    # bijepa
    "BiJEPATrainer": (".bijepa", "BiJEPATrainer"),
    # hyper_encoder
    "CompiledCodebook": (".hyper_encoder", "CompiledCodebook"),
    "CompiledSchema": (".hyper_encoder", "CompiledSchema"),
    "FastWeightTemporalMemory": (".hyper_encoder", "FastWeightTemporalMemory"),
    "HyperEncodingResult": (".hyper_encoder", "HyperEncodingResult"),
    "HyperPlatonicEncoder": (".hyper_encoder", "HyperPlatonicEncoder"),
    "PerceiverLoRAHypernet": (".hyper_encoder", "PerceiverLoRAHypernet"),
    "SchemaToWeightHypernet": (".hyper_encoder", "SchemaToWeightHypernet"),
    "TemporalJEPAPredictor": (".hyper_encoder", "TemporalJEPAPredictor"),
    "good_view_lejepa_loss": (".hyper_encoder", "good_view_lejepa_loss"),
    "hyper_platonic_loss": (".hyper_encoder", "hyper_platonic_loss"),
    # tail_flow
    "GPDMarginalPIT": (".tail_flow", "GPDMarginalPIT"),
    "TailFlow": (".tail_flow", "TailFlow"),
    "TailFlowConfig": (".tail_flow", "TailFlowConfig"),
    "TailFlowOutput": (".tail_flow", "TailFlowOutput"),
    # hyper_tail_flow
    "ColumnCardExtractor": (".reference_hyper_tail_flow", "ColumnCardExtractor"),
    "CompiledTableFlow": (".reference_hyper_tail_flow", "CompiledTableFlow"),
    "HyperTailFlowOutput": (".reference_hyper_tail_flow", "HyperTailFlowOutput"),
    "IrregularFastWeightContext": (".reference_hyper_tail_flow", "IrregularFastWeightContext"),
    "PerceiverFlowHypernet": (".reference_hyper_tail_flow", "PerceiverFlowHypernet"),
}

_NUMPY_TAIL_EXPORTS = (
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
)

_NUMPY_DISTILL_EXPORTS = (
    "AdapterForwardDiagnostics",
    "CalibratedLatentAdapter",
    "CayleyDicksonAlgebra",
    "LogitMarginCertificate",
    "NativeDistillAdapter",
    "NativeTemporalLossResult",
    "VocabularyMetric",
    "VocabularyMetricLossResult",
    "apply_margin_trust_region",
    "certify_logit_margin",
    "has_rust_distill",
    "temporal_difference_loss_native",
)

_NUMPY_PLATONIC_EXPORTS = (
    "OrthogonalAlignment",
    "PairFreeAlignmentResult",
    "PlatonicStaticEncoder",
    "SpectralJEPAEncoder",
    "Whitener",
    "align_without_pairs",
    "audit_platonic_alignment",
    "compute_isometry_ratio",
    "epps_pulley_sigreg_native",
    "fit_multi_view_spectral_jepa",
    "fit_multiview_graph_embeddings",
    "fit_orthogonal_procrustes",
    "fit_spectral_jepa",
    "foscttm",
    "mutual_knn",
    "noise_matched_cross_modal_transfer",
    "scene_explained_fraction",
    "unbiased_linear_cka",
    "whiten_embeddings",
)

_NUMPY_MEASURE_EXPORTS = (
    "AffineMorphism",
    "Atom",
    "ComposeMorphism",
    "ConstraintMorphism",
    "ConstraintSpec",
    "DerivationMorphism",
    "FieldSpec",
    "GeneralizedColumn",
    "GeneralizedSchema",
    "GeneralizedTable",
    "IdentityMorphism",
    "JEPAPredictMorphism",
    "Measure",
    "MeasureKind",
    "Morphism",
    "OntologyEdge",
    "OntologyGraph",
    "OntologyNode",
    "OrthogonalMorphism",
    "RelationSpec",
    "SchemaBlock",
    "Space",
    "SpaceMismatchError",
    "TailFlowMorphism",
    "ValueKind",
    "atoms_from_arrow",
    "atoms_to_arrow",
    "combine_measures",
    "compare_atoms",
    "compile_arrow_table",
    "compile_ontology_graph",
    "embedding_drift",
    "evaluate_foreign_keys",
    "generalized_entropy_bits",
    "geometry_report",
    "kl_divergence_bits",
    "knn_overlap",
    "linear_cka",
    "measures_from_arrow",
    "measures_to_arrow",
    "morphisms_to_arrow",
    "mutual_information_bits",
    "overlapping_facets",
    "rbf_mmd",
    "require_same_space",
    "scalar_space",
    "sliced_wasserstein",
    "spaces_from_arrow",
    "spaces_to_arrow",
)

_NUMPY_MEDIA_EXPORTS = (
    "MediaBlobInfo",
    "decode_media_rgb",
    "encode_media_embedding",
    "extract_image_good_views",
    "extract_table_media_embeddings",
    "fit_multiview_media_embeddings",
    "inspect_media_blob",
)


def __getattr__(name: str) -> object:
    if name in _LAZY_TORCH_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_TORCH_EXPORTS[name]
        module = importlib.import_module(mod_name, __name__)
        val = getattr(module, attr_name)
        globals()[name] = val
        return val
    if name in _NUMPY_TAIL_EXPORTS:
        raise ImportError("NumPy is required for tail analytics; install it with pip install 'event-jepa-cube[numpy]'")
    if name in _NUMPY_DISTILL_EXPORTS:
        raise ImportError(
            "NumPy is required for latent distillation; install it with pip install 'event-jepa-cube[numpy]'"
        )
    if name in _NUMPY_PLATONIC_EXPORTS:
        raise ImportError(
            "NumPy is required for Platonic PRH alignment; install it with pip install 'event-jepa-cube[numpy]'"
        )
    if name in _NUMPY_MEDIA_EXPORTS:
        raise ImportError(
            "NumPy is required for multimodal media embeddings; install it with pip install 'event-jepa-cube[numpy]'"
        )
    if name in _NUMPY_MEASURE_EXPORTS:
        raise ImportError(
            "NumPy is required for the typed measure / ontology algebra; "
            "install it with pip install 'event-jepa-cube[numpy]'"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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

# Universal, zero-hardcoding database & domain-agnostic graph materializer
from .universal_materialize import (
    ColumnSpec,
    DatabaseSchema,
    ForeignKeySpec,
    GraphMaterializeResult,
    TableSpec,
    discover_database_schema,
    materialize_database_graph,
)

__all__ += [
    "ColumnSpec",
    "DatabaseSchema",
    "ForeignKeySpec",
    "GraphMaterializeResult",
    "TableSpec",
    "discover_database_schema",
    "materialize_database_graph",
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
from .evaluation import (
    SharedGraphStore,
    chronological_entity_split,
    evaluate_temporal_probe,
    paired_bootstrap_ci,
    pr_auc_exact,
    roc_auc_exact,
    temporal_probe_split,
    truncate_graph_at_cutoffs,
    truncate_sequence_at_time,
)
from .masking import relation_aware_mask

__all__ += [
    "SharedGraphStore",
    "chronological_entity_split",
    "evaluate_temporal_probe",
    "paired_bootstrap_ci",
    "pr_auc_exact",
    "roc_auc_exact",
    "temporal_probe_split",
    "truncate_graph_at_cutoffs",
    "truncate_sequence_at_time",
    "relation_aware_mask",
]

# Low-level Arrow IPC engine (Rust + PyArrow IPC)
from .arrow_bridge import (
    ArrowBatchLoader,
    ArrowCSRSequence,
    arrow_array_to_numpy,
    arrow_array_to_torch,
    encode_string_list_arrow,
    fixed_size_list_to_numpy,
    fixed_size_list_to_torch,
    list_array_to_csr_numpy,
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
    "list_array_to_csr_numpy",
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

# Taleb SCFT analytics require the optional NumPy extra.
if HAS_NUMPY:
    from .generalized_table import (  # noqa: F401
        ConstraintSpec,
        FieldSpec,
        GeneralizedColumn,
        GeneralizedSchema,
        GeneralizedTable,
        RelationSpec,
        compile_arrow_table,
        evaluate_foreign_keys,
        scalar_space,
    )
    from .latent_distillation import (  # noqa: F401
        AdapterForwardDiagnostics,
        CalibratedLatentAdapter,
        CayleyDicksonAlgebra,
        LogitMarginCertificate,
        VocabularyMetric,
        VocabularyMetricLossResult,
        apply_margin_trust_region,
        certify_logit_margin,
    )
    from .measure_algebra import (  # noqa: F401
        AffineMorphism,
        Atom,
        ComposeMorphism,
        ConstraintMorphism,
        DerivationMorphism,
        IdentityMorphism,
        JEPAPredictMorphism,
        Measure,
        MeasureKind,
        Morphism,
        OrthogonalMorphism,
        Space,
        SpaceMismatchError,
        TailFlowMorphism,
        ValueKind,
        atoms_from_arrow,
        atoms_to_arrow,
        combine_measures,
        compare_atoms,
        measures_from_arrow,
        measures_to_arrow,
        morphisms_to_arrow,
        require_same_space,
        spaces_from_arrow,
        spaces_to_arrow,
    )
    from .measure_diagnostics import (  # noqa: F401
        embedding_drift,
        generalized_entropy_bits,
        geometry_report,
        kl_divergence_bits,
        knn_overlap,
        linear_cka,
        mutual_information_bits,
        rbf_mmd,
        sliced_wasserstein,
    )
    from .media_embeddings import (  # noqa: F401
        MediaBlobInfo,
        decode_media_rgb,
        encode_media_embedding,
        extract_image_good_views,
        extract_table_media_embeddings,
        fit_multiview_media_embeddings,
        inspect_media_blob,
    )
    from .native_distill import (  # noqa: F401
        NativeDistillAdapter,
        NativeTemporalLossResult,
        has_rust_distill,
        temporal_difference_loss_native,
    )
    from .ontology_measure import (  # noqa: F401
        OntologyEdge,
        OntologyGraph,
        OntologyNode,
        SchemaBlock,
        compile_ontology_graph,
        overlapping_facets,
    )
    from .platonic import (  # noqa: F401
        OrthogonalAlignment,
        PairFreeAlignmentResult,
        PlatonicStaticEncoder,
        SpectralJEPAEncoder,
        Whitener,
        align_without_pairs,
        audit_platonic_alignment,
        compute_isometry_ratio,
        epps_pulley_sigreg_native,
        fit_multi_view_spectral_jepa,
        fit_multiview_graph_embeddings,
        fit_orthogonal_procrustes,
        fit_spectral_jepa,
        foscttm,
        mutual_knn,
        noise_matched_cross_modal_transfer,
        scene_explained_fraction,
        unbiased_linear_cka,
        whiten_embeddings,
    )
    from .tail_analytics import (  # noqa: F401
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

    __all__ += (
        list(_NUMPY_TAIL_EXPORTS)
        + list(_NUMPY_DISTILL_EXPORTS)
        + list(_NUMPY_PLATONIC_EXPORTS)
        + list(_NUMPY_MEDIA_EXPORTS)
        + list(_NUMPY_MEASURE_EXPORTS)
    )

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

# Pure-Rust TBox + ABox Ontology Engine & JCube <-> O-Laya Alignment Bridge (zero torch)
from .alignment import (
    ALIGNMENT_WIRE_VERSION,
    ColumnProfile,
    DecisionAuditSummary,
    DiscoveredForeignKey,
    ExtensionalPriorRecord,
    ExtensionalProfile,
    JointAlignmentReport,
    align_abox_to_abox,
    align_abox_to_ontology,
    align_views_via_relation_encoder,
    audit_alignment_decisions,
    build_extensional_priors_abox_to_abox,
    build_extensional_priors_to_tbox,
    certify_aligned_abox,
    extensional_priors_schema,
    extract_extensional_profile,
    pack_extensional_priors,
    priors_to_ipc,
)
from .native_graph import (
    column_signature,
    decision_audit_native,
    detect_placeholders_native,
    evt_calibrate_native,
    inherited_walk_native,
    level_split_native,
    parse_tbox_native,
    relation_encode_native,
    rolling_evt_calibrate_native,
    score_edge_native,
    table_column_signatures,
    tail_profile_native,
    tailflow_score_table,
)
from .ontology import OntologyModel, PropertyContract, TBoxContract, bind_ontology, load_tbox

__all__ += [
    "ALIGNMENT_WIRE_VERSION",
    "ColumnProfile",
    "DecisionAuditSummary",
    "DiscoveredForeignKey",
    "ExtensionalPriorRecord",
    "ExtensionalProfile",
    "JointAlignmentReport",
    "align_abox_to_abox",
    "align_abox_to_ontology",
    "align_views_via_relation_encoder",
    "audit_alignment_decisions",
    "build_extensional_priors_abox_to_abox",
    "build_extensional_priors_to_tbox",
    "certify_aligned_abox",
    "extensional_priors_schema",
    "extract_extensional_profile",
    "pack_extensional_priors",
    "priors_to_ipc",
    "OntologyModel",
    "PropertyContract",
    "TBoxContract",
    "bind_ontology",
    "load_tbox",
    "column_signature",
    "table_column_signatures",
    "tail_profile_native",
    "evt_calibrate_native",
    "rolling_evt_calibrate_native",
    "tailflow_score_table",
    "parse_tbox_native",
    "score_edge_native",
    "level_split_native",
    "detect_placeholders_native",
    "inherited_walk_native",
    "decision_audit_native",
    "relation_encode_native",
]
