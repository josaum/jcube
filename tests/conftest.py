"""Shared pytest fixtures and marker routing for JCube (`event-jepa-cube`)."""

from __future__ import annotations

import os
from typing import Any

import pytest

_NATIVE_MODULES = frozenset(
    {
        "test_alignment_bridge",
        "test_arrow_ipc",
        "test_edges_native",
        "test_embedding_artifact",
        "test_native_distill",
        "test_native_graph",
        "test_native_learning",
        "test_ontology_model",
    }
)

_TORCH_MODULES = frozenset(
    {
        "test_arrow_bridge",
        "test_bijepa",
        "test_fused_hash_embedding",
        "test_hospital_next_token",
        "test_hyper_encoder",
        "test_hyper_tail_flow",
        "test_identity_and_cache",
        "test_jcube_bridge",
        "test_platonic_hospital_jepa",
        "test_predictors",
        "test_regularizers",
        "test_scale_pipeline_v6",
        "test_scale_pipeline_v7",
        "test_tail_flow",
        "test_train_local",
        "test_v7_benchmark",
        "test_v7_quality",
    }
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply canonical JCube markers (`unit`, `native`, `torch`, `invariant`) automatically."""
    for item in items:
        path_parts = item.path.parts
        stem = item.path.stem
        if "e2e_antigravity" in path_parts:
            item.add_marker(pytest.mark.invariant)
        elif stem in _NATIVE_MODULES:
            item.add_marker(pytest.mark.native)
        elif stem in _TORCH_MODULES:
            item.add_marker(pytest.mark.torch)
        else:
            item.add_marker(pytest.mark.unit)


@pytest.fixture
def native_graph_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Return `event_jepa_cube.native_graph` with native Rust library enforced under `JCUBE_REQUIRE_NATIVE=1`."""
    from event_jepa_cube import native_graph

    monkeypatch.delenv("JCUBE_NO_RUST", raising=False)
    if native_graph._graph_lib() is None:
        if os.environ.get("JCUBE_REQUIRE_NATIVE") == "1":
            pytest.fail("JCUBE_REQUIRE_NATIVE=1 is set, but libjcube_arrow_ipc was not built")
        pytest.skip("build the pinned Rust library to exercise native graph kernels")
    return native_graph
