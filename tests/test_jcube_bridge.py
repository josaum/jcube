"""Unit tests for event_jepa_cube.jcube_bridge including HyperEncodingResult Flight ingestion."""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")

from event_jepa_cube import (  # noqa: E402
    BridgeConfig,
    HyperPlatonicEncoder,
    push_hyper_encodings_to_mycelia,
)


class _StubFlightStore:
    def __init__(self) -> None:
        self.ensured: list[tuple[str, int, str]] = []
        self.calls: list[dict[str, Any]] = []
        self.searched: list[dict[str, Any]] = []

    def ensure_collection(self, name: str, *, dimension: int, modality: str = "tabular") -> None:
        self.ensured.append((name, dimension, modality))

    def store_vectors(self, collection: str, vectors: dict[str, list[float]], **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"collection": collection, "vectors": vectors, **kwargs})
        return {"inserted": len(vectors)}

    def search_similar(self, collection: str, **kwargs: Any) -> dict[str, Any]:
        self.searched.append({"collection": collection, **kwargs})
        return {"matches": []}


def test_push_hyper_encodings_to_mycelia_preserves_telemetry_and_batching() -> None:
    torch.manual_seed(13)
    enc = HyperPlatonicEncoder(text_dim=8, latent_dim=6, embed_dim=6, key_dim=4, val_dim=4, num_probes=2)
    vocab = {"T0": 0, "T1": 1, "T2": 2}
    cards = torch.randn(3, 8)
    freqs = torch.tensor([3.0, 2.0, 1.0])
    enc.eval()
    with torch.inference_mode():
        schema = enc.compile_schema(cards, freqs)

    tok_arr = pa.array([["T0", "T1"], ["T1", "T2", "T0"], ["T0", "T2"]], type=pa.list_(pa.string()))
    hr_arr = pa.array([[0.0, 2.0], [0.0, 1.5, 4.0], [1.0, 5.0]], type=pa.list_(pa.float32()))
    res = enc.encode_arrow(tok_arr, hr_arr, vocab, schema, max_len=8)

    store = _StubFlightStore()
    cfg = BridgeConfig(
        base_url="http://localhost:8000",
        api_key="test-key",
        namespace="hosp",
        collection="hospital_tail_test",
        filter_tag="hyper_adm",
        batch_size=2,
        graph_path="/unused",
        weights_path="/unused",
        tenant_id="tenant_a",
        repo="jcube",
        rev="v1",
        key_types=frozenset({"INTERNACAO"}),
    )

    entity_ids = ["GOHOSP-CNU/ID_CD_INTERNACAO_1", "GOHOSP-CNU/ID_CD_INTERNACAO_2", "adm_3"]
    summary = push_hyper_encodings_to_mycelia(
        store,
        cfg,
        entity_ids,
        res,
        use_directions=True,
        evt_surprise_bits=[7.2, 4.5, 1.1],
        evt_exceedance_probs=[0.005, 0.03, 0.40],
        tail_exceed_probs=[0.81, 0.25, 0.04],
        archetype_labels=["cluster_1", "cluster_0", "cluster_3"],
        extra_metadata_by_id={"adm_3": {"payer": "GHO-PETROBRAS"}},
    )

    assert store.ensured == [("hospital_tail_test", 6, "tabular")]
    assert summary["selected"] == 3
    assert summary["inserted"] == 3
    assert summary["batch_count"] == 2
    assert summary["dimension"] == 6
    assert len(store.calls) == 2
    assert len(store.searched) == 1

    first_batch = store.calls[0]
    id1 = "GOHOSP-CNU/ID_CD_INTERNACAO_1"
    id2 = "GOHOSP-CNU/ID_CD_INTERNACAO_2"
    assert first_batch["filter_tag"] == "hyper_adm"
    assert first_batch["tenant_id"] == "tenant_a"
    assert "evt_alert:p01" in first_batch["relations_by_id"][id1]
    assert "evt_alert:p05" in first_batch["relations_by_id"][id1]
    assert "tail_archetype:cluster_1" in first_batch["relations_by_id"][id1]
    assert "evt_alert:p01" not in first_batch["relations_by_id"][id2]
    assert "evt_alert:p05" in first_batch["relations_by_id"][id2]
    assert first_batch["metadata_by_id"][id1]["source_db"] == "GOHOSP-CNU"
    assert first_batch["metadata_by_id"][id1]["evt_surprise_bits"] == 7.2
    assert first_batch["scalar_fields_by_id"][id1]["tail_exceed_prob"] == 0.81

    second_batch = store.calls[1]
    assert second_batch["metadata_by_id"]["adm_3"]["payer"] == "GHO-PETROBRAS"
    assert "evt_alert:p05" not in second_batch["relations_by_id"]["adm_3"]
