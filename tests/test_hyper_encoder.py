"""Unit tests for event_jepa_cube.hyper_encoder (HyperPlatonic-JEPA)."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")

from event_jepa_cube import (  # noqa: E402
    FastWeightTemporalMemory,
    HyperEncodingResult,
    HyperPlatonicEncoder,
    PerceiverLoRAHypernet,
    SchemaToWeightHypernet,
    TemporalJEPAPredictor,
    effective_rank,
    hyper_platonic_loss,
)


def test_schema_to_weight_invariance_to_vocab_size_and_order() -> None:
    torch.manual_seed(0)
    hyper = SchemaToWeightHypernet(text_dim=16, embed_dim=8, key_dim=6, val_dim=6, hidden_dim=24)
    hyper.eval()

    cards = torch.randn(4, 16)
    cb1 = hyper(cards[:3])
    cb2 = hyper(cards[[2, 0, 3, 1]])

    torch.testing.assert_close(cb1.token_emb[0], cb2.token_emb[1])
    torch.testing.assert_close(cb1.token_emb[1], cb2.token_emb[3])
    torch.testing.assert_close(cb1.token_emb[2], cb2.token_emb[0])
    torch.testing.assert_close(cb1.keys[0], cb2.keys[1])
    torch.testing.assert_close(cb1.values[2], cb2.values[0])
    torch.testing.assert_close(cb1.decay_rates[1], cb2.decay_rates[3])

    norms = cb2.keys.norm(dim=-1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)
    assert (cb2.decay_rates > 0).all()


def test_perceiver_lora_handles_variable_vocab_and_gradients() -> None:
    torch.manual_seed(1)
    net = PerceiverLoRAHypernet(text_dim=16, in_dim=20, out_dim=12, lora_rank=4, hidden_dim=16)

    for vocab_size in (12, 75):
        cards = torch.randn(vocab_size, 16)
        freqs = torch.rand(vocab_size) * 5.0
        lora_a, lora_b, delta_w = net(cards, freqs)
        assert lora_a.shape == (4, 20)
        assert lora_b.shape == (12, 4)
        assert delta_w.shape == (12, 20)
        assert torch.isfinite(delta_w).all()

    net.zero_grad()
    _, _, dw = net(torch.randn(18, 16), torch.rand(18) * 3.0)
    dw.pow(2).sum().backward()
    assert net.queries.grad is not None
    assert net.queries.grad.abs().sum().item() > 0.0


def test_fast_weight_memory_streaming_parity_and_decay() -> None:
    torch.manual_seed(2)
    mem = FastWeightTemporalMemory(embed_dim=8, key_dim=6, val_dim=6, num_probes=3)
    mem.eval()

    batch, seq_len = 4, 5
    embs = torch.randn(batch, seq_len, 8)
    keys = torch.nn.functional.normalize(torch.randn(batch, seq_len, 6), dim=-1)
    vals = torch.randn(batch, seq_len, 6)
    dts = torch.tensor(
        [
            [0.0, 1.0, 4.0, 2.0, 0.5],
            [0.0, 0.2, 0.5, 1.0, 0.0],
            [0.0, 3.0, 2.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, True, False],
            [True, True, True, False, False],
            [True, False, True, False, True],
        ]
    )

    batch_state = mem(embs, keys, vals, dts, mask)

    stream_state = mem.init_state(batch, embs.device, embs.dtype)
    for t in range(seq_len):
        stream_state = mem.step(stream_state, embs[:, t], keys[:, t], vals[:, t], dts[:, t], mask[:, t])

    torch.testing.assert_close(batch_state, stream_state, atol=1e-5, rtol=1e-5)

    # Larger dt must decay prior memory strictly more than smaller dt when advancing with zero value.
    k_one = torch.zeros(1, 1, 6)
    k_one[0, 0, 0] = 1.0
    v_one = torch.ones(1, 1, 6)
    e_one = torch.zeros(1, 1, 8)
    s0 = mem.step(
        mem.init_state(1, embs.device, embs.dtype),
        e_one[:, 0],
        k_one[:, 0],
        v_one[:, 0],
        torch.tensor([0.0]),
        torch.tensor([True]),
    )
    # Advance with orthogonal key and zero value after short vs long gap
    k_two = torch.zeros(1, 6)
    k_two[0, 1] = 1.0
    v_zero = torch.zeros(1, 6)
    s_short = mem.step(s0, e_one[:, 0], k_two, v_zero, torch.tensor([0.1]), torch.tensor([True]))
    s_long = mem.step(s0, e_one[:, 0], k_two, v_zero, torch.tensor([20.0]), torch.tensor([True]))
    assert s_short.norm().item() > s_long.norm().item()


def test_hyper_platonic_encoder_zero_shot_new_schema_and_determinism() -> None:
    def run_once(seed: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        torch.manual_seed(seed)
        enc = HyperPlatonicEncoder(
            text_dim=16, embed_dim=8, key_dim=6, val_dim=6, num_probes=3, lora_rank=4, hidden_dim=24, latent_dim=8
        )
        pred = TemporalJEPAPredictor(latent_dim=8, hidden_dim=16)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=5e-3)

        cards_a = torch.randn(20, 16)
        freqs_a = torch.linspace(0.5, 5.0, 20)
        pad_a = 20

        toks = torch.randint(0, 20, (32, 6))
        dts = torch.rand(32, 6) * 4.0
        dts[:, 0] = 0.0
        spans = dts.sum(dim=1) / 72.0
        lens = torch.full((32,), 6, dtype=torch.long)

        pref_toks = toks.clone()
        pref_toks[:, 3:] = pad_a
        pref_dts = dts.clone()
        pref_dts[:, 3:] = 0.0
        pref_lens = torch.full((32,), 3, dtype=torch.long)
        pref_spans = pref_dts.sum(dim=1) / 72.0

        last_loss = 0.0
        for _ in range(15):
            opt.zero_grad()
            schema = enc.compile_schema(cards_a, freqs_a)
            z_pref, mem_pref = enc.encode_with_memory(pref_toks, pref_dts, pref_spans, pref_lens, schema, pad_a)
            z_full = enc(toks, dts, spans, lens, schema, pad_a)
            z_hat = pred(z_pref, spans - pref_spans)
            held_idx = toks[:, 4]
            loss, _ = hyper_platonic_loss(
                z_hat,
                z_full,
                torch.cat((z_pref, z_full), dim=0),
                mem_state=mem_pref,
                held_keys=schema.codebook.keys[held_idx],
                held_values=schema.codebook.values[held_idx],
            )
            loss.backward()
            opt.step()
            last_loss = float(loss.item())

        enc.eval()
        with torch.inference_mode():
            schema_a = enc.compile_schema(cards_a, freqs_a)
            za = enc(toks, dts, spans, lens, schema_a, pad_a)
            # Zero-shot compilation and forward pass on completely unseen schema B (V=37)
            cards_b = torch.randn(37, 16)
            freqs_b = torch.linspace(0.2, 4.0, 37)
            schema_b = enc.compile_schema(cards_b, freqs_b)
            toks_b = torch.randint(0, 37, (16, 5))
            dts_b = torch.rand(16, 5) * 3.0
            dts_b[:, 0] = 0.0
            zb = enc(toks_b, dts_b, dts_b.sum(dim=1) / 72.0, torch.full((16,), 5, dtype=torch.long), schema_b, 37)
        return za, zb, last_loss

    za1, zb1, loss1 = run_once(42)
    za2, zb2, loss2 = run_once(42)
    assert torch.isfinite(za1).all() and torch.isfinite(zb1).all()
    assert loss1 == pytest.approx(loss2)
    torch.testing.assert_close(za1, za2)
    torch.testing.assert_close(zb1, zb2)
    assert float(effective_rank(za1)) > 3.0
    assert float(effective_rank(zb1)) > 2.0


def test_hyper_encoder_encode_arrow_angular_radial_and_surprise() -> None:
    torch.manual_seed(7)
    enc = HyperPlatonicEncoder(text_dim=16, latent_dim=12, embed_dim=8, key_dim=6, val_dim=6, num_probes=3)
    vocab = {"A": 0, "B": 1, "C": 2, "D": 3}
    cards = torch.randn(4, 16)
    cards[3] = -cards[0]  # strongly contrast token D against A
    freqs = torch.tensor([3.0, 2.0, 1.5, 1.0], dtype=torch.float32)

    enc.eval()
    with torch.inference_mode():
        schema = enc.compile_schema(cards, freqs)

    tok_arr = pa.array([["A", "A", "A", "A"], ["A", "A", "A", "D"], ["B", "C", "UNKNOWN"]], type=pa.list_(pa.string()))
    hr_arr = pa.array([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [10.0, 16.0, 22.0]], type=pa.list_(pa.float32()))

    res = enc.encode_arrow(tok_arr, hr_arr, vocab, schema, max_len=8, batch_size=2)
    assert isinstance(res, HyperEncodingResult)
    assert res.embeddings.shape == (3, 12)
    assert res.directions.shape == (3, 12)
    assert res.radial_energy.shape == (3,)
    assert res.max_surprise.shape == (3,)
    assert res.mean_surprise.shape == (3,)
    assert res.spike_step.shape == (3,)
    assert torch.isfinite(res.embeddings).all()
    assert torch.isfinite(res.max_surprise).all()

    torch.testing.assert_close(res.directions.norm(dim=-1), torch.ones(3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(res.radial_energy, res.embeddings.norm(dim=-1), atol=1e-5, rtol=1e-5)
    assert int(res.spike_step[1].item()) == 3
    assert float(res.max_surprise[1].item()) > float(res.max_surprise[0].item())

    # Exact parity against manual encode_with_memory call
    pad_id = len(vocab)
    toks_ref = torch.tensor(
        [
            [0, 0, 0, 0, pad_id, pad_id, pad_id, pad_id],
            [0, 0, 0, 3, pad_id, pad_id, pad_id, pad_id],
            [1, 2, pad_id, pad_id, pad_id, pad_id, pad_id, pad_id],
        ],
        dtype=torch.long,
    )
    dts_ref = torch.tensor(
        [
            [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    spans_ref = torch.tensor([3.0 / 72.0, 3.0 / 72.0, 12.0 / 72.0], dtype=torch.float32)
    lens_ref = torch.tensor([4, 4, 3], dtype=torch.long)
    with torch.inference_mode():
        ref_z, _ = enc.encode_with_memory(toks_ref, dts_ref, spans_ref, lens_ref, schema, pad_id)
    torch.testing.assert_close(res.embeddings, ref_z, atol=1e-5, rtol=1e-5)

    # Empty input edge case
    empty_res = enc.encode_arrow(
        pa.array([], type=pa.list_(pa.string())),
        pa.array([], type=pa.list_(pa.float32())),
        vocab,
        schema,
    )
    assert empty_res.embeddings.shape == (0, 12)
    assert empty_res.max_surprise.shape == (0,)


def test_hyper_platonic_loss_vocab_ce_and_weak_sigreg() -> None:
    torch.manual_seed(11)
    enc = HyperPlatonicEncoder(
        text_dim=16, embed_dim=8, key_dim=6, val_dim=6, num_probes=3, lora_rank=4, hidden_dim=24, latent_dim=10
    )
    pred = TemporalJEPAPredictor(latent_dim=10, hidden_dim=16)

    cards = torch.randn(15, 16)
    freqs = torch.linspace(0.5, 4.0, 15)
    pad_id = 15

    toks = torch.randint(0, 15, (16, 5))
    dts = torch.rand(16, 5) * 3.0
    dts[:, 0] = 0.0
    lens = torch.full((16,), 5, dtype=torch.long)
    spans = dts.sum(dim=1) / 72.0

    pref_toks = toks.clone()
    pref_toks[:, 3:] = pad_id
    pref_dts = dts.clone()
    pref_dts[:, 3:] = 0.0
    pref_lens = torch.full((16,), 3, dtype=torch.long)
    pref_spans = pref_dts.sum(dim=1) / 72.0

    enc.zero_grad()
    pred.zero_grad()
    schema = enc.compile_schema(cards, freqs)
    z_pref, mem_pref = enc.encode_with_memory(pref_toks, pref_dts, pref_spans, pref_lens, schema, pad_id)
    z_full = enc(toks, dts, spans, lens, schema, pad_id)
    z_hat = pred(z_pref, spans - pref_spans)
    held_idx = toks[:, 4]

    loss, stats = hyper_platonic_loss(
        z_hat,
        z_full,
        torch.cat((z_pref, z_full), dim=0),
        mem_state=mem_pref,
        held_keys=schema.codebook.keys[held_idx],
        codebook_values=schema.codebook.values,
        held_indices=held_idx,
        mem_weight=0.5,
        cov_weight=0.05,
        sac_weight=0.0,
        norm_weight=0.02,
        var_weight=0.0,
        mean_weight=0.0,
        reg_mode="weak",
        jepa_mode="infonce",
    )
    assert torch.isfinite(loss)
    assert stats["sac"] == 0.0
    assert stats["var_floor"] == 0.0
    assert stats["mem"] > 0.0
    loss.backward()
    assert enc.schema_net.sem_proj.weight.grad is not None
    assert enc.schema_net.sem_proj.weight.grad.abs().sum().item() > 0.0
    assert enc.memory.gate_net.weight.grad is not None
    assert enc.memory.gate_net.weight.grad.abs().sum().item() > 0.0


def test_hyper_platonic_hospital_arrow_evt_ipc_and_flight_export(tmp_path: Path) -> None:
    import numpy as np

    from event_jepa_cube import evt_calibrate_scores, fit_conditional_gpd_head, read_arrow_ipc_mmap
    from examples.hyper_platonic_hospital import (
        export_hyper_encodings_arrow_ipc,
        push_hospital_encodings_to_mycelia,
    )

    class _StubStore:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def ensure_collection(self, name: str, *, dimension: int, modality: str = "tabular") -> None:
            return None

        def store_vectors(self, collection: str, vectors: dict[str, list[float]], **kwargs: object) -> dict[str, int]:
            self.calls.append({"collection": collection, "vectors": vectors, **kwargs})
            return {"inserted": len(vectors)}

        def search_similar(self, collection: str, **kwargs: object) -> dict[str, list[object]]:
            return {"matches": []}

    torch.manual_seed(21)
    rng = np.random.default_rng(21)
    n = 48
    enc_a = HyperPlatonicEncoder(
        text_dim=12, embed_dim=8, key_dim=4, val_dim=4, num_probes=2, hidden_dim=16, latent_dim=8
    )
    enc_b = HyperPlatonicEncoder(
        text_dim=12, embed_dim=8, key_dim=4, val_dim=4, num_probes=2, hidden_dim=16, latent_dim=8
    )
    vocab = {"T0": 0, "T1": 1, "T2": 2, "T3": 3}
    cards = torch.randn(4, 12)
    freqs = torch.tensor([4.0, 3.0, 2.0, 1.0])
    enc_a.eval()
    enc_b.eval()
    with torch.inference_mode():
        sch_a = enc_a.compile_schema(cards, freqs)
        sch_b = enc_b.compile_schema(cards, freqs)

    tok_rows = [[f"T{i % 4}", f"T{(i + 1) % 4}", f"T{(i + 2) % 4}"] for i in range(n)]
    hr_rows = [[0.0, 3.0, 8.0] for _ in range(n)]
    tok_arr = pa.array(tok_rows, type=pa.list_(pa.string()))
    hr_arr = pa.array(hr_rows, type=pa.list_(pa.float32()))
    res_a = enc_a.encode_arrow(tok_arr, hr_arr, vocab, sch_a, max_len=6)
    res_b = enc_b.encode_arrow(tok_arr, hr_arr, vocab, sch_b, max_len=6)

    rem_days = np.exp(rng.normal(1.2, 0.7, size=n)).astype(np.float64)
    surp = (res_a.max_surprise + res_b.max_surprise).numpy().astype(np.float64)
    evt = evt_calibrate_scores(surp, surp, threshold_quantile=0.80)
    feats = np.column_stack([res_a.directions.numpy(), res_b.directions.numpy(), surp]).astype(np.float64)
    head = fit_conditional_gpd_head(feats, rem_days, threshold_quantile=0.80, epochs=40, seed=21)
    tail_probs = np.asarray(head.predict(feats)["exceed_prob"], dtype=np.float64)

    ipc_path = tmp_path / "hyper_hospital_test.arrow"
    export_hyper_encodings_arrow_ipc(
        ipc_path,
        res_a,
        res_b,
        rem_days=rem_days,
        evt_surprise_bits=evt.surprise_bits,
        evt_p_values=evt.exceedance_probs,
        tail_exceed_probs=tail_probs,
        source="TEST-HOSP",
    )
    loaded = read_arrow_ipc_mmap(ipc_path)
    assert loaded.num_rows == n
    assert loaded["entity_id"].to_pylist()[0] == "TEST-HOSP/test_0"
    assert "view_a_dir" in loaded.schema.names and "evt_p_value" in loaded.schema.names

    store = _StubStore()
    summary = push_hospital_encodings_to_mycelia(
        res_b,
        source="TEST-HOSP",
        collection="hospital_test_flight",
        evt_surprise_bits=evt.surprise_bits,
        evt_p_values=evt.exceedance_probs,
        tail_exceed_probs=tail_probs,
        store=store,
    )
    assert summary["selected"] == n
    assert summary["inserted"] == n
    assert len(store.calls) == 1
    first_meta = store.calls[0]["metadata_by_id"]  # type: ignore[index]
    assert "TEST-HOSP/test_0" in first_meta  # type: ignore[operator]
