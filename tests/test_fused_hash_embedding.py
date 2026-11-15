"""Numerical/gradient and checkpoint compatibility of weighted hash bags."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from event_jepa_cube.scale_pipeline_v7 import TemporalLinkEncoder, V7Config  # noqa: E402


@pytest.mark.parametrize("hashes", [1, 2, 4, 8])
@pytest.mark.parametrize("shape", [(), (0,), (17,), (3, 7)])
def test_fused_hash_lookup_and_gradient_match_reference(hashes, shape):
    cfg = V7Config(latent_dim=16, codebook_size=8, n_hashes=hashes, fused_hash_embedding=False)
    keys = torch.tensor([0, 1, 2**40, 2**63 - 1, 17], dtype=torch.int64)
    empty = torch.zeros(0, 16)
    positions = torch.zeros(0, dtype=torch.int64)
    reference = TemporalLinkEncoder(cfg, empty, positions, keys)
    fused = TemporalLinkEncoder(replace(cfg, fused_hash_embedding=True), empty, positions, keys)
    fused.load_state_dict(reference.state_dict(), strict=True)
    # A small table forces repeated buckets, signs and collision accumulation.
    count = 1
    for size in shape:
        count *= size
    nodes = (torch.arange(count) % keys.numel()).reshape(shape)
    expected, actual = reference.hash_embed(nodes), fused.hash_embed(nodes)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    weight = torch.linspace(-1, 1, expected.numel()).reshape(expected.shape)
    (expected * weight).sum().backward()
    (actual * weight).sum().backward()
    torch.testing.assert_close(fused.codebook.weight.grad, reference.codebook.weight.grad, rtol=2e-6, atol=2e-6)
    assert set(reference.state_dict()) == set(fused.state_dict())
    assert sum(p.numel() for p in reference.parameters()) == sum(p.numel() for p in fused.parameters())


def test_fused_hash_lookup_supports_noncontiguous_neighbors_and_frozen_rows():
    cfg = V7Config(latent_dim=8, codebook_size=16, fused_hash_embedding=False)
    frozen = torch.arange(16).float().reshape(2, 8)
    positions = torch.tensor([1, 4])
    reference = TemporalLinkEncoder(cfg, frozen, positions)
    fused = TemporalLinkEncoder(replace(cfg, fused_hash_embedding=True), frozen, positions)
    fused.load_state_dict(reference.state_dict())
    nodes = torch.arange(30).reshape(5, 6).T
    assert not nodes.is_contiguous()
    expected, actual = reference.embed_ids(nodes), fused.embed_ids(nodes)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert torch.equal(actual[nodes == 1][0], frozen[0])
    assert torch.equal(actual[nodes == 4][0], frozen[1])


def test_automatic_hash_backend_preserves_cpu_reference():
    model = TemporalLinkEncoder(V7Config(latent_dim=8), torch.zeros(0, 8), torch.empty(0, dtype=torch.int64))
    assert not model.uses_fused_hash_embedding
    model.fused_hash_embedding = True
    assert model.uses_fused_hash_embedding
    model.fused_hash_embedding = False
    assert not model.uses_fused_hash_embedding


@pytest.mark.parametrize(
    "field", ["model_sha256", "optimizer_sha256", "optimizer_start_steps", "mean_loss", "validation"]
)
def test_comparison_checks_every_repetition(field):
    from scripts.benchmark_hash_embedding import comparison_checks

    rows = [
        {
            "repeat": repeat,
            "fused": mode,
            "model_sha256": "model",
            "optimizer_sha256": "optimizer",
            "optimizer_start_steps": [10.0],
            "first_loss": 1.0,
            "last_loss": 0.5,
            "mean_loss": 0.75,
            "validation": {"mrr": 0.6},
        }
        for repeat in range(3)
        for mode in (False, True)
    ]
    metrics = {"False": {"mrr": 0.6}, "True": {"mrr": 0.6}}
    assert comparison_checks(rows, metrics)["all_checks_passed"]
    rows[1][field] = "different"
    checks = comparison_checks(rows, metrics)
    assert not checks["all_checks_passed"]
    assert any(value is False for value in checks["pairs"][0].values())
    assert all(value is not False for value in checks["pairs"][-1].values())
    rows[1] = {**rows[0], "fused": True}
    metrics["True"] = {"mrr": 0.5}
    assert not comparison_checks(rows, metrics)["selected_test_exact"]
    with pytest.raises(ValueError, match="one reference and one fused"):
        comparison_checks(rows[:-1], metrics)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_automatic_cuda_hash_backend_matches_reference_gradients():
    cfg = V7Config(latent_dim=64, codebook_size=256)
    model = TemporalLinkEncoder(cfg, torch.zeros(0, 64), torch.empty(0, dtype=torch.int64)).cuda()
    assert model.uses_fused_hash_embedding
    nodes = torch.arange(8192, device="cuda").reshape(1024, 8) % 500
    actual = model.hash_embed(nodes)
    actual.square().sum().backward()
    gradient = model.codebook.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    model.fused_hash_embedding = False
    expected = model.hash_embed(nodes)
    expected.square().sum().backward()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(gradient, model.codebook.weight.grad, rtol=1e-5, atol=1e-5)
    model.fused_hash_embedding = None
    model.cpu()
    assert not model.uses_fused_hash_embedding
