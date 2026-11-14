"""Identity must survive vocabulary growth; cache reuse must prove content."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from event_jepa_cube.identity import stable_node_key  # noqa: E402
from event_jepa_cube.scale_pipeline_v7 import (  # noqa: E402
    GraphTensors,
    TemporalLinkEncoder,
    V7Config,
    _bge_cache_identity,
    _bge_cache_path,
    _load_bge_rows,
    _write_bge_cache,
    sample_typed_neighbors,
)


def test_external_identity_and_neighbor_views_survive_vocabulary_growth():
    cfg = V7Config(latent_dim=8, codebook_size=64)
    old = GraphTensors(["patient/b", "patient/c"], torch.tensor([0]), torch.tensor([1]), torch.tensor([]).long(), None)
    new = GraphTensors(
        ["unrelated/a", "patient/c", "patient/b"], torch.tensor([2]), torch.tensor([1]), torch.tensor([]).long(), None
    )
    a = TemporalLinkEncoder(cfg, torch.zeros(0, 8), old.onto_positions, old.identity_keys)
    b = TemporalLinkEncoder(cfg, torch.zeros(0, 8), new.onto_positions, new.identity_keys)
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.hash_embed(torch.tensor([0])), b.hash_embed(torch.tensor([2])))
    assert torch.equal(a.hash_embed(torch.tensor([1])), b.hash_embed(torch.tensor([1])))
    x = a(torch.tensor([0]), *sample_typed_neighbors(old, torch.tensor([0]), 4, 42))
    y = b(torch.tensor([2]), *sample_typed_neighbors(new, torch.tensor([2]), 4, 42))
    assert torch.equal(x, y)
    assert stable_node_key("tenant-A/patient/1") != stable_node_key("tenant-B/patient/1")
    assert a.codebook.weight.numel() == b.codebook.weight.numel()


def test_duplicate_or_colliding_identity_is_rejected(monkeypatch):
    # Inject the collision in the Python oracle; the native ABI separately
    # rejects duplicate keys and is differentially checked against this oracle.
    monkeypatch.setenv("JCUBE_NO_RUST", "1")
    monkeypatch.setattr("event_jepa_cube.scale_pipeline_v7.stable_node_key", lambda _: 1)
    with pytest.raises(ValueError, match="collision"):
        GraphTensors(["a", "b"], torch.tensor([0]), torch.tensor([1]), torch.tensor([]).long(), None)


def test_codebook_hash_uses_high_identity_bits():
    cfg = V7Config(latent_dim=8, codebook_size=256)
    model = TemporalLinkEncoder(cfg, torch.zeros(0, 8), torch.tensor([]).long(), torch.tensor([1, 257]))
    # The former linear modular hash aliased IDs differing by codebook_size.
    assert not torch.equal(model.hash_embed(torch.tensor([0])), model.hash_embed(torch.tensor([1])))


def test_cache_invalidates_equal_count_reordering_model_revision_and_tokenizer_recipe(tmp_path, monkeypatch):
    cfg = V7Config(bge_model="test/encoder", bge_revision="1" * 40, artifact_dir=str(tmp_path))
    calls = []

    def encode(config, texts):
        calls.append((config.bge_model, config.bge_revision, config.bge_max_length, tuple(texts)))
        return torch.full((len(texts), 8), float(len(calls)))

    monkeypatch.setattr("event_jepa_cube.scale_pipeline_v7._encode_bge", encode)
    first = _load_bge_rows(cfg, ["alpha", "beta"])
    assert torch.equal(first, _load_bge_rows(cfg, ["alpha", "beta"]))
    assert len(calls) == 1
    for config, texts in (
        (cfg, ["alpha", "changed"]),
        (cfg, ["beta", "alpha"]),
        (replace(cfg, bge_model="other/encoder"), ["alpha", "beta"]),
        (replace(cfg, bge_revision="2" * 40), ["alpha", "beta"]),
        (replace(cfg, bge_max_length=256), ["alpha", "beta"]),
    ):
        assert not torch.equal(first, _load_bge_rows(config, texts))
    assert len(calls) == 6
    # Moving only the run directory reuses the exact shared feature recipe.
    shared = replace(cfg, artifact_dir=str(tmp_path / "another-run"), bge_cache_dir=str(tmp_path / ".bge-cache"))
    assert torch.equal(first, _load_bge_rows(shared, ["alpha", "beta"]))
    assert len(calls) == 6


def test_legacy_and_corrupted_cache_are_not_reused(tmp_path, monkeypatch):
    cfg = V7Config(bge_model="fixture", artifact_dir=str(tmp_path))
    torch.save(torch.ones(1, 8) * 99, tmp_path / "ontology_bge_embeddings.pt")
    (tmp_path / "ontology_bge_meta.json").write_text('{"n_matched":1}')
    monkeypatch.setattr("event_jepa_cube.scale_pipeline_v7._encode_bge", lambda *_: torch.ones(1, 8))
    assert torch.equal(_load_bge_rows(cfg, ["alpha"]), torch.ones(1, 8))
    path = _bge_cache_path(cfg, _bge_cache_identity(cfg, ["alpha"]))
    path.write_bytes(b"incomplete write")
    assert torch.equal(_load_bge_rows(cfg, ["alpha"]), torch.ones(1, 8))
    assert (tmp_path / "ontology_bge_embeddings.pt").exists()


def test_failed_cache_replacement_preserves_last_good_entry(tmp_path, monkeypatch):
    cfg = V7Config(bge_model="fixture", artifact_dir=str(tmp_path))
    _write_bge_cache(cfg, ["alpha"], torch.ones(1, 8))
    path = _bge_cache_path(cfg, _bge_cache_identity(cfg, ["alpha"]))
    before = path.read_bytes()

    def interrupted(*args, **kwargs):
        raise OSError("simulated interrupted writer")

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        _write_bge_cache(cfg, ["alpha"], torch.zeros(1, 8))
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


def test_cache_rejects_invalid_encoder_rows(tmp_path):
    cfg = V7Config(bge_model="fixture", artifact_dir=str(tmp_path))
    with pytest.raises(ValueError, match="shape"):
        _write_bge_cache(cfg, ["alpha"], torch.zeros(2, 8))
    with pytest.raises(ValueError, match="non-finite"):
        _write_bge_cache(cfg, ["alpha"], torch.full((1, 8), float("nan")))
