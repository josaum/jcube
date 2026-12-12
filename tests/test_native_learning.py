import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import tomllib

import event_jepa_cube as jc
from event_jepa_cube.native_graph import _graph_lib, tailflow_score_table

lib = _graph_lib()
if os.getenv("JCUBE_REQUIRE_NATIVE") != "1" and lib is None:
    pytest.skip("requires the native Rust library", allow_module_level=True)


def test_training_reproducible_with_stable_identity_and_no_edge_order_dependence():
    t = pa.table({"subject_id": ["a", "δ", "g"], "object_id": ["b", "c", "f"]})
    run = jc.train_graph(t, dim=8, epochs=12)
    assert jc.train_graph(pa.concat_tables([t.slice(1), t.slice(0, 1), t])).embeddings.num_rows == 6
    other = jc.train_graph(pa.concat_tables([t.slice(1), t.slice(0, 1), t]), dim=8, epochs=12)
    assert run.embeddings.equals(other.embeddings, check_metadata=True)
    assert run.before == jc.train_graph(t, dim=8, epochs=0).after
    assert run.after["ranking_loss"] < run.before["ranking_loss"]
    assert run.comparisons == 6
    assert json.loads(run.embeddings.schema.metadata[b"jcube.training"])["metrics_on"] == "training_pairs"
    assert run.embeddings.column("node_id").to_pylist() == sorted("aδgbcf")
    np.testing.assert_allclose(np.linalg.norm(run.embeddings["embedding"].to_pylist(), axis=1), 1.0, rtol=1e-6)


def test_no_treating_real_edges_as_negatives():
    with pytest.raises(RuntimeError, match="valid non-neighbours"):
        jc.train_graph(pa.table({"subject_id": ["a", "a", "b"], "object_id": ["b", "c", "c"]}))
    with pytest.raises(RuntimeError, match="null graph"):
        jc.train_graph(pa.table({"subject_id": ["a", "a", None], "object_id": ["b", "c", "c"]}))


def test_predictions_projection_and_invalid_features():
    t = pa.table({"a": [1.0, -1.0, 1.0, -1.0], "b": [10] * 4})
    predicted = jc.predict_sequence(t, context_length=1, num_steps=3, epochs=50)
    np.testing.assert_allclose(predicted["a"].to_pylist(), [1.0, -1.0, 1.0], atol=1e-5)
    assert predicted["b"].to_pylist() == [10.0] * 3
    x = jc.project_embeddings(t, dim=3, seed=7)
    assert x.equals(jc.project_embeddings(t, dim=3, seed=7))
    assert not x.equals(jc.project_embeddings(t, dim=3, seed=8))
    np.testing.assert_allclose(np.linalg.norm(x.to_pylist(), axis=1), 1.0)
    with pytest.raises(ValueError, match="uint32"):
        jc.project_embeddings(t, dim=-1)
    with pytest.raises(RuntimeError, match="finite"):
        jc.project_embeddings(pa.table({"a": [0.0, float("inf")]}), dim=4)


def test_spectrum_and_losses_agree_with_independent_reference():
    rng = np.random.default_rng(6)
    a = rng.normal(size=(38, 7))
    a[:, 4] = a[:, 2] - a[:, 1]
    t = pa.table({str(i): a[:, i] for i in range(7)})
    p = jc.representation_health(t)
    c = np.cov(a.T, bias=True)
    eigen = np.linalg.eigvalsh(c).clip(min=0)
    probs = eigen / eigen.sum()
    assert p["effective_rank"] == pytest.approx(np.exp(-(probs * np.log(probs.clip(min=1e-12))).sum()))
    assert p["sac"] == pytest.approx(
        0.5 * ((a.mean(axis=0) ** 2).sum() + np.trace(c) - np.linalg.slogdet(c + 1e-4 * np.eye(7))[1] - 7)
    )
    assert p["norm"] == pytest.approx(((np.mean(a * a, axis=1) - 1) ** 2).mean())
    from event_jepa_cube.native_graph import lcg_samples

    directions = lcg_samples(64 * 7, 42, normal=True).to_numpy().astype(np.float64).reshape(64, 7)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    x = (a - a.mean(axis=0)) / a.std(axis=0, ddof=1)
    grid = np.linspace(-5, 5, 17)
    weight = np.exp(-(grid**2))
    error = np.exp(1j * (x @ directions.T)[:, :, None] * grid).mean(axis=0) - np.exp(-(grid**2) / 2)
    weight[[0, -1]] *= 0.5
    assert p["sigreg"] == pytest.approx(len(a) * 0.625 * (np.abs(error) ** 2 @ weight).mean(), abs=1e-9)
    assert p == jc.representation_health(t)


def test_calibrated_tail_and_checkpoint(tmp_path: Path):
    table = pa.table({"a": [1.0, 2.0, 3.0, 4.0] * 12 + [800.0], "b": [2.0, 1.0, 5.0, 3.0] * 12 + [555.0]})
    m = jc.CalibratedTailFlow.meta_fit(synthetic_steps=3, seed=6)
    scores = m.score_table(table)
    assert np.argmax(scores.to_numpy()) == 48
    assert scores.equals(tailflow_score_table(table, nu=m.nu))
    p = tmp_path / "checkpoint.json"
    m.save(p)
    assert m == jc.CalibratedTailFlow.load(p)
    with pytest.raises(FileExistsError):
        m.save(p)
    p.write_bytes(b"PK\x03\x04")
    with pytest.raises(ValueError, match="checkpoint"):
        jc.CalibratedTailFlow.load(p)


def test_native_calls_do_not_load_torch():
    code = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch","transformers","sentence_transformers","peft","torchvision"}:
            raise AssertionError(f"Attempted to load {fullname}")
sys.meta_path.insert(0, Guard())
import pyarrow as pa
import event_jepa_cube as j
t=pa.table({'x':[1.,2.,3.,4.]*10,'y':[0.,1.,2.,3.]*10})
fit=j.train_graph(pa.table({'subject_id':['a','b'],'object_id':['c','d']}))
assert j.load_embedding_matrix(fit.embeddings,node_vocab=['d','c','a','b']).shape==(4,64)
j.predict_sequence(t)
j.project_embeddings(t,dim=3)
j.representation_health(t)
j.CalibratedTailFlow.meta_fit(synthetic_steps=2).score_table(t)
from event_jepa_cube.hyper_tail_flow import HyperTailFlow,HyperTailFlowConfig
assert HyperTailFlow is j.HyperTailFlow
m=HyperTailFlow(HyperTailFlowConfig()).meta_fit(synthetic_steps=2,seed=3)
assert len(m.score_table(t))==len(t)
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_every_published_extra_is_free_of_torch_dependencies():
    meta = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    deps = meta["dependencies"] + sum(meta["optional-dependencies"].values(), [])
    assert not any("torch" in requirement.lower() for requirement in deps)


def test_single_projection_and_empty_or_unsafe_inputs():
    t = pa.table({"x": [1.0]})
    assert len(jc.project_embeddings(t, dim=3)) == 1
    with pytest.raises(RuntimeError, match="two rows"):
        jc.representation_health(t)
    with pytest.raises(ValueError, match="finite"):
        jc.CalibratedTailFlow(2.5, 1, 0).score_table(pa.table({"x": [1.0, float("nan")]}))
    with pytest.raises(RuntimeError, match="budget"):
        jc.predict_sequence(pa.table({"x": np.ones(1000)}), context_length=500, epochs=10000)


@pytest.mark.parametrize("typ", [pa.float32(), pa.float64()])
def test_arrow_vector_handoff_preserves_slice_shape_and_health(typ):
    packed = pa.array([[9, 9], [1, 2], [2, 4], [4, 3], [9, 9]], pa.list_(typ, 2))
    dense = pa.table({"a": [1.0, 2.0, 4.0], "b": [2.0, 4.0, 3.0]})
    for vectors in (packed.slice(1, 3), pa.chunked_array([packed.slice(1, 1), packed.slice(2, 2)])):
        assert jc.project_embeddings(vectors, dim=4).equals(jc.project_embeddings(dense, dim=4))
        assert jc.representation_health(vectors) == jc.representation_health(dense)
    with pytest.raises(RuntimeError, match="null feature"):
        jc.representation_health(pa.array([[1, None], [1, 2]], pa.list_(typ, 2)))
    with pytest.raises(TypeError):
        jc.project_embeddings(pa.array([[1, 2]]), dim=3)


@pytest.mark.parametrize("steps,seed,nu", [(1, 42, 4.0), (3, 6, 8.0), (5, 2**32 - 1, 2.5), (40, 42, 2.5)])
def test_calibration_runs_as_one_native_operation(steps, seed, nu, monkeypatch):
    import event_jepa_cube.native_learning as learning

    calls = []
    dispatch = learning._run

    def observe(table, op, a, b, c):
        calls.append((op, a, b, c))
        return dispatch(table, op, a, b, c)

    monkeypatch.setattr(learning, "_run", observe)
    assert jc.CalibratedTailFlow.meta_fit(synthetic_steps=steps, seed=seed).nu == nu
    assert calls == [(5, steps, 0, seed)]


def test_public_tail_engine_fits_saves_scores_and_reloads_without_a_pickle(tmp_path):
    t = pa.table({"values": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 500.0]})
    path = tmp_path / "hypertailflow.pt"
    engine = jc.HyperTailFlow(jc.HyperTailFlowConfig())
    with pytest.raises(RuntimeError, match="meta_fit"):
        engine.save(path)
    engine.meta_fit(synthetic_steps=2, seed=3)
    engine.save(path)
    assert json.loads(path.read_text())["backend"] == "rust-tailflow-calibrated-v1"
    restored = jc.HyperTailFlow.load(path)
    assert engine.score_table(t).equals(restored.score_table(t))
    assert np.argmax(restored.score_table(t).to_numpy()) == 8
    assert "anomaly_score" in restored.predict_arrow(t).schema.names
    with jc.connect(":memory:") as db:
        db.write("events", t)
        assert restored.predict_arrow(db.table("events")).equals(restored.predict_arrow(t))
    with pytest.raises(TypeError):
        jc.HyperTailFlow(num_blocks=2)
    with pytest.raises(ValueError):
        jc.HyperTailFlow(device="cuda")
    with pytest.raises(FileExistsError):
        restored.save(path)
    path.write_bytes(b"PK\x03\x04")
    with pytest.raises(ValueError, match="checkpoint"):
        jc.HyperTailFlow.load(path)


def test_training_receipt_comes_from_native_keyed_result():
    base = pa.table({"subject_id": ["z", "c", "a"], "object_id": ["d", "b", "g"]})
    result = jc.train_graph(base, dim=8, epochs=4, seed=33)
    receipt = json.loads(result.embeddings.schema.metadata[b"jcube.training"])
    assert len(receipt["graph_sha256"]) == 64
    assert receipt["comparisons"] == result.comparisons
    assert receipt["initial"] == list(result.before.values())
    assert receipt["fitted"] == list(result.after.values())
    assert receipt["backend"]["library_sha256"]
    changed = base.set_column(1, "object_id", pa.array(["g", "b", "d"]))
    other = jc.train_graph(changed, dim=8, epochs=4, seed=33)
    assert receipt["graph_sha256"] != json.loads(other.embeddings.schema.metadata[b"jcube.training"])["graph_sha256"]


@pytest.mark.parametrize("stream", [False, True])
def test_standalone_rust_graph_trainer_agrees_with_python(tmp_path, stream):
    target = Path(os.environ.get("CARGO_TARGET_DIR", Path(__file__).parents[1] / "rust" / "target"))
    name = "jcube-fit.exe" if os.name == "nt" else "jcube-fit"
    binary = target / "release" / name
    if not binary.exists() and os.getenv("JCUBE_REQUIRE_NATIVE") != "1":
        pytest.skip("standalone graph trainer not built")
    graph = pa.table({"subject_id": ["z", "a", "b"], "object_id": ["γ", "d", "c"]})
    source = tmp_path / "input.arrow"
    artifact = tmp_path / "out.arrow"
    with source.open("xb") as sink, (pa.ipc.new_stream if stream else pa.ipc.new_file)(sink, graph.schema) as writer:
        writer.write_table(graph, max_chunksize=1)
    cmd = [str(binary), str(source), str(artifact), "7", "4", "97"]
    completed = subprocess.run(cmd, capture_output=True, check=True, env={**os.environ, "PATH": ""})
    with pa.ipc.open_file(str(artifact)) as reader:
        trained = reader.read_all()
    receipt = json.loads(completed.stdout)
    assert receipt == json.loads(trained.schema.metadata[b"jcube.training"])
    python = jc.train_graph(graph, dim=7, epochs=4, seed=97).embeddings
    expected = json.loads(python.schema.metadata[b"jcube.training"])
    assert all(v == expected[k] for k, v in receipt.items() if k != "backend")
    assert trained.equals(python)
    before = artifact.read_bytes()
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert before == artifact.read_bytes()
