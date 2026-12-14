"""Fast independent checks for algebra, gradients, Arrow and position locality."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from arrow_adapter import predict_arrow
from model import build_regularizer, correction, penalty
from sed11.trial import last
from sed13.operator import BASE, count, delta, mul, operands, tensor
from sed13.reference import product
from temporal import normalized_pair_change, sequence_change_loss

from event_jepa_cube.arrow_bridge import fixed_size_list_to_torch
from event_jepa_cube.embedding_artifact import load_embedding_matrix, save_embeddings
from event_jepa_cube.regularizers import TemporalDifferenceReg


def batch(rows=5):
    torch.manual_seed(144)
    h10, h20, h30 = (torch.randn(rows, 576) for _ in range(3))
    return (*operands(h10, h20, h30), h30, torch.randn(rows, 576))


def table():
    rng = np.random.default_rng(37)
    cols = {"node_id": pa.array(["α", "β", "c", "d"], type=pa.string())}
    for name in ("h10", "h20", "h30"):
        x = rng.standard_normal((4, 576)).astype("float32")
        cols[name] = pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), 576)
    return pa.table(cols)


class ResearchChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55)
        self.w = torch.randn(count("chain_32")) * 0.02

    def test_split_matches_independent_recursive_products(self):
        rng = np.random.default_rng(4)
        p, q, z = (rng.standard_normal((11, 32)) for _ in range(3))
        table16 = tensor(16, False, 0, torch.float64)
        actual = np.concatenate(
            [
                mul(
                    torch.from_numpy(q[:, i : i + 16]),
                    mul(torch.from_numpy(p[:, i : i + 16]), torch.from_numpy(z[:, i : i + 16]), table16),
                    table16,
                ).numpy()
                for i in (0, 16)
            ],
            axis=-1,
        )
        expected = np.concatenate(
            [product(q[:, i : i + 16], product(p[:, i : i + 16], z[:, i : i + 16])) for i in (0, 16)], axis=-1
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_scalar_path_and_gradients(self):
        data = batch()
        w = self.w.clone()
        w[BASE : BASE + 6 * 31] = 0
        a, c = w[:BASE].view(2, 6, 576)
        expected = last(data[-2] + data[3] * ((data[2] @ a.T / 24) @ c))
        for topology in ("ordered", "split", "random", "static"):
            actual, _ = correction(data, w, topology, 0)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        for topology in ("ordered", "split", "random", "static"):
            w = self.w.clone().requires_grad_()
            result, _ = correction(data, w, topology, 0)
            value = result.square().mean()
            value.backward()
            index, eps = BASE + 5, 1e-3
            plus, minus = w.detach().clone(), w.detach().clone()
            plus[index] += eps
            minus[index] -= eps
            yp = correction(data, plus, topology, 0)[0].square().mean()
            ym = correction(data, minus, topology, 0)[0].square().mean()
            torch.testing.assert_close(w.grad[index], (yp - ym) / (2 * eps), atol=2e-4, rtol=0.15)

    def test_ordered_and_random_match_original_sed13(self):
        data = batch()
        for topology, source in (("ordered", "chain_32"), ("random", "middle_32")):
            result, _ = correction(data, self.w, topology, 0)
            x, y, v, r, post, _ = data
            expected = last(post + r * delta(self.w, x, y, v, source, 0))
            torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_regularizers_are_finite_and_repeatable(self):
        torch.manual_seed(2)
        z = torch.randn(16, 6, 32, requires_grad=True)
        for name in ("none", "norm", "weak", "sac"):
            first = penalty(build_regularizer(name, 1), z)
            second = penalty(build_regularizer(name, 1), z)
            torch.testing.assert_close(first, second)
            self.assertTrue(torch.isfinite(first))
            if name != "none":
                grad = torch.autograd.grad(first, z, retain_graph=True)[0]
                self.assertTrue(torch.isfinite(grad).all())

    def test_historical_shared_reference_cancels_the_current_state(self):
        predicted = torch.tensor([[[0.0], [1.0], [0.0]]])
        target = torch.zeros_like(predicted)
        current_a = torch.zeros_like(predicted)
        current_b = torch.tensor([[[8.0], [-7.0], [3.0]]])

        def historical_loss(current):
            residual = (predicted[:, 1:] - current[:, :-1]) - (target[:, 1:] - current[:, :-1])
            return (predicted - target).square().mean() + 2 * residual.square().mean()

        loss_a = historical_loss(current_a)
        loss_b = historical_loss(current_b)
        expected = (predicted - target).square().mean() + 2 * (predicted[:, 1:] - target[:, 1:]).square().mean()
        torch.testing.assert_close(loss_a, expected)
        torch.testing.assert_close(loss_a, loss_b)
        actual_dynamics = ((predicted[:, 1:] - predicted[:, :-1]) - (target[:, 1:] - target[:, :-1])).square().mean()
        self.assertNotEqual(actual_dynamics.item(), (predicted[:, 1:] - target[:, 1:]).square().mean().item())

    def test_jcube_temporal_difference_uses_consecutive_changes(self):
        predicted = torch.tensor([[[0.0], [1.0], [0.0]]])
        target = torch.zeros_like(predicted)
        regularizer = TemporalDifferenceReg(delta_weight=2.0)
        loss_a = regularizer.compute_loss(torch.zeros_like(predicted), predicted, target)
        loss_b = regularizer.compute_loss(torch.tensor([[[8.0], [-7.0], [3.0]]]), predicted, target)
        torch.testing.assert_close(loss_a, torch.tensor(7.0 / 3.0))
        torch.testing.assert_close(loss_a, loss_b)

    def test_candidate_sequence_change_penalizes_motion(self):
        predicted = torch.tensor([[[0.0], [1.0], [0.0]]], requires_grad=True)
        target = torch.zeros_like(predicted)
        loss = sequence_change_loss(predicted, target, delta_weight=2.0)
        torch.testing.assert_close(loss, torch.tensor(7.0 / 3.0))
        loss.backward()
        self.assertLess(predicted.grad[0, 0, 0].item(), 0.0)
        self.assertLess(predicted.grad[0, 2, 0].item(), 0.0)
        one = sequence_change_loss(predicted[:, :1], target[:, :1])
        torch.testing.assert_close(one, torch.tensor(0.0))
        p0, p1 = torch.tensor([[1.0, 1.0]]), torch.tensor([[2.0, 3.0]])
        t0, t1 = torch.tensor([[1.0, 1.0]]), torch.tensor([[2.0, 2.0]])
        torch.testing.assert_close(normalized_pair_change(p0, p1, t0, t1), torch.tensor([0.125]))

    def test_inference_before_training_leaves_tables_usable(self):
        data = batch()
        for topology in ("ordered", "split", "random"):
            with torch.inference_mode():
                correction(data, self.w, topology, 91)
            w = self.w.clone().requires_grad_()
            result, _ = correction(data, w, topology, 91)
            result.square().mean().backward()
            self.assertTrue(torch.isfinite(w.grad).all())

    def test_arrow_zero_copy_identity_and_ipc(self):
        source = table().slice(1, 2)
        arr = source["h10"].chunk(0)
        view = fixed_size_list_to_torch(arr, allow_chunk_combine=False)
        self.assertEqual(view.data_ptr(), arr.values.buffers()[1].address + 576 * 4)
        expected = predict_arrow(source, self.w, "split", 0)
        self.assertEqual(expected["node_id"].to_pylist(), ["β", "c"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vectors.arrow"
            save_embeddings(expected, path)
            with self.assertRaises(FileExistsError):
                save_embeddings(expected, path)
            reloaded = load_embedding_matrix(path, node_vocab=["c", "β"])
            np.testing.assert_allclose(reloaded, np.asarray(expected["embedding"].to_pylist())[::-1], atol=0, rtol=0)

    def test_arrow_rejects_invalid_and_obeys_chunk_policy(self):
        source = table()
        bad_ids = source.set_column(0, "node_id", pa.array(["a", "a", "c", "d"]))
        with self.assertRaisesRegex(ValueError, "unique"):
            predict_arrow(bad_ids, self.w, "ordered", 0)
        inner_null = pa.array([[None] * 576] * 4, type=pa.list_(pa.float32(), 576))
        with self.assertRaises(ValueError):
            predict_arrow(source.set_column(1, "h10", inner_null), self.w, "ordered", 0)
        wrong_type = pa.array([[1.0] * 576] * 4, type=pa.list_(pa.float64(), 576))
        with self.assertRaisesRegex(ValueError, "float32"):
            predict_arrow(source.set_column(1, "h10", wrong_type), self.w, "ordered", 0)
        nonfinite = np.zeros((4, 576), dtype="float32")
        nonfinite[2, 5] = np.inf
        invalid = pa.FixedSizeListArray.from_arrays(pa.array(nonfinite.ravel()), 576)
        with self.assertRaisesRegex(ValueError, "finite"):
            predict_arrow(source.set_column(1, "h10", invalid), self.w, "ordered", 0)
        duplicate_fields = source.append_column("h10", source["h10"])
        with self.assertRaisesRegex(ValueError, "duplicate Arrow field"):
            predict_arrow(duplicate_fields, self.w, "ordered", 0)
        chunked = pa.concat_tables([source.slice(0, 2), source.slice(2, 2)])
        with self.assertRaisesRegex(ValueError, "single-chunk"):
            predict_arrow(chunked, self.w, "ordered", 0)
        out = predict_arrow(chunked, self.w, "ordered", 0, allow_chunk_combine=True)
        direct = predict_arrow(source, self.w, "ordered", 0)
        np.testing.assert_array_equal(out["embedding"].to_pylist(), direct["embedding"].to_pylist())

    def test_perturbing_later_row_leaves_prefix_unchanged(self):
        data = table()
        original = predict_arrow(data, self.w, "ordered", 0)
        col = np.asarray(data["h20"].to_pylist(), dtype=np.float32)
        col[3] += 100
        altered = data.set_column(2, "h20", pa.FixedSizeListArray.from_arrays(pa.array(col.ravel()), 576))
        later = predict_arrow(altered, self.w, "ordered", 0)
        np.testing.assert_array_equal(original["embedding"].to_pylist()[:3], later["embedding"].to_pylist()[:3])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
