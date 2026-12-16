"""Verify sample isolation, latent loss ingredients and the prior Arrow contract."""

import unittest

import numpy as np
import pyarrow.parquet as pq
import torch
from capture import documents
from sed11.common import ROOT, SOURCE, digest, load
from sed13.capture import excluded

from data import S, get_covariance


class MixedChecks(unittest.TestCase):
    def test_heading_detection_ignores_nested_headings_and_equations(self):
        rows = [
            "",
            " = Alpha = \n",
            "",
            "body",
            "",
            " = = Part = = \n",
            "",
            "equation",
            " = 1 m / s = \n",
            "continuation",
            "",
            " = Beta = \n",
            "",
            "text",
        ]
        self.assertEqual(documents(rows), [(1, 11, "alpha"), (11, 14, "beta")])

    def test_sample_counts_and_disjoint_recognized_titles(self):
        groups = load(S / "samples.json")
        for group, count in (("wiki_fit", 256), ("wiki_dev", 64), ("wiki_test", 96), ("chat_F", 192)):
            self.assertEqual(len(groups[group]), count)
        wiki = [groups[k] for k in ("wiki_fit", "wiki_dev", "wiki_test")]
        titles = [r["title"] for group in wiki for r in group]
        self.assertEqual(len(titles), len(set(titles)))
        intervals = sorted((r["row"], r["end"]) for group in wiki for r in group)
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:], strict=False)))
        self.assertTrue(all(len(r["tokens"]) == 96 for group in wiki for r in group))
        prior = load(ROOT / "scratch/sed5/windows.json")
        old_titles = {title for values in prior.values() for title, _ in values}
        for partition in ("validation", "test"):
            texts = pq.read_table(SOURCE / f"{partition}.parquet", columns=["text"]).column(0).to_pylist()
            old_titles.update(title for _, _, title in documents(texts))
        self.assertTrue(set(titles).isdisjoint(old_titles))
        self.assertTrue(all(digest(r["title"].encode()) == r["id"] for group in wiki for r in group))

    def test_chat_exact_deduplication_and_token_boundaries(self):
        requests, prefixes, answers = excluded()
        for name in ("scratch/sed13/D.json", "scratch/sed14/E.json"):
            for row in load(ROOT / name):
                requests.add(row[0])
                prefixes.add(row[4])
                answers.add(row[5])
        rows = load(S / "samples.json")["chat_F"]
        for row in rows:
            self.assertNotIn(row["id"], requests)
            self.assertNotIn(row["prefix"], prefixes)
            self.assertNotIn(row["answer"], answers)
            tokens = row["tokens"]
            self.assertTrue(17 <= len(tokens) - 48 <= 128)
            self.assertEqual(digest(np.asarray(tokens[:-48], "<i4").tobytes()), row["prefix"])
            self.assertEqual(digest(np.asarray(tokens[-48:], "<i4").tobytes()), row["answer"])
            requests.add(row["id"])
            prefixes.add(row["prefix"])
            answers.add(row["answer"])

    def test_covariance_objective_is_nonnegative(self):
        generator = torch.Generator().manual_seed(51)
        residual = torch.randn(16, 576, generator=generator)
        matrix = torch.linalg.qr(torch.randn(576, 32, generator=generator)).Q
        eigenweights = torch.linspace(0.1, 2, 32)
        term = ((residual @ matrix).square() * eigenweights).sum(-1)
        self.assertTrue(torch.isfinite(term).all())
        self.assertTrue((term >= 0).all())
        self.assertEqual(float(((torch.zeros_like(residual) @ matrix).square() * eigenweights).sum()), 0.0)

    def test_captured_training_covariance_is_orthonormal(self):
        directions, weights = get_covariance()
        self.assertEqual(directions.shape, (576, 32))
        torch.testing.assert_close(directions.T @ directions, torch.eye(32), atol=2e-6, rtol=2e-6)
        self.assertTrue((weights > 0).all())
        torch.testing.assert_close(weights.sum(), torch.tensor(32.0), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
