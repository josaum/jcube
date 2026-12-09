"""Tests for the multi-view JCube JEPA hospital benchmark."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from event_jepa_cube.regularizers import WeakSIGReg, effective_rank  # noqa: E402
from examples.platonic_hospital_jepa import (  # noqa: E402
    VIEW_A_SOURCES,
    DualViewAdmission,
    TemporalJEPAEncoder,
    _encode_sequence,
    build_pairs,
    build_view_vocabulary,
    encode_sequences,
    fit_logistic_head,
    retrieval_metrics,
    roc_auc,
    split_four_way,
    train_temporal_jepa,
)
from examples.platonic_views import _ridge_head, fit_rotation  # noqa: E402


def _synthetic_dual_admissions(n_days: int = 60) -> list[DualViewAdmission]:
    start = date(2024, 1, 1)
    rows: list[DualViewAdmission] = []
    for day_idx in range(n_days):
        day = start + timedelta(days=day_idx)
        for copy in range(2):
            rem = float(2 + ((day_idx + copy) % 10))
            va = [(1.0, "evolution:1"), (4.0, "bed:10"), (12.0, "intervention:2")]
            vb = [(2.0, "exam:100"), (8.0, "procedure:200"), (18.0, "device:3")]
            rows.append(DualViewAdmission(day, rem, va, vb))
    return rows


def test_split_four_way_enforces_embargo_and_day_ties() -> None:
    admissions = _synthetic_dual_admissions(80)
    split = split_four_way(admissions, embargo_days=3)
    embargo = timedelta(days=3)

    assert split.encoder and split.alignment and split.probe and split.test
    assert split.encoder[-1].day + embargo < split.alignment[0].day
    assert split.alignment[-1].day + embargo < split.probe[0].day
    assert split.probe[-1].day + embargo < split.test[0].day

    # Identical calendar days must never straddle adjacent splits.
    assert not ({r.day for r in split.encoder} & {r.day for r in split.alignment})
    assert not ({r.day for r in split.alignment} & {r.day for r in split.probe})
    assert not ({r.day for r in split.probe} & {r.day for r in split.test})


def test_build_pairs_policies_preserve_invariants() -> None:
    seqs = [
        [(1.0, "evolution:1"), (3.0, "bed:2"), (6.0, "evolution:3"), (10.0, "intervention:4")],
        [(0.5, "evolution:5"), (2.0, "bed:6"), (5.0, "evolution:7"), (8.0, "bed:8")],
        [(2.0, "evolution:1"), (4.0, "bed:2"), (7.0, "evolution:9"), (9.0, "bed:10")],
    ]
    vocab = build_view_vocabulary(seqs, VIEW_A_SOURCES)

    # matched_admission: split distinct timestamps into strictly earlier vs later halves
    left_m, right_m = build_pairs(seqs, vocab, "matched_admission", np.random.default_rng(42))
    assert left_m[0][0] == [vocab["evolution:1"], vocab["bed:2"]]
    assert right_m[0][0] == [vocab["evolution:3"], vocab["intervention:4"]]
    # Relative deltas reset at the start of the right half (no admission-clock leakage)
    assert right_m[0][1][0] == pytest.approx(0.0)

    # same_observation: always retains >= 1 token per side
    left_s, right_s = build_pairs(seqs, vocab, "same_observation", np.random.default_rng(42), drop_rate=0.99)
    assert all(len(ids) >= 1 for ids, _ in left_s)
    assert all(len(ids) >= 1 for ids, _ in right_s)

    # shuffled_admission: derangement pairs no sequence with its own right half
    distinct_seqs = [
        [(1.0, "evolution:1"), (2.0, "evolution:2")],
        [(1.0, "evolution:3"), (2.0, "evolution:4")],
        [(1.0, "evolution:5"), (2.0, "evolution:6")],
        [(1.0, "evolution:7"), (2.0, "evolution:8")],
    ]
    distinct_vocab = build_view_vocabulary(distinct_seqs, VIEW_A_SOURCES)
    left_sh, right_sh = build_pairs(distinct_seqs, distinct_vocab, "shuffled_admission", np.random.default_rng(42))
    _, right_own = build_pairs(distinct_seqs, distinct_vocab, "matched_admission", np.random.default_rng(42))
    for i in range(len(distinct_seqs)):
        assert left_sh[i][0] != right_sh[i][0]
        assert right_sh[i][0] != right_own[i][0]


def test_roc_auc_exact_cases() -> None:
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    # 1 positive above 1 negative, 1 tied with 1 negative => (1 + 0.5)/2 = 0.75... wait:
    # Pairs: (pos1=0.3 vs neg1=0.1 -> 1), (pos1=0.3 vs neg2=0.3 -> 0.5),
    # (pos2=0.8 vs neg1=0.1 -> 1), (pos2=0.8 vs neg2=0.3 -> 1) => 3.5 / 4 = 0.875
    assert roc_auc(np.array([0, 1, 0, 1]), np.array([0.1, 0.3, 0.3, 0.8])) == pytest.approx(0.875)


def test_temporal_jepa_end_to_end_smoke_and_determinism() -> None:
    rng = np.random.default_rng(7)
    va_seqs = []
    vb_seqs = []
    labels = []
    for i in range(80):
        high = i % 2 == 0
        t2 = 2.0 + float(i % 7)
        t3 = t2 + 2.0 + float((i * 3) % 5)
        code_suffix = str(i % 10)
        if high:
            va_seqs.append([(1.0, f"evolution:HI_{code_suffix}"), (t2, f"bed:ICU_{i % 4}"), (t3, "intervention:INT")])
            vb_seqs.append([(1.5, f"exam:STAT_{code_suffix}"), (t2, f"procedure:PROC_{i % 4}"), (t3, "device:VENT")])
            labels.append(12.0 + float(rng.normal(0.0, 0.2)))
        else:
            va_seqs.append([(1.0, f"evolution:LO_{code_suffix}"), (t2, f"bed:WARD_{i % 4}"), (t3, "intervention:OBS")])
            vb_seqs.append([(1.5, f"exam:BASE_{code_suffix}"), (t2, f"procedure:NONE_{i % 4}"), (t3, "device:NONE")])
            labels.append(2.0 + float(rng.normal(0.0, 0.2)))

    vocab_a = build_view_vocabulary(va_seqs, VIEW_A_SOURCES)
    vocab_b = build_view_vocabulary(
        vb_seqs,
        (("exam", "", "", "", "", ""), ("procedure", "", "", "", "", ""), ("device", "", "", "", "", "")),
    )

    enc_a1, stats_a1 = train_temporal_jepa(va_seqs[:60], vocab_a, "matched_admission", seed=42, epochs=8, batch_size=16)
    enc_a2, stats_a2 = train_temporal_jepa(va_seqs[:60], vocab_a, "matched_admission", seed=42, epochs=8, batch_size=16)
    enc_b, stats_b = train_temporal_jepa(vb_seqs[:60], vocab_b, "matched_admission", seed=43, epochs=8, batch_size=16)

    assert isinstance(enc_a1, TemporalJEPAEncoder)
    assert np.isfinite(stats_a1["final_loss"]) and np.isfinite(stats_b["final_loss"])
    assert stats_a1 == pytest.approx(stats_a2)

    za1 = encode_sequences(enc_a1, va_seqs, vocab_a)
    za2 = encode_sequences(enc_a2, va_seqs, vocab_a)
    zb = encode_sequences(enc_b, vb_seqs, vocab_b)
    np.testing.assert_allclose(za1, za2)

    rank_a = float(effective_rank(torch.from_numpy(za1[60:])))
    rank_b = float(effective_rank(torch.from_numpy(zb[60:])))
    assert rank_a > 1.5 and rank_b > 1.5

    # Verify WeakSIGReg loss is finite on encoded representations
    assert torch.isfinite(WeakSIGReg(sketch_dim=16).compute_loss(torch.from_numpy(za1).float())).item()

    mu_a = za1[:60].mean(axis=0, keepdims=True)
    mu_b = zb[:60].mean(axis=0, keepdims=True)
    za_c = za1 - mu_a
    zb_c = zb - mu_b
    rot = fit_rotation(zb_c[40:60], za_c[40:60])
    aligned_b = zb_c[60:] @ rot
    ret = retrieval_metrics(aligned_b, za_c[60:])
    assert ret["b_to_a_mrr"] >= ret["chance_mrr"]

    y_arr = np.array(labels, dtype=np.float64)
    w_los, b_los = _ridge_head(za_c[40:60], np.log1p(y_arr[40:60]))
    preds_los = np.expm1(np.clip(aligned_b @ w_los + b_los, 0.0, 20.0))
    assert np.isfinite(preds_los).all()

    y_bin = (y_arr >= 7.0).astype(np.int64)
    w_auc, b_auc = fit_logistic_head(za_c[40:60], y_bin[40:60])
    auc = roc_auc(y_bin[60:], aligned_b @ w_auc + b_auc)
    assert 0.0 <= auc <= 1.0
    assert _encode_sequence([(1.0, "evolution:UNSEEN")], vocab_a)[0] == [vocab_a["evolution:<rare>"]]
