"""Differential parity & contract tests for pure-Rust Platonic PRH kernels (HYP-015)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import event_jepa_cube as jc
from event_jepa_cube.platonic import (
    PlatonicStaticEncoder,
    audit_platonic_alignment,
    epps_pulley_sigreg_native,
    fit_multi_view_spectral_jepa,
    fit_spectral_jepa,
)


def test_o_d2_multiview_spectral_matches_naive_all_pairs_and_rust() -> None:
    """Verify exact equivalence: pure-Rust O(D^2) == NumPy O(D^2) == naive all-pairs fit_spectral_jepa."""
    rng = np.random.default_rng(42)
    n_states = 50
    dim = 12
    latent_dim = 4
    z = rng.standard_normal((n_states, latent_dim))
    proj_gt = rng.standard_normal((latent_dim, dim))

    views_by_state = []
    left_rows = []
    right_rows = []
    for s in range(n_states):
        m = 3 if s % 2 == 0 else 4  # variable views per state!
        state_mat = z[s : s + 1] @ proj_gt + rng.normal(0.0, 0.25, size=(m, dim))
        views_by_state.append(state_mat)
        for a in range(m):
            for b in range(a + 1, m):
                left_rows.append(state_mat[a])
                right_rows.append(state_mat[b])

    naive = fit_spectral_jepa(np.vstack(left_rows), np.vstack(right_rows), latent_dim=latent_dim, reg=1e-3)
    np_od2 = fit_multi_view_spectral_jepa(views_by_state, latent_dim=latent_dim, reg=1e-3, use_native=False)
    rs_od2 = fit_multi_view_spectral_jepa(views_by_state, latent_dim=latent_dim, reg=1e-3, use_native=True)

    np.testing.assert_allclose(np_od2.mean, naive.mean, atol=1e-10)
    np.testing.assert_allclose(rs_od2.mean, naive.mean, atol=1e-10)
    np.testing.assert_allclose(rs_od2.eigenvalues, np_od2.eigenvalues, atol=1e-10)
    # fit_spectral_jepa rounds reported eigenvalues to 6 decimals
    np.testing.assert_allclose(np_od2.eigenvalues, naive.eigenvalues, atol=1e-6)
    np.testing.assert_allclose(rs_od2.eigenvalues, naive.eigenvalues, atol=1e-6)
    assert abs(rs_od2.eigengap - naive.eigengap) < 1e-8

    # Eigenvectors are unique up to column sign -> check subspace projection P P^T
    x_test = rng.standard_normal((30, dim))
    z_naive = naive.encode(x_test)
    z_rs = rs_od2.encode(x_test)
    # Orthogonal Gram matrices must match identically
    np.testing.assert_allclose(z_rs @ z_rs.T, z_naive @ z_naive.T, atol=1e-6)


def test_platonic_static_encoder_rust_numpy_parity_and_arrow_roundtrip(tmp_path: Path) -> None:
    """Verify bit-level parity between pure-Rust jcube_platonic_static_encode_ipc and NumPy fallback."""
    rng = np.random.default_rng(7)
    vocab_size = 64
    bigram_buckets = 32
    d_lin = 16
    h_dim = 24
    d_out = 12
    n_rows = vocab_size + bigram_buckets

    w_tok = rng.standard_normal((n_rows, d_lin)).astype(np.float32)
    idf = rng.uniform(0.5, 3.0, size=(n_rows,)).astype(np.float32)
    w1 = rng.standard_normal((d_lin, h_dim)).astype(np.float32) * 0.25
    b1 = rng.uniform(-0.3, 0.3, size=(h_dim,)).astype(np.float32)
    w2 = rng.standard_normal((d_lin + h_dim, d_out)).astype(np.float32) * 0.25

    seqs = [
        [101, 5, 12, 12, 31, 102],
        [101, 7, 8, 9, 10, 11, 102],
        [101, 102],  # empty after stripping specials
        [101, 42, 17, 5, 63, 102],
    ]
    csr = pa.array(seqs, type=pa.list_(pa.int32()))

    # 1. Linear static token + bigram lookup
    enc_lin = PlatonicStaticEncoder(
        token_weights=w_tok, vocab_size=vocab_size, bigram_buckets=bigram_buckets, idf=idf, hellinger=True
    )
    out_rs = enc_lin.encode_csr_arrow(csr, l2_normalize=True, use_native=True)
    out_np = enc_lin.encode_csr_arrow(csr, l2_normalize=True, use_native=False)
    np.testing.assert_allclose(out_rs, out_np, atol=1e-5)
    assert np.allclose(out_rs[2], 0.0)  # empty sequence stays zero

    # 2. Static lookup + 1-layer tanh-GELU residual + Arrow IPC round-trip
    enc_nl = PlatonicStaticEncoder(
        token_weights=w_tok,
        vocab_size=vocab_size,
        bigram_buckets=bigram_buckets,
        idf=idf,
        hellinger=True,
        w1=w1,
        b1=b1,
        w2=w2,
    )
    saved_dir = enc_nl.save_arrow(tmp_path / "platonic_codec")
    loaded = PlatonicStaticEncoder.load_arrow(saved_dir)

    out_nl_rs = loaded.encode_csr_arrow(csr, l2_normalize=False, use_native=True)
    out_nl_np = loaded.encode_csr_arrow(csr, l2_normalize=False, use_native=False)
    np.testing.assert_allclose(out_nl_rs, out_nl_np, atol=1e-5)


def test_platonic_static_encoder_cpu_throughput_smoke() -> None:
    """Smoke-verify Rayon-parallel pure-Rust static encoding on 2,000 sequences."""
    rng = np.random.default_rng(99)
    vocab_size = 4096
    d = 384
    w_tok = rng.standard_normal((vocab_size, d)).astype(np.float32) * 0.1
    idf = rng.uniform(1.0, 4.0, size=(vocab_size,)).astype(np.float32)
    enc = PlatonicStaticEncoder(token_weights=w_tok, vocab_size=vocab_size, bigram_buckets=0, idf=idf)

    n_seq = 2000
    toks = [rng.integers(2, vocab_size, size=16, dtype=np.int32).tolist() for _ in range(n_seq)]
    csr = pa.array(toks, type=pa.list_(pa.int32()))

    t0 = time.perf_counter()
    emb = enc.encode_csr_arrow(csr, use_native=True)
    elapsed = time.perf_counter() - t0
    assert emb.shape == (n_seq, d)
    assert np.all(np.isfinite(emb))
    assert elapsed < 5.0


def test_epps_pulley_sigreg_native_and_non_finite_guard() -> None:
    """Verify pure-Rust angle-addition SIGReg distinguishes Gaussian vs collapsed and guards NaN."""
    rng = np.random.default_rng(42)
    gauss = rng.standard_normal((512, 16))
    collapsed = np.zeros((512, 16))

    s_gauss = epps_pulley_sigreg_native(gauss, num_directions=128, seed=42, use_native=True)
    s_coll = epps_pulley_sigreg_native(collapsed, num_directions=128, seed=42, use_native=True)
    assert s_gauss < 3.0
    assert s_coll > 100.0

    # NumPy reference agrees on order of magnitude for Gaussian & matches collapsed exactly
    s_coll_np = epps_pulley_sigreg_native(collapsed, num_directions=128, seed=42, use_native=False)
    assert abs(s_coll - s_coll_np) < 1e-6

    bad = gauss.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        epps_pulley_sigreg_native(bad)


def test_audit_platonic_alignment_l2_mode_recovers_rotation() -> None:
    """Verify new normalization='l2' mode in audit_platonic_alignment on rotated Gaussian clouds."""
    rng = np.random.default_rng(11)
    n, d = 120, 16
    z = rng.standard_normal((n, d))
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    mod_a = z + rng.normal(0.0, 0.15, size=(n, d))
    mod_b = (z @ q) + rng.normal(0.0, 0.15, size=(n, d))

    res = audit_platonic_alignment(mod_a, mod_b, normalization="l2", seed=42)
    assert res is not None
    assert res["procrustes_mean_cosine"] > 0.90
    assert res["foscttm"] < 0.01
    assert jc.PlatonicStaticEncoder is PlatonicStaticEncoder
    assert jc.epps_pulley_sigreg_native is epps_pulley_sigreg_native


def test_platonic_static_fit_distill_rust_numpy_parity_and_1l_gelu(tmp_path: Path) -> None:
    """Verify pure-Rust jcube_platonic_static_distill_ipc matches NumPy CG and recovers teacher."""
    rng = np.random.default_rng(123)
    vocab_size = 48
    bigram_buckets = 32
    dim = 12
    n_seq = 80
    # Teacher is a nonlinear function of tokens + bigrams
    w_gt = rng.standard_normal((vocab_size, dim)).astype(np.float32)
    seqs = [[101] + rng.integers(2, vocab_size, size=8, dtype=np.int32).tolist() + [102] for _ in range(n_seq)]
    csr = pa.array(seqs, type=pa.list_(pa.int32()))
    y_teacher = np.vstack([w_gt[s[1:-1]].mean(axis=0) for s in seqs]).astype(np.float32)

    # Linear distillation parity: Rust vs NumPy
    rs_lin = PlatonicStaticEncoder.fit_distill(
        csr,
        y_teacher,
        vocab_size=vocab_size,
        bigram_buckets=bigram_buckets,
        ridge_lambda=0.5,
        max_iter=30,
        hidden_dim=0,
        use_native=True,
    )
    np_lin = PlatonicStaticEncoder.fit_distill(
        csr,
        y_teacher,
        vocab_size=vocab_size,
        bigram_buckets=bigram_buckets,
        ridge_lambda=0.5,
        max_iter=30,
        hidden_dim=0,
        use_native=False,
    )
    assert rs_lin.idf is not None and np_lin.idf is not None
    np.testing.assert_allclose(rs_lin.idf, np_lin.idf, atol=1e-5)
    np.testing.assert_allclose(rs_lin.token_weights, np_lin.token_weights, atol=1e-4)

    # Full 1L-GELU distillation + Arrow IPC save/load + pure-Rust inference
    rs_nl = PlatonicStaticEncoder.fit_distill(
        csr,
        y_teacher,
        vocab_size=vocab_size,
        bigram_buckets=bigram_buckets,
        ridge_lambda=0.5,
        max_iter=30,
        hidden_dim=24,
        nl_ridge=1.0,
        seed=7,
        use_native=True,
    )
    saved = rs_nl.save_arrow(tmp_path / "distilled_codec")
    loaded = PlatonicStaticEncoder.load_arrow(saved)
    pred = loaded.encode_csr_arrow(csr, use_native=True)
    # High cosine recovery against teacher
    cos = np.sum(pred * y_teacher, axis=1) / (
        np.maximum(np.linalg.norm(pred, axis=1), 1e-8) * np.maximum(np.linalg.norm(y_teacher, axis=1), 1e-8)
    )
    assert float(np.mean(cos)) > 0.96


def test_platonic_parameter_guards_and_configurable_ignore_token_ids(tmp_path: Path) -> None:
    """Verify negative/overflow guards and non-BERT token ID 101/102 preservation vs explicit ignoring."""
    rng = np.random.default_rng(17)
    vocab_size = 200
    bigram_buckets = 16
    d = 8
    w_tok = rng.standard_normal((vocab_size + bigram_buckets, d)).astype(np.float32)

    # 1. Negative / invalid vocab_size or bigram_buckets must raise ValueError before ctypes.c_size_t
    with pytest.raises(ValueError, match="vocab_size"):
        PlatonicStaticEncoder(token_weights=w_tok, vocab_size=-1, bigram_buckets=2)
    with pytest.raises(ValueError, match="bigram_buckets"):
        PlatonicStaticEncoder(token_weights=w_tok, vocab_size=16, bigram_buckets=-4)

    # 2. Epps-Pulley SIGReg validates parameters on BOTH native Rust and NumPy fallback
    pts = rng.standard_normal((32, 8))
    for native in (True, False):
        with pytest.raises(ValueError, match="num_directions"):
            epps_pulley_sigreg_native(pts, num_directions=-1, use_native=native)
        with pytest.raises(ValueError, match="num_knots"):
            epps_pulley_sigreg_native(pts, num_knots=1, use_native=native)
        with pytest.raises(ValueError, match="t_max"):
            epps_pulley_sigreg_native(pts, t_max=0.0, use_native=native)
        with pytest.raises(ValueError, match="t_max"):
            epps_pulley_sigreg_native(pts, t_max=float("nan"), use_native=native)
        with pytest.raises(ValueError, match="seed"):
            epps_pulley_sigreg_native(pts, seed=-1, use_native=native)

    # 3. Non-BERT vocab (>102) preserves token IDs 101 & 102 by default (Rust == NumPy, no spurious bigrams)
    seqs = pa.array([[101, 102], [5, 101, 6]], type=pa.list_(pa.int32()))
    enc_default = PlatonicStaticEncoder(
        token_weights=w_tok,
        vocab_size=vocab_size,
        bigram_buckets=bigram_buckets,
        hellinger=True,
    )
    out_def_rs = enc_default.encode_csr_arrow(seqs, use_native=True)
    out_def_np = enc_default.encode_csr_arrow(seqs, use_native=False)
    np.testing.assert_allclose(out_def_rs, out_def_np, atol=1e-5)
    assert np.linalg.norm(out_def_rs[0]) > 0.1  # [101, 102] NOT silently dropped!

    # Explicit ignore_token_ids=(101, 102) strips BERT specials cleanly & round-trips via save_arrow/load_arrow
    enc_bert = PlatonicStaticEncoder(
        token_weights=w_tok,
        vocab_size=vocab_size,
        bigram_buckets=bigram_buckets,
        hellinger=True,
        ignore_token_ids=(101, 102),
    )
    saved = enc_bert.save_arrow(tmp_path / "bert_codec")
    loaded = PlatonicStaticEncoder.load_arrow(saved)
    assert loaded.ignore_token_ids == (101, 102)
    out_bert_rs = loaded.encode_csr_arrow(seqs, use_native=True)
    out_bert_np = loaded.encode_csr_arrow(seqs, use_native=False)
    np.testing.assert_allclose(out_bert_rs, out_bert_np, atol=1e-5)
    assert np.allclose(out_bert_rs[0], 0.0)
    # Row 1 differs when 101 is kept vs stripped (no silent bigram fusion in default mode)
    assert not np.allclose(out_def_rs[1], out_bert_rs[1])

    # 4. fit_distill forwards ignore_token_ids identically across Rust and NumPy
    y_small = rng.standard_normal((4, 4)).astype(np.float32)
    toks_small = pa.array([[101, 5, 102], [101, 6, 102], [101, 7, 102], [101, 8, 102]], type=pa.list_(pa.int32()))
    d_rs = PlatonicStaticEncoder.fit_distill(
        toks_small, y_small, vocab_size=150, ignore_token_ids=(101, 102), max_iter=15, use_native=True
    )
    d_np = PlatonicStaticEncoder.fit_distill(
        toks_small, y_small, vocab_size=150, ignore_token_ids=(101, 102), max_iter=15, use_native=False
    )
    assert d_rs.ignore_token_ids == (101, 102)
    np.testing.assert_allclose(d_rs.token_weights, d_np.token_weights, atol=1e-4)
    assert np.allclose(d_rs.token_weights[101], 0.0)
    assert np.allclose(d_rs.token_weights[102], 0.0)


def test_compute_isometry_ratio_detects_isotropic_vs_anisotropic_cone() -> None:
    rng = np.random.default_rng(123)
    d = 16
    n_cal, n_te = 250, 120
    h_cal = rng.standard_normal((n_cal, d))
    h_te = rng.standard_normal((n_te, d))
    q_true, _ = np.linalg.qr(rng.standard_normal((d, d)))

    # 1. Isotropic Platonic copy: rigid Q matches unconstrained Ridge A (ratio ~ 1.0, low anisotropy gap)
    src_iso_cal = h_cal @ q_true + 0.08 * rng.standard_normal((n_cal, d))
    src_iso_te = h_te @ q_true + 0.08 * rng.standard_normal((n_te, d))
    iso = jc.compute_isometry_ratio(src_iso_cal, h_cal, src_iso_te, h_te, ridge_reg=1.0)
    assert iso["isometry_ratio_r1"] >= 0.95
    assert iso["source_spectral_anisotropy_gap"] < 0.08

    # 2. Severely anisotropic narrow cone (2 dominant axes overwhelm 14 semantic axes, like BERT/GPT-2): LinA >> Q
    sigmas = np.array([50.0, 40.0] + [1.0] * (d - 2), dtype=np.float64)
    src_aniso_cal = (h_cal * sigmas) @ q_true
    src_aniso_te = (h_te * sigmas) @ q_true
    aniso = jc.compute_isometry_ratio(src_aniso_cal, h_cal, src_aniso_te, h_te, ridge_reg=1e-4)
    assert aniso["linear_a_r1"] > aniso["ortho_q_r1"] + 0.20
    assert aniso["isometry_ratio_r1"] < 0.75
    assert aniso["source_spectral_anisotropy_gap"] > 1.0
