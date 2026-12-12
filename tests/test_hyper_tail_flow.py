"""Mathematical, causality, and transfer verification tests for HyperTailFlow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from event_jepa_cube.reference_hyper_tail_flow import (  # noqa: E402
    HyperTailFlow,
    HyperTailFlowConfig,
    _HyperRQSCouplingLayer,
)
from event_jepa_cube.tail_flow import (  # noqa: E402
    GPDMarginalPIT,
    _student_t_log_const,
    _StudentTMixtureBase,
)
from examples.platonic_hospital_jepa import roc_auc  # noqa: E402


def test_variable_dim_exact_invertibility_and_autograd_jacobian() -> None:
    torch.manual_seed(17)
    cfg = HyperTailFlowConfig(
        text_dim=0,
        col_dim=16,
        hidden_dim=32,
        num_blocks=2,
        lora_rank=4,
        num_reflections=3,
        num_bins=6,
        enable_temporal=False,
        seed=17,
    )
    model = HyperTailFlow(cfg).double()
    # Perturb zero-init spline projection so splines bend strictly away from identity
    with torch.no_grad():
        for cpl in model.couplings:
            assert isinstance(cpl, _HyperRQSCouplingLayer)
            cpl.to_spline.weight.add_(0.08 * torch.randn_like(cpl.to_spline.weight))
            cpl.to_spline.bias.add_(0.05 * torch.randn_like(cpl.to_spline.bias))

    rng = np.random.default_rng(17)
    for d in (4, 7, 13):
        x_sup = rng.standard_t(df=4.0, size=(80, d))
        _, cards_np, lf_np = model.card_extractor.extract(x_sup)
        col_emb, dws, hvs = model.hypernet(
            torch.tensor(cards_np, dtype=torch.float64),
            torch.tensor(lf_np, dtype=torch.float64),
        )
        z = torch.cat((torch.randn(10, d, dtype=torch.float64), torch.full((2, d), 6.5, dtype=torch.float64)), dim=0)
        u, ld_f = model.flow_forward(z, col_emb, dws, hvs)
        z_rec, ld_i = model.flow_inverse(u, col_emb, dws, hvs)
        assert torch.allclose(z_rec, z, atol=1e-6, rtol=1e-5), f"D={d} inverse drift"
        assert torch.allclose(ld_f + ld_i, torch.zeros_like(ld_f), atol=1e-6)

        for row in range(3):
            z_row = z[row].clone().requires_grad_(True)
            jac = torch.autograd.functional.jacobian(
                lambda v, _ce=col_emb, _dw=dws, _hv=hvs: model.flow_forward(v.unsqueeze(0), _ce, _dw, _hv)[0].squeeze(
                    0
                ),
                z_row,
            )
            sign, abs_logdet = torch.linalg.slogdet(jac)
            assert sign.item() != 0.0
            _, ld_row = model.flow_forward(z_row.unsqueeze(0), col_emb, dws, hvs)
            assert torch.allclose(abs_logdet, ld_row.squeeze(0), atol=1e-5)


def test_zero_shot_compiled_importance_sampling_normalization() -> None:
    torch.manual_seed(29)
    rng = np.random.default_rng(29)
    cfg = HyperTailFlowConfig(
        col_dim=16, hidden_dim=32, num_blocks=2, num_reflections=3, enable_temporal=False, seed=29
    )
    model = HyperTailFlow(cfg)
    with torch.no_grad():
        for cpl in model.couplings:
            assert isinstance(cpl, _HyperRQSCouplingLayer)
            cpl.to_spline.weight.add_(0.05 * torch.randn_like(cpl.to_spline.weight))

    x_sup = rng.standard_t(df=4.0, size=(120, 5))
    compiled = model.compile_table(x_sup, adapt_steps=0)

    q_base = _StudentTMixtureBase(dim=5, num_classes=0, num_components=1, base_mode="student_t", init_df=3.0)
    with torch.no_grad():
        q_base.means.zero_()
        q_base.raw_diag.fill_(np.log(np.exp(0.65) - 1.0))
        q_base.raw_tril.zero_()
        q_base.raw_df.fill_(np.log(np.exp(3.0 - 2.05) - 1.0))

    n_is = 20000
    x_prop = q_base.sample(1, n_is, torch.device("cpu"), torch.float32).squeeze(0)
    log_q = q_base.log_prob(x_prop).detach().numpy()
    log_p = model.predict_all(compiled, x_prop.numpy()).log_prob.numpy()
    w = np.exp(np.clip(log_p - log_q, -50.0, 20.0))
    z_hat = float(np.mean(w))
    assert 0.85 <= z_hat <= 1.15, f"Compiled importance sampling Z={z_hat:.4f}"


def test_meta_fit_zero_shot_and_few_shot_transfer_and_save_load(tmp_path: Path) -> None:
    cfg = HyperTailFlowConfig(
        col_dim=24,
        hidden_dim=48,
        num_blocks=3,
        lora_rank=6,
        num_reflections=4,
        enable_temporal=False,
        seed=55,
    )
    model = HyperTailFlow(cfg).meta_fit(synthetic_steps=90, dim_range=(4, 10), n_sup=120, n_qry=96, seed=55)

    # Unseen 6-D non-linear XOR classification + correlation-broken AD task
    rng = np.random.default_rng(777)

    def make_task(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, 2, size=n, dtype=np.int64)
        quad = rng.choice([-1.0, 1.0], size=n)
        x = rng.standard_t(df=4.0, size=(n, 6)) * 0.45
        x[:, 0] += 1.5 * quad
        x[:, 1] += 1.5 * np.where(y == 1, -quad, quad)
        x[:, 2] += 0.6 * x[:, 0] * x[:, 1]
        return x, y

    x_sup, y_sup = make_task(300)
    x_te, y_te = make_task(300)
    x_anom = rng.uniform(-5.0, 5.0, size=(80, 6))
    x_anom[:, :2] *= 0.2
    x_anom[:, 3:] *= 3.0

    comp_zs = model.compile_table(x_sup, y_sup, adapt_steps=0)
    out_zs = model.predict_all(comp_zs, np.vstack((x_te, x_anom)))
    assert out_zs.class_probs is not None
    auc_zs = roc_auc(y_te.astype(np.float64), out_zs.class_probs[: len(x_te), 1].numpy())
    ad_y = np.concatenate((np.zeros(len(x_te)), np.ones(len(x_anom))))
    ad_zs = roc_auc(ad_y, out_zs.anomaly_score.numpy())
    assert auc_zs > 0.72, f"Zero-shot AUC unexpectedly low: {auc_zs:.4f}"
    assert ad_zs > 0.85, f"Zero-shot AD AUC unexpectedly low: {ad_zs:.4f}"

    comp_fs = model.compile_table(x_sup, y_sup, adapt_steps=15)
    out_fs = model.predict_all(comp_fs, x_te)
    assert out_fs.class_probs is not None
    auc_fs = roc_auc(y_te.astype(np.float64), out_fs.class_probs[:, 1].numpy())
    assert auc_fs > 0.82, f"Few-shot AUC unexpectedly low: {auc_fs:.4f}"

    # Verify exact invertibility & autograd Jacobian parity on adapted flow (with delta_spline_ws/bs)
    comp_inv = model.compile_table(x_sup, y_sup, adapt_steps=5, seed=77)
    assert comp_inv.delta_spline_ws is not None and comp_inv.delta_spline_bs is not None
    z_chk = torch.randn(6, 6, dtype=torch.float32)
    with torch.no_grad():
        u_chk, ld_f = model.flow_forward(
            z_chk,
            comp_inv.col_emb,
            comp_inv.delta_ws,
            comp_inv.householder_vs,
            delta_spline_ws=comp_inv.delta_spline_ws,
            delta_spline_bs=comp_inv.delta_spline_bs,
            adapt_shift=comp_inv.adapt_shift,
            adapt_log_scale=comp_inv.adapt_log_scale,
        )
        z_rec, ld_i = model.flow_inverse(
            u_chk,
            comp_inv.col_emb,
            comp_inv.delta_ws,
            comp_inv.householder_vs,
            delta_spline_ws=comp_inv.delta_spline_ws,
            delta_spline_bs=comp_inv.delta_spline_bs,
            adapt_shift=comp_inv.adapt_shift,
            adapt_log_scale=comp_inv.adapt_log_scale,
        )
    assert torch.max(torch.abs(z_chk - z_rec)).item() < 1e-4
    assert torch.max(torch.abs(ld_f + ld_i)).item() < 1e-4
    for row in range(2):
        z_r = z_chk[row].clone().requires_grad_(True)
        jac = torch.autograd.functional.jacobian(
            lambda v, _c=comp_inv: model.flow_forward(
                v.unsqueeze(0),
                _c.col_emb,
                _c.delta_ws,
                _c.householder_vs,
                delta_spline_ws=_c.delta_spline_ws,
                delta_spline_bs=_c.delta_spline_bs,
                adapt_shift=_c.adapt_shift,
                adapt_log_scale=_c.adapt_log_scale,
            )[0].squeeze(0),
            z_r,
        )
        _, abs_ld = torch.linalg.slogdet(jac)
        _, ld_r = model.flow_forward(
            z_r.unsqueeze(0),
            comp_inv.col_emb,
            comp_inv.delta_ws,
            comp_inv.householder_vs,
            delta_spline_ws=comp_inv.delta_spline_ws,
            delta_spline_bs=comp_inv.delta_spline_bs,
            adapt_shift=comp_inv.adapt_shift,
            adapt_log_scale=comp_inv.adapt_log_scale,
        )
        assert abs(float(abs_ld.item() - ld_r.squeeze(0).item())) < 1e-3

    ckpt = tmp_path / "hyper_tail_flow.pt"
    model.save(ckpt)
    loaded = HyperTailFlow.load(ckpt)
    comp_l = loaded.compile_table(x_sup, y_sup, adapt_steps=0)
    out_l = loaded.predict_all(comp_l, x_te[:20])
    assert np.allclose(out_zs.log_prob[:20].numpy(), out_l.log_prob.numpy(), atol=1e-4)


def test_irregular_fast_weight_causality_and_conditional_normalization() -> None:
    torch.manual_seed(99)
    rng = np.random.default_rng(99)
    cfg = HyperTailFlowConfig(
        col_dim=16,
        hidden_dim=32,
        num_blocks=2,
        num_reflections=2,
        enable_temporal=True,
        seed=99,
    )
    model = HyperTailFlow(cfg)
    assert model.temporal_ctx is not None

    d = 4
    t_len = 8
    x_seq = rng.standard_t(df=4.0, size=(6, t_len, d))
    pit = GPDMarginalPIT(mode="gpd_pit", pit_df=8.0).fit(x_seq.reshape(-1, d))
    z_np, ld_np = pit.forward_np(x_seq)
    _, cards_np, lf_np = model.card_extractor.extract(x_seq.reshape(-1, d), pit=pit)

    col_emb, dws, hvs = model.hypernet(
        torch.tensor(cards_np, dtype=torch.float32),
        torch.tensor(lf_np, dtype=torch.float32),
    )
    z_t = torch.tensor(z_np, dtype=torch.float32)
    dts_t = torch.tensor(rng.uniform(0.1, 12.0, size=(6, t_len)), dtype=torch.float32)
    mask_t = torch.ones((6, t_len), dtype=torch.bool)

    with torch.no_grad():
        dmu1, ls1, ctx1 = model.temporal_ctx(z_t, dts_t, mask_t, col_emb)
        z_pert = z_t.clone()
        z_pert[:, 4:, :] += 25.0
        dts_pert = dts_t.clone()
        dts_pert[:, 4:] += 100.0
        dmu2, ls2, ctx2 = model.temporal_ctx(z_pert, dts_pert, mask_t, col_emb)

    # Zero lookahead: steps 0..4 (note step 4 sees state from < 4 only) are strictly invariant to perturbations at >= 4
    assert torch.allclose(dmu1[:, :5, :], dmu2[:, :5, :], atol=0.0)
    assert torch.allclose(ls1[:, :5, :], ls2[:, :5, :], atol=0.0)
    assert torch.allclose(ctx1[:, :5, :], ctx2[:, :5, :], atol=0.0)

    # Conditional importance sampling normalization at t=5: int p(x_5 | X_{<5}, dt_{<5}) dx_5 == 1.0
    n_is = 16000
    t_eval = 5
    q_base = _StudentTMixtureBase(dim=d, num_classes=0, num_components=1, base_mode="student_t", init_df=3.0)
    with torch.no_grad():
        q_base.means.zero_()
        q_base.raw_diag.fill_(np.log(np.exp(0.65) - 1.0))
        q_base.raw_tril.zero_()
        q_base.raw_df.fill_(np.log(np.exp(3.0 - 2.05) - 1.0))

    x_prop = q_base.sample(1, n_is, torch.device("cpu"), torch.float32).squeeze(0)
    log_q = q_base.log_prob(x_prop).detach().numpy()
    z_prop, ld_prop_dim = pit.forward_np(x_prop.numpy())
    z_prop_t = torch.tensor(z_prop, dtype=torch.float32)
    ld_prop_t = torch.tensor(ld_prop_dim.sum(axis=-1), dtype=torch.float32)

    dmu_t = dmu1[:1, t_eval, :]
    ls_t = ls1[:1, t_eval, :]
    ctx_t = ctx1[:1, t_eval, :].expand(n_is, -1)
    with torch.no_grad():
        eps = (z_prop_t - dmu_t) * torch.exp(-ls_t)
        u_p, ld_f = model.flow_forward(eps, col_emb, dws, hvs, context=ctx_t)
        log_c = _student_t_log_const(cfg.pit_df)
        lp_u = (log_c - 0.5 * (cfg.pit_df + 1.0) * torch.log1p((u_p * u_p) / cfg.pit_df)).sum(dim=-1)
        log_p_cond = (lp_u + ld_f - ls_t.sum(dim=-1) + ld_prop_t).numpy()

    z_cond = float(np.mean(np.exp(np.clip(log_p_cond - log_q, -50.0, 20.0))))
    assert 0.85 <= z_cond <= 1.15, f"Irregular conditional IS Z={z_cond:.4f}"
