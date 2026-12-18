"""Unit tests for leakage-aware chronological hospital probe helpers (TD-009)."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys

import numpy as np
import pytest

from event_jepa_cube.run_probe_hospital import (
    POST_ADMISSION_LEAK_PREDICATES,
    evaluate_admission_probe,
    paired_bootstrap_ci,
    pr_auc_exact,
    roc_auc_exact,
)


def test_exact_ranking_metrics_handle_perfect_inverted_and_tied_scores() -> None:
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert roc_auc_exact(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc_exact(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert roc_auc_exact(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert pr_auc_exact(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert pr_auc_exact(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_ranking_metrics_reject_length_mismatch_and_return_nan_on_nonfinite() -> None:
    y = np.array([0.0, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="equal length"):
        roc_auc_exact(y, np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="equal length"):
        pr_auc_exact(y, np.array([0.1, 0.2, 0.3]))

    # NaN on positive rows MUST return NaN (never silently sort to top as ROC-AUC=1.0).
    assert math.isnan(roc_auc_exact(y, np.array([0.1, 0.2, float("nan"), float("nan")])))
    assert math.isnan(pr_auc_exact(y, np.array([0.1, 0.2, float("nan"), float("nan")])))
    assert math.isnan(roc_auc_exact(y, np.array([0.1, 0.2, float("inf"), float("inf")])))
    assert math.isnan(pr_auc_exact(y, np.array([0.1, 0.2, float("inf"), float("inf")])))
    assert math.isnan(roc_auc_exact(np.array([0.0, float("nan"), 1.0, 1.0]), np.array([0.1, 0.2, 0.8, 0.9])))
    assert math.isnan(pr_auc_exact(np.array([0.0, float("nan"), 1.0, 1.0]), np.array([0.1, 0.2, 0.8, 0.9])))


def test_evaluate_admission_probe_rejects_nonfinite_embeddings() -> None:
    rng = np.random.default_rng(11)
    n = 40
    times = np.arange(n, dtype=np.float64) * 3600.0
    ids = [f"H/ID_{i}" for i in range(n)]
    feats = rng.normal(size=(n, 4))
    feats[5, 2] = float("nan")
    y_cls = (np.arange(n) % 2).astype(np.float64)
    emb_map = {eid: feats[i] for i, eid in enumerate(ids)}

    with pytest.raises(ValueError, match="Non-finite"):
        evaluate_admission_probe(ids, times, y_cls, emb_map, task="classification", backend="linear", n_bootstrap=20)

    feats[5, 2] = float("inf")
    emb_map[ids[5]] = feats[5]
    with pytest.raises(ValueError, match="Non-finite"):
        evaluate_admission_probe(ids, times, y_cls, emb_map, task="classification", backend="linear", n_bootstrap=20)


def test_paired_bootstrap_ci_brackets_positive_improvement() -> None:
    rng = np.random.default_rng(7)
    y = np.concatenate([np.zeros(100), np.ones(100)])
    good = y + rng.normal(0.0, 0.4, size=200)
    weak = rng.normal(0.0, 1.0, size=200)

    ci = paired_bootstrap_ci(y, good, weak, roc_auc_exact, n_bootstrap=400, seed=7)
    assert ci["point"] > 0.3
    assert ci["ci_low"] > 0.2
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]


def test_evaluate_admission_probe_enforces_chronological_split_for_cls_and_reg() -> None:
    rng = np.random.default_rng(42)
    n = 160
    times = np.arange(n, dtype=np.float64) * 3600.0
    ids = [f"HOSP/ID_CD_INTERNACAO_{i}" for i in range(n)]
    feats = rng.normal(size=(n, 6))
    logits = 2.0 * feats[:, 0] - 1.5 * feats[:, 1]
    y_cls = (logits > 0.0).astype(np.float64)
    y_reg = np.clip(np.exp(1.2 + 0.6 * feats[:, 0] + 0.1 * rng.normal(size=n)), 1.0, 120.0)
    emb_map = {eid: feats[i] for i, eid in enumerate(ids)}

    res_cls = evaluate_admission_probe(
        ids, times, y_cls, emb_map, task="classification", backend="linear", n_bootstrap=200, seed=42
    )
    assert res_cls["backend"] == "linear"
    assert res_cls["n_train"] == 128
    assert res_cls["n_test"] == 32
    assert res_cls["split_time"] == pytest.approx(128 * 3600.0)
    assert res_cls["roc_auc"]["point"] > 0.85

    res_reg = evaluate_admission_probe(
        ids, times, y_reg, emb_map, task="regression", backend="linear", n_bootstrap=200, seed=42
    )
    assert res_reg["backend"] == "linear"
    assert res_reg["n_train"] == 128
    assert res_reg["n_test"] == 32
    assert res_reg["extreme_p90_auc"]["point"] > 0.80
    assert "HAS_FINAL_MONITORAMENTO_VIA_agg_tb_capta_internacao_cain" in POST_ADMISSION_LEAK_PREDICATES
    assert "HAS_SAIDA_VIA_agg_tb_capta_internacao_cain" in POST_ADMISSION_LEAK_PREDICATES


def test_evaluate_admission_probe_lightgbm_backend_isolated_subprocess() -> None:
    """Exercise native lgb.Dataset/lgb.train in a subprocess (avoids macOS libomp collision with torch)."""
    if importlib.util.find_spec("lightgbm") is None:
        pytest.skip("optional lightgbm not installed")
    code = (
        "import numpy as np\n"
        "from event_jepa_cube.run_probe_hospital import evaluate_admission_probe\n"
        "rng = np.random.default_rng(42)\n"
        "n = 160\n"
        "times = np.arange(n, dtype=np.float64) * 3600.0\n"
        "ids = [f'H/ID_CD_INTERNACAO_{i}' for i in range(n)]\n"
        "feats = rng.normal(size=(n, 6))\n"
        "y_cls = (2.0 * feats[:, 0] - 1.5 * feats[:, 1] > 0.0).astype(np.float64)\n"
        "y_reg = np.clip(np.exp(1.2 + 0.6 * feats[:, 0] + 0.1 * rng.normal(size=n)), 1.0, 120.0)\n"
        "emb = {eid: feats[i] for i, eid in enumerate(ids)}\n"
        "rc = evaluate_admission_probe(\n"
        "    ids, times, y_cls, emb, task='classification', backend='lightgbm', n_bootstrap=50\n"
        ")\n"
        "rr = evaluate_admission_probe(\n"
        "    ids, times, y_reg, emb, task='regression', backend='lightgbm', n_bootstrap=50\n"
        ")\n"
        "assert rc['backend'] == 'lightgbm' and rc['roc_auc']['point'] > 0.80\n"
        "assert rr['backend'] == 'lightgbm' and rr['extreme_p90_auc']['point'] > 0.80\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=60)
    assert proc.returncode == 0, f"LightGBM probe subprocess failed:\n{proc.stdout}\n{proc.stderr}"
