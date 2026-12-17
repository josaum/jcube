"""Unified 4-Pillar SOTA Benchmark for TailFlow vs Domain Specialists.

Evaluates a single generic algorithm (``TailFlow``) across four pillars on cached/public datasets:
  1. Multidimensional Density Estimation (Test NLL on UCI MAGIC, Wine White, WDBC, Banknote)
  2. Tabular Classification (ROC-AUC, Accuracy, ECE, Test NLL vs LightGBM, LogReg, MLP)
  3. Multivariate Time-Series Forecasting (ETTh1, ETTh2 at H=24, H=96: MSE, MAE, CRPS, Pinball, NLL)
  4. Multivariate Anomaly Detection:
       - ADBench Classical 5-dataset suite (ROC-AUC, PR-AUC vs ECOD, COPOD, k-NN, GMM, PCA-EVT)
       - SMD 38D Strict Non-Point-Adjusted Streaming AD (all 6 cached machines)

Usage:
    .venv/bin/python examples/unified_sota_benchmark.py
    .venv/bin/python examples/unified_sota_benchmark.py --quick
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy import optimize as sp_optimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from event_jepa_cube.tail_analytics import StreamingEVTDetector, evt_calibrate_scores  # noqa: E402
from event_jepa_cube.tail_flow import GPDMarginalPIT, TailFlow, TailFlowConfig  # noqa: E402
from examples.platonic_hospital_jepa import roc_auc  # noqa: E402

DATA_DIR = ROOT / "data" / "public_benchmarks"
OUT_JSON = ROOT / "docs" / "benchmarks" / "unified-sota-benchmark.json"

FloatArray = NDArray[np.float64]

UCI_URLS = {
    "magic": "https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data",
    "wine_white": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv",
    "wdbc": "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data",
    "banknote": "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt",
}

ETT_URLS = {
    "ETTh1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
    "ETTh2": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv",
}

ADBENCH_URLS = {
    "thyroid": "https://github.com/Minqi824/ADBench/raw/main/adbench/datasets/Classical/38_thyroid.npz",
    "cardio": "https://github.com/Minqi824/ADBench/raw/main/adbench/datasets/Classical/6_cardio.npz",
    "shuttle": "https://github.com/Minqi824/ADBench/raw/main/adbench/datasets/Classical/32_shuttle.npz",
    "satimage-2": "https://github.com/Minqi824/ADBench/raw/main/adbench/datasets/Classical/31_satimage-2.npz",
    "mammography": "https://github.com/Minqi824/ADBench/raw/main/adbench/datasets/Classical/23_mammography.npz",
}

SMD_MACHINES = [
    "machine-1-1",
    "machine-1-2",
    "machine-2-1",
    "machine-2-2",
    "machine-3-1",
    "machine-3-2",
]


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "jcube-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        dest.write_bytes(resp.read())
    return dest


def pr_auc(y_true: FloatArray, y_score: FloatArray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y > 0.5))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order] > 0.5
    tp = np.cumsum(y_sorted, dtype=np.float64)
    ranks = np.arange(1, y_sorted.size + 1, dtype=np.float64)
    prec = tp / ranks
    return float(np.sum(prec[y_sorted]) / float(n_pos))


def expected_calibration_error(y_true: FloatArray, probs: FloatArray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y.size)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def best_f1_score(y_true: FloatArray, y_score: FloatArray) -> float:
    y = np.asarray(y_true, dtype=np.float64) > 0.5
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    tp = np.cumsum(y[order], dtype=np.float64)
    fp = np.cumsum(~y[order], dtype=np.float64)
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / float(n_pos)
    f1 = (2.0 * prec * rec) / np.maximum(prec + rec, 1e-12)
    return float(np.max(f1))


def crps_empirical(samples: FloatArray, target: FloatArray) -> float:
    """Compute exact empirical CRPS = E|X-y| - 0.5 E|X-X'| from sample axis 0."""
    s_flat = samples.reshape(samples.shape[0], -1)
    y_flat = target.reshape(-1)
    term1 = np.mean(np.abs(s_flat - y_flat[None, :]), axis=0)
    s_sorted = np.sort(s_flat, axis=0)
    m = s_sorted.shape[0]
    w = (2.0 * np.arange(m, dtype=np.float64) - float(m) + 1.0)[:, None]
    half_exx = np.sum(w * s_sorted, axis=0) / float(m * m)
    return float(np.mean(term1 - half_exx))


def pinball_loss(y_true: FloatArray, q_pred: FloatArray, q: float) -> float:
    err = y_true - q_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def stratified_split(
    x: FloatArray,
    y: FloatArray,
    *,
    train_frac: float = 0.70,
    seed: int = 42,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    rng = np.random.default_rng(seed)
    tr_idx_list: list[NDArray[np.int64]] = []
    te_idx_list: list[NDArray[np.int64]] = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_tr = max(1, int(round(len(idx) * train_frac)))
        tr_idx_list.append(idx[:n_tr])
        te_idx_list.append(idx[n_tr:])
    tr_idx = np.concatenate(tr_idx_list)
    te_idx = np.concatenate(te_idx_list)
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)
    return x[tr_idx], y[tr_idx], x[te_idx], y[te_idx]


def load_uci_dataset(name: str) -> tuple[FloatArray, FloatArray]:
    cache_dir = DATA_DIR / "uci"
    if name == "magic":
        p = _download(UCI_URLS[name], cache_dir / "magic04.data")
        rows = [line.strip().split(",") for line in p.read_text().splitlines() if line.strip()]
        x = np.array([[float(v) for v in r[:-1]] for r in rows], dtype=np.float64)
        y = np.array([1 if r[-1] == "g" else 0 for r in rows], dtype=np.int64)
        return x, y
    if name == "wine_white":
        p = _download(UCI_URLS[name], cache_dir / "winequality-white.csv")
        lines = [line.strip().split(";") for line in p.read_text().splitlines()[1:] if line.strip()]
        arr = np.array([[float(v) for v in r] for r in lines], dtype=np.float64)
        return arr[:, :-1], (arr[:, -1] >= 7.0).astype(np.int64)
    if name == "wdbc":
        p = _download(UCI_URLS[name], cache_dir / "wdbc.data")
        rows = [line.strip().split(",") for line in p.read_text().splitlines() if line.strip()]
        x = np.array([[float(v) for v in r[2:]] for r in rows], dtype=np.float64)
        y = np.array([1 if r[1] == "M" else 0 for r in rows], dtype=np.int64)
        return x, y
    if name == "banknote":
        p = _download(UCI_URLS[name], cache_dir / "banknote.txt")
        arr = np.loadtxt(p, delimiter=",", dtype=np.float64)
        return arr[:, :-1], arr[:, -1].astype(np.int64)
    raise ValueError(f"Unknown UCI dataset {name}")


def load_ett_dataset(name: str) -> FloatArray:
    p = _download(ETT_URLS[name], DATA_DIR / "ett" / f"{name}.csv")
    lines = p.read_text().splitlines()[1:]
    arr = np.array([[float(v) for v in line.split(",")[1:]] for line in lines if line.strip()], dtype=np.float64)
    return arr


def load_adbench_dataset(name: str) -> tuple[FloatArray, FloatArray]:
    p = _download(ADBENCH_URLS[name], DATA_DIR / "adbench" / Path(ADBENCH_URLS[name]).name)
    data = np.load(p)
    x = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.int64).reshape(-1)
    return x, y


# ---------------------------------------------------------------------------
# Baseline Implementations (NumPy / SciPy / PyTorch / Torch-Free LightGBM)
# ---------------------------------------------------------------------------


def _run_lgbm_binary_subprocess(x_tr: FloatArray, y_tr: FloatArray, x_te: FloatArray, seed: int) -> FloatArray | None:
    """Invoke LightGBM in a clean torch-free subprocess (avoids macOS libomp crash)."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        np.savez(td_p / "data.npz", x_tr=x_tr, y_tr=y_tr, x_te=x_te)
        out_p = td_p / "probs.npy"
        code = (
            "import numpy as np, lightgbm as lgb\n"
            f"d = np.load({str(td_p / 'data.npz')!r})\n"
            "x_tr, y_tr, x_te = d['x_tr'], d['y_tr'], d['x_te']\n"
            "params = {\n"
            "    'objective': 'binary',\n"
            "    'learning_rate': 0.05,\n"
            "    'num_leaves': 31,\n"
            f"    'seed': {seed},\n"
            "    'num_threads': 2,\n"
            "    'verbose': -1,\n"
            "}\n"
            "bst = lgb.train(params, lgb.Dataset(x_tr, label=y_tr), num_boost_round=250)\n"
            "p = np.asarray(bst.predict(x_te), dtype=np.float64)\n"
            f"np.save({str(out_p)!r}, p)\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        if res.returncode != 0 or not out_p.exists():
            print(f"[warn] lgb binary failed: {res.stderr.strip()}", flush=True)
            return None
        return np.asarray(np.load(out_p), dtype=np.float64)


def _run_lgbm_quantile_forecast_subprocess(
    x_hist_tr: FloatArray,
    x_fut_tr: FloatArray,
    x_hist_te: FloatArray,
    seed: int,
) -> dict[str, FloatArray] | None:
    """Multi-channel & multi-horizon LightGBM quantile forecaster in torch-free subprocess."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        np.savez(td_p / "ts.npz", x_hist_tr=x_hist_tr, x_fut_tr=x_fut_tr, x_hist_te=x_hist_te)
        out_p = td_p / "preds.npz"
        code = (
            "import numpy as np, lightgbm as lgb\n"
            f"d = np.load({str(td_p / 'ts.npz')!r})\n"
            "xh_tr, xf_tr, xh_te = d['x_hist_tr'], d['x_fut_tr'], d['x_hist_te']\n"
            "n_tr, l_len, d_dim = xh_tr.shape\n"
            "h_len = xf_tr.shape[1]\n"
            "n_te = xh_te.shape[0]\n"
            "def featurize(xh, h_idx):\n"
            "    # Per-channel lags + summary stats + horizon index -> (N*D, F)\n"
            "    n = xh.shape[0]\n"
            "    lags = [1, 2, 3, 6, 12, 24, 48, 72, 95]\n"
            "    feats = []\n"
            "    for ch in range(d_dim):\n"
            "        col = np.column_stack([xh[:, -min(lg, l_len), ch] for lg in lags] + [\n"
            "            xh[:, -24:, ch].mean(1), xh[:, -24:, ch].std(1),\n"
            "            xh[:, :, ch].mean(1), xh[:, :, ch].std(1),\n"
            "            np.full(n, float(ch)), np.full(n, float(h_idx)),\n"
            "        ])\n"
            "        feats.append(col)\n"
            "    return np.vstack(feats)\n"
            "rng = np.random.default_rng(" + str(seed) + ")\n"
            "preds = {q: np.zeros((n_te, h_len, d_dim), dtype=np.float64) for q in (0.1, 0.5, 0.9)}\n"
            "# Fit one LightGBM per quantile pooling horizon features on evenly spaced horizon subsample\n"
            "h_sample = sorted(set(list(range(0, h_len, max(1, h_len // 8))) + [h_len - 1]))\n"
            "x_all_tr = np.vstack([featurize(xh_tr, h) for h in h_sample])\n"
            "y_all_tr = np.concatenate([np.concatenate([xf_tr[:, h, ch] for ch in range(d_dim)]) for h in h_sample])\n"
            "if len(x_all_tr) > 35000:\n"
            "    sel = rng.choice(len(x_all_tr), size=35000, replace=False)\n"
            "    x_all_tr, y_all_tr = x_all_tr[sel], y_all_tr[sel]\n"
            "for q in (0.1, 0.5, 0.9):\n"
            "    params = {\n"
            "        'objective': 'quantile',\n"
            "        'alpha': q,\n"
            "        'learning_rate': 0.06,\n"
            "        'num_leaves': 31,\n"
            f"        'seed': {seed},\n"
            "        'num_threads': 2,\n"
            "        'verbose': -1,\n"
            "    }\n"
            "    bst = lgb.train(params, lgb.Dataset(x_all_tr, label=y_all_tr), num_boost_round=150)\n"
            "    x_te_all = np.vstack([featurize(xh_te, h) for h in range(h_len)])\n"
            "    p_flat = np.asarray(bst.predict(x_te_all), dtype=np.float64)\n"
            "    for hi in range(h_len):\n"
            "        blk = p_flat[hi * n_te * d_dim : (hi + 1) * n_te * d_dim]\n"
            "        for ch in range(d_dim):\n"
            "            preds[q][:, hi, ch] = blk[ch * n_te : (ch + 1) * n_te]\n"
            f"np.savez({str(out_p)!r}, q10=preds[0.1], q50=preds[0.5], q90=preds[0.9])\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        if res.returncode != 0 or not out_p.exists():
            print(f"[warn] lgb quantile failed: {res.stderr.strip()}", flush=True)
            return None
        z = np.load(out_p)
        return {"q10": z["q10"], "q50": z["q50"], "q90": z["q90"]}


def fit_logistic_l2(x_tr: FloatArray, y_tr: FloatArray, x_te: FloatArray, l2: float = 1e-2) -> FloatArray:
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-6)
    z_tr = (x_tr - mu) / sd
    z_te = (x_te - mu) / sd
    d = z_tr.shape[1]

    def loss_and_grad(params: FloatArray) -> tuple[float, FloatArray]:
        w, b = params[:d], params[d]
        logits = np.clip(z_tr @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        loss = -float(np.mean(y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12))) + 0.5 * l2 * float(
            np.dot(w, w)
        )
        err = (p - y_tr) / float(z_tr.shape[0])
        gw = z_tr.T @ err + l2 * w
        gb = float(np.sum(err))
        return loss, np.append(gw, gb)

    res = sp_optimize.minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    w_hat, b_hat = res.x[:d], res.x[d]
    return 1.0 / (1.0 + np.exp(-np.clip(z_te @ w_hat + b_hat, -30.0, 30.0)))


def fit_torch_mlp(x_tr: FloatArray, y_tr: FloatArray, x_te: FloatArray, seed: int) -> FloatArray:
    torch.manual_seed(seed)
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-6)
    z_tr = torch.tensor((x_tr - mu) / sd, dtype=torch.float32)
    y_t = torch.tensor(y_tr, dtype=torch.float32)
    z_te = torch.tensor((x_te - mu) / sd, dtype=torch.float32)
    d = z_tr.shape[1]
    net = nn.Sequential(
        nn.Linear(d, 64),
        nn.LayerNorm(64),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(64, 64),
        nn.LayerNorm(64),
        nn.GELU(),
        nn.Linear(64, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    n = z_tr.shape[0]
    bs = min(256, n)
    for _ in range(55):
        net.train()
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(z_tr[idx]).squeeze(-1), y_t[idx])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(z_te).squeeze(-1)).numpy().astype(np.float64)


class _GaussDiagDensity:
    def __init__(self, reg: float = 1e-4) -> None:
        self.reg = reg
        self.mu: FloatArray | None = None
        self.chol: FloatArray | None = None
        self.log_det_half: float = 0.0

    def fit(self, x: FloatArray) -> _GaussDiagDensity:
        self.mu = np.mean(x, axis=0)
        cov = np.cov(x, rowvar=False) if x.shape[0] > 2 else np.eye(x.shape[1])
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov = cov + self.reg * np.eye(cov.shape[0])
        self.chol = np.linalg.cholesky(cov)
        self.log_det_half = float(np.sum(np.log(np.diag(self.chol))))
        return self

    def log_prob(self, x: FloatArray) -> FloatArray:
        assert self.mu is not None and self.chol is not None
        diff = (x - self.mu[None, :]).T
        whitened = np.linalg.solve(self.chol, diff)
        quad = np.sum(whitened * whitened, axis=0)
        d = float(x.shape[1])
        return -0.5 * d * math.log(2.0 * math.pi) - self.log_det_half - 0.5 * quad


class _GMMDensity:
    """Pure NumPy EM Gaussian Mixture Model with diagonal/full covariance shrinkage."""

    def __init__(self, k: int = 8, max_iter: int = 40, reg: float = 1e-3, seed: int = 42) -> None:
        self.k = k
        self.max_iter = max_iter
        self.reg = reg
        self.seed = seed
        self.weights: FloatArray | None = None
        self.means: FloatArray | None = None
        self.covs: FloatArray | None = None

    def fit(self, x: FloatArray) -> _GMMDensity:
        rng = np.random.default_rng(self.seed)
        n, d = x.shape
        k_eff = min(self.k, max(1, n // 20))
        idx = rng.choice(n, size=k_eff, replace=False)
        means = x[idx].copy()
        base_cov = np.cov(x, rowvar=False) if n > 2 else np.eye(d)
        if base_cov.ndim == 0:
            base_cov = np.array([[float(base_cov)]])
        base_cov = base_cov + self.reg * np.eye(d)
        covs = np.broadcast_to(base_cov[None, :, :], (k_eff, d, d)).copy()
        weights = np.full(k_eff, 1.0 / float(k_eff), dtype=np.float64)

        eye = np.eye(d)
        for _ in range(self.max_iter):
            log_resp = self._comp_log_probs(x, means, covs) + np.log(np.maximum(weights, 1e-12))[None, :]
            mx = np.max(log_resp, axis=1, keepdims=True)
            lse = mx + np.log(np.sum(np.exp(log_resp - mx), axis=1, keepdims=True))
            resp = np.exp(log_resp - lse)
            nk = np.sum(resp, axis=0) + 1e-6
            weights = nk / float(n)
            means = (resp.T @ x) / nk[:, None]
            for c in range(k_eff):
                diff = x - means[c][None, :]
                cov_c = (diff * resp[:, c : c + 1]).T @ diff / nk[c] + self.reg * eye
                covs[c] = cov_c
        self.weights = weights
        self.means = means
        self.covs = covs
        return self

    @staticmethod
    def _comp_log_probs(x: FloatArray, means: FloatArray, covs: FloatArray) -> FloatArray:
        n, d = x.shape
        k = means.shape[0]
        out = np.empty((n, k), dtype=np.float64)
        for c in range(k):
            chol = np.linalg.cholesky(covs[c])
            ld = float(np.sum(np.log(np.diag(chol))))
            w = np.linalg.solve(chol, (x - means[c][None, :]).T)
            out[:, c] = -0.5 * d * math.log(2.0 * math.pi) - ld - 0.5 * np.sum(w * w, axis=0)
        return out

    def log_prob(self, x: FloatArray) -> FloatArray:
        assert self.weights is not None and self.means is not None and self.covs is not None
        lp = self._comp_log_probs(x, self.means, self.covs) + np.log(np.maximum(self.weights, 1e-12))[None, :]
        mx = np.max(lp, axis=1)
        return mx + np.log(np.sum(np.exp(lp - mx[:, None]), axis=1))


class _GaussianCopulaDensity:
    """Semiparametric GPD-marginal + Gaussian-copula density model."""

    def __init__(self, reg: float = 1e-3) -> None:
        self.reg = reg
        self.pit = GPDMarginalPIT(mode="gpd_pit", pit_df=50.0, tail_quantile=0.05)  # Gaussian-like high df
        self.gauss = _GaussDiagDensity(reg=reg)

    def fit(self, x: FloatArray) -> _GaussianCopulaDensity:
        from scipy.special import ndtri

        self.pit.fit(x)
        # Compute Gaussianized latents via PIT u -> ndtri(u) -> fit multivariate Gaussian
        u_cols = []
        for d, p in enumerate(self.pit._params):
            from event_jepa_cube.tail_flow import _eval_1d_marginal_cdf_logpdf

            u, _, _, _ = _eval_1d_marginal_cdf_logpdf(x[:, d], p)
            u_cols.append(ndtri(np.clip(u, 1e-10, 1.0 - 1e-10)))
        z = np.column_stack(u_cols)
        self.gauss.fit(z)
        return self

    def log_prob(self, x: FloatArray) -> FloatArray:
        from scipy.special import ndtri

        from event_jepa_cube.tail_flow import _eval_1d_marginal_cdf_logpdf

        u_cols = []
        ld_sum = np.zeros(x.shape[0], dtype=np.float64)
        for d, p in enumerate(self.pit._params):
            u, _, _, log_fx = _eval_1d_marginal_cdf_logpdf(x[:, d], p)
            zd = ndtri(np.clip(u, 1e-10, 1.0 - 1e-10))
            log_phi = -0.5 * math.log(2.0 * math.pi) - 0.5 * zd * zd
            ld_sum += log_fx - log_phi
            u_cols.append(zd)
        z = np.column_stack(u_cols)
        return self.gauss.log_prob(z) + ld_sum


def ecod_scores(x_tr: FloatArray, x_te: FloatArray) -> FloatArray:
    """Pure NumPy ECOD (Li et al. TKDE 2022) empirical CDF tail anomaly score."""
    n, d = x_tr.shape
    sorted_tr = np.sort(x_tr, axis=0)
    ranks_left = np.column_stack(
        [np.searchsorted(sorted_tr[:, j], x_te[:, j], side="right") / float(n + 1) for j in range(d)]
    )
    ranks_right = np.column_stack(
        [(n - np.searchsorted(sorted_tr[:, j], x_te[:, j], side="left")) / float(n + 1) for j in range(d)]
    )
    ranks_left = np.clip(ranks_left, 1e-8, 1.0)
    ranks_right = np.clip(ranks_right, 1e-8, 1.0)
    o_left = -np.log(ranks_left)
    o_right = -np.log(ranks_right)
    # Sample skewness determines two-tail vs directional weighting per column
    centered = x_tr - np.mean(x_tr, axis=0, keepdims=True)
    m2 = np.mean(centered**2, axis=0)
    m3 = np.mean(centered**3, axis=0)
    skew = m3 / np.maximum(m2**1.5, 1e-12)
    o_auto = np.where(skew[None, :] < 0.0, o_left, o_right)
    return np.sum(np.maximum(np.maximum(o_left, o_right), o_auto), axis=1)


def copod_scores(x_tr: FloatArray, x_te: FloatArray) -> FloatArray:
    """Pure NumPy COPOD (Li et al. ICDM 2020) parameter-free copula tail detector."""
    n, d = x_tr.shape
    sorted_tr = np.sort(x_tr, axis=0)
    u = np.column_stack(
        [
            np.clip(np.searchsorted(sorted_tr[:, j], x_te[:, j], side="right") / float(n + 1), 1e-8, 1.0)
            for j in range(d)
        ]
    )
    v = 1.0 - u
    v = np.clip(v, 1e-8, 1.0)
    centered = x_tr - np.mean(x_tr, axis=0, keepdims=True)
    skew = np.mean(centered**3, axis=0) / np.maximum(np.mean(centered**2, axis=0) ** 1.5, 1e-12)
    p_left = -np.sum(np.log(u), axis=1)
    p_right = -np.sum(np.log(v), axis=1)
    p_skew = np.sum(np.where(skew[None, :] < 0.0, -np.log(u), -np.log(v)), axis=1)
    return np.maximum(np.maximum(p_left, p_right), p_skew)


def knn_anomaly_scores(x_tr: FloatArray, x_te: FloatArray, k: int = 15, chunk: int = 512) -> FloatArray:
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-6)
    tr = (x_tr - mu) / sd
    te = (x_te - mu) / sd
    k_eff = min(k, max(1, tr.shape[0] - 1))
    tr_norm2 = np.sum(tr * tr, axis=1)[None, :]
    out = np.empty(te.shape[0], dtype=np.float64)
    for start in range(0, te.shape[0], chunk):
        end = min(te.shape[0], start + chunk)
        blk = te[start:end]
        dist2 = np.sum(blk * blk, axis=1)[:, None] + tr_norm2 - 2.0 * (blk @ tr.T)
        dist = np.sqrt(np.maximum(dist2, 0.0))
        top_k = np.partition(dist, k_eff - 1, axis=1)[:, :k_eff]
        out[start:end] = np.mean(top_k, axis=1)
    return out


def pca_evt_scores(x_tr: FloatArray, x_te: FloatArray, var_keep: float = 0.95) -> FloatArray:
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-6)
    tr = (x_tr - mu) / sd
    te = (x_te - mu) / sd
    _, s, vt = np.linalg.svd(tr, full_matrices=False)
    var_ratio = np.cumsum(s**2) / np.maximum(np.sum(s**2), 1e-12)
    n_comp = int(np.searchsorted(var_ratio, var_keep) + 1)
    n_comp = min(max(1, n_comp), tr.shape[1])
    comp = vt[:n_comp]
    rec_tr = tr - (tr @ comp.T) @ comp
    rec_te = te - (te @ comp.T) @ comp
    err_tr = np.linalg.norm(rec_tr, axis=1)
    err_te = np.linalg.norm(rec_te, axis=1)
    # Also combine Mahalanobis norm in top principal subspace
    proj_tr = tr @ comp.T
    proj_te = te @ comp.T
    eig = np.maximum((s[:n_comp] ** 2) / float(max(1, tr.shape[0] - 1)), 1e-5)
    score_tr = err_tr + np.sqrt(np.sum((proj_tr**2) / eig[None, :], axis=1))
    score_te = err_te + np.sqrt(np.sum((proj_te**2) / eig[None, :], axis=1))
    return evt_calibrate_scores(score_tr, score_te, threshold_quantile=0.95).surprise_bits


def fit_dlinear_forecaster(
    x_hist_tr: FloatArray,
    x_fut_tr: FloatArray,
    x_hist_te: FloatArray,
    *,
    x_hist_va: FloatArray | None = None,
    x_fut_va: FloatArray | None = None,
    ma_kernel: int = 25,
    epochs: int = 30,
    seed: int = 42,
) -> FloatArray:
    """Exact Zeng et al. (AAAI 2023) DLinear baseline with identical val early-stopping."""
    torch.manual_seed(seed)
    _, l_len, d = x_hist_tr.shape
    h_len = x_fut_tr.shape[1]
    k_sz = max(3, min(ma_kernel, l_len))
    trend_w = nn.Parameter(torch.full((d, h_len, l_len), 1.0 / float(l_len)))
    trend_b = nn.Parameter(torch.zeros(d, h_len))
    seas_w = nn.Parameter(torch.zeros(d, h_len, l_len))
    seas_b = nn.Parameter(torch.zeros(d, h_len))

    def forward_dl(xh: torch.Tensor) -> torch.Tensor:
        xc = xh.transpose(1, 2)
        xp = F.pad(xc, (k_sz - 1, 0), mode="replicate")
        tr = F.avg_pool1d(xp, kernel_size=k_sz, stride=1)
        se = xc - tr
        out = (
            torch.einsum("dhl,bdl->bdh", trend_w, tr)
            + trend_b.unsqueeze(0)
            + torch.einsum("dhl,bdl->bdh", seas_w, se)
            + seas_b.unsqueeze(0)
        )
        return out.transpose(1, 2)

    xh_t = torch.tensor(x_hist_tr, dtype=torch.float32)
    xf_t = torch.tensor(x_fut_tr, dtype=torch.float32)
    xh_vt = torch.tensor(x_hist_va, dtype=torch.float32) if x_hist_va is not None else None
    xf_vt = torch.tensor(x_fut_va, dtype=torch.float32) if x_fut_va is not None else None
    opt = torch.optim.AdamW([trend_w, trend_b, seas_w, seas_b], lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    n = xh_t.shape[0]
    bs = 256
    best_val = float("inf")
    best_params: tuple[torch.Tensor, ...] | None = None
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(forward_dl(xh_t[idx]), xf_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        if xh_vt is not None and xf_vt is not None:
            with torch.no_grad():
                nv = min(4096, xh_vt.shape[0])
                vm = float(F.mse_loss(forward_dl(xh_vt[:nv]), xf_vt[:nv]).item())
            if vm < best_val - 1e-6:
                best_val = vm
                best_params = tuple(p.detach().clone() for p in (trend_w, trend_b, seas_w, seas_b))
    if best_params is not None:
        with torch.no_grad():
            for p, bp in zip((trend_w, trend_b, seas_w, seas_b), best_params, strict=True):
                p.copy_(bp)
    with torch.no_grad():
        return forward_dl(torch.tensor(x_hist_te, dtype=torch.float32)).numpy().astype(np.float64)


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


# ---------------------------------------------------------------------------
# Pillar 1 & 2: Tabular Density Estimation + Classification
# ---------------------------------------------------------------------------


def run_pillars_density_and_classification(seeds: list[int], quick: bool) -> dict[str, Any]:
    datasets = ["magic", "wine_white", "wdbc", "banknote"]
    epochs = 30 if quick else 45
    results: dict[str, Any] = {}

    for ds in datasets:
        t_ds = time.time()
        print(f"[Pillar 1+2] Running {ds} (seeds={seeds}, epochs={epochs})...", flush=True)
        x_all, y_all = load_uci_dataset(ds)
        d = x_all.shape[1]
        ds_res: dict[str, dict[str, list[float]]] = {}

        def rec(method: str, metric: str, val: float, _res: dict[str, dict[str, list[float]]] = ds_res) -> None:
            _res.setdefault(method, {}).setdefault(metric, []).append(val)

        for seed in seeds:
            x_tr, y_tr, x_te, y_te = stratified_split(x_all, y_all, train_frac=0.70, seed=seed)

            # Standardized inputs ONLY for discriminative/distance comparability (strictly fit on x_tr)
            # Density models run directly in raw units so all log_prob NLL values are strictly comparable!
            gauss = _GaussDiagDensity().fit(x_tr)
            rec("full_gaussian", "nll", float(-np.mean(gauss.log_prob(x_te))))

            gmm = _GMMDensity(k=8, max_iter=35, seed=seed).fit(x_tr)
            rec("gmm_em", "nll", float(-np.mean(gmm.log_prob(x_te))))

            copula = _GaussianCopulaDensity().fit(x_tr)
            rec("gaussian_copula", "nll", float(-np.mean(copula.log_prob(x_te))))

            # Unsupervised TailFlow pure density + Student-t / GPD-PIT ablation
            tf_unsup = TailFlow(
                TailFlowConfig(
                    in_dim=d,
                    num_classes=0,
                    num_components=4,
                    num_blocks=4,
                    hidden_dim=64,
                    marginal_mode="gpd_pit",
                    base_mode="student_t",
                    max_epochs=epochs,
                    batch_size=512,
                    patience=8,
                    seed=seed,
                )
            ).fit(x_tr)
            rec("tailflow_density", "nll", float(-np.mean(tf_unsup.log_prob(x_te))))

            tf_ablate = TailFlow(
                TailFlowConfig(
                    in_dim=d,
                    num_classes=2,
                    components_per_class=2,
                    num_blocks=4,
                    hidden_dim=64,
                    marginal_mode="standard",
                    base_mode="gaussian",
                    max_epochs=epochs,
                    batch_size=512,
                    patience=8,
                    seed=seed,
                )
            ).fit(x_tr, y_tr)
            out_ab = tf_ablate.predict_all(x_te, num_samples=0)
            assert out_ab.class_probs is not None
            p_ab = out_ab.class_probs[:, 1].numpy()
            rec("tailflow_ablation_std_gauss", "nll", float(-out_ab.log_prob.mean().item()))
            rec("tailflow_ablation_std_gauss", "roc_auc", roc_auc(y_te.astype(np.float64), p_ab))

            # Full Unified Single-Pass TailFlow (same single pass -> NLL + classification + ECE!)
            tf_uni = TailFlow(
                TailFlowConfig(
                    in_dim=d,
                    num_classes=2,
                    components_per_class=2,
                    num_blocks=4,
                    hidden_dim=64,
                    marginal_mode="gpd_pit",
                    base_mode="student_t",
                    max_epochs=epochs,
                    batch_size=512,
                    patience=8,
                    seed=seed,
                )
            ).fit(x_tr, y_tr)
            out_u = tf_uni.predict_all(x_te, num_samples=0)
            assert out_u.class_probs is not None
            p_u = out_u.class_probs[:, 1].numpy()
            rec("tailflow_unified", "nll", float(-out_u.log_prob.mean().item()))
            rec("tailflow_unified", "roc_auc", roc_auc(y_te.astype(np.float64), p_u))
            rec("tailflow_unified", "accuracy", float(np.mean((p_u >= 0.5) == y_te)))
            rec("tailflow_unified", "ece", expected_calibration_error(y_te.astype(np.float64), p_u))

            # Discriminative baselines
            p_lr = fit_logistic_l2(x_tr, y_tr.astype(np.float64), x_te)
            rec("logreg_l2", "roc_auc", roc_auc(y_te.astype(np.float64), p_lr))
            rec("logreg_l2", "accuracy", float(np.mean((p_lr >= 0.5) == y_te)))
            rec("logreg_l2", "ece", expected_calibration_error(y_te.astype(np.float64), p_lr))

            p_mlp = fit_torch_mlp(x_tr, y_tr.astype(np.float64), x_te, seed=seed)
            rec("torch_mlp", "roc_auc", roc_auc(y_te.astype(np.float64), p_mlp))
            rec("torch_mlp", "accuracy", float(np.mean((p_mlp >= 0.5) == y_te)))
            rec("torch_mlp", "ece", expected_calibration_error(y_te.astype(np.float64), p_mlp))

            p_lgb = _run_lgbm_binary_subprocess(x_tr, y_tr, x_te, seed=seed)
            if p_lgb is not None:
                rec("lightgbm", "roc_auc", roc_auc(y_te.astype(np.float64), p_lgb))
                rec("lightgbm", "accuracy", float(np.mean((p_lgb >= 0.5) == y_te)))
                rec("lightgbm", "ece", expected_calibration_error(y_te.astype(np.float64), p_lgb))

        summary: dict[str, dict[str, Any]] = {}
        for m, metrics in ds_res.items():
            summary[m] = {k: _mean_std(v) for k, v in metrics.items()}
        results[ds] = {"n": int(x_all.shape[0]), "dim": int(d), "methods": summary}
        print(f"[Pillar 1+2] Finished {ds} in {time.time() - t_ds:.1f}s", flush=True)
    return results


# ---------------------------------------------------------------------------
# Pillar 3: Multivariate Time-Series Forecasting
# ---------------------------------------------------------------------------


def run_pillar_forecasting(quick: bool) -> dict[str, Any]:
    horizons = [24] if quick else [24, 96]
    lookback = 96
    epochs = 20 if quick else 25
    loc_epochs = 25 if quick else 30
    results: dict[str, Any] = {}

    for ds_name in ["ETTh1", "ETTh2"]:
        t_ds = time.time()
        print(f"[Pillar 3] Running {ds_name} (horizons={horizons})...", flush=True)
        raw = load_ett_dataset(ds_name)
        # Standard chronological split: 60% train, 20% val, 20% test (fit scaler strictly on train)
        n_total = raw.shape[0]
        n_tr = int(n_total * 0.60)
        n_va = int(n_total * 0.20)
        mu = raw[:n_tr].mean(axis=0)
        sd = np.maximum(raw[:n_tr].std(axis=0), 1e-6)
        norm = (raw - mu) / sd

        te_series = norm[n_tr + n_va - lookback :]

        ds_res: dict[str, Any] = {}
        for h_len in horizons:
            xh_tr, xf_tr = TailFlow.build_temporal_windows(norm[:n_tr], lookback, h_len)
            xh_va, xf_va = TailFlow.build_temporal_windows(norm[n_tr - lookback : n_tr + n_va], lookback, h_len)
            xh_te, xf_te = TailFlow.build_temporal_windows(te_series, lookback, h_len)
            if quick and xh_te.shape[0] > 500:
                xh_te, xf_te = xh_te[:500], xf_te[:500]

            h_key = f"H={h_len}"
            methods: dict[str, Any] = {}

            # 1. SeasonalNaive(24)
            rep_idx = np.arange(h_len) % 24
            sn_pred = xh_te[:, -24:, :][:, rep_idx, :]
            methods["seasonal_naive_24"] = {
                "mse": float(np.mean((sn_pred - xf_te) ** 2)),
                "mae": float(np.mean(np.abs(sn_pred - xf_te))),
                "crps": float(np.mean(np.abs(sn_pred - xf_te))),
                "pinball": float(np.mean([pinball_loss(xf_te, sn_pred, q) for q in (0.1, 0.5, 0.9)])),
            }

            # 2. DLinear (exact 60/20/20 split parity)
            dl_pred = fit_dlinear_forecaster(
                xh_tr,
                xf_tr,
                xh_te,
                x_hist_va=xh_va,
                x_fut_va=xf_va,
                epochs=loc_epochs,
            )
            methods["dlinear"] = {
                "mse": float(np.mean((dl_pred - xf_te) ** 2)),
                "mae": float(np.mean(np.abs(dl_pred - xf_te))),
                "crps": float(np.mean(np.abs(dl_pred - xf_te))),
                "pinball": float(np.mean([pinball_loss(xf_te, dl_pred, q) for q in (0.1, 0.5, 0.9)])),
            }

            # 3. LightGBM Quantile (strictly on 60% train)
            lgb_q = _run_lgbm_quantile_forecast_subprocess(
                xh_tr,
                xf_tr,
                xh_te,
                seed=42,
            )
            if lgb_q is not None:
                q_arr = np.stack((lgb_q["q10"], lgb_q["q50"], lgb_q["q90"]), axis=0)
                methods["lightgbm_quantile"] = {
                    "mse": float(np.mean((lgb_q["q50"] - xf_te) ** 2)),
                    "mae": float(np.mean(np.abs(lgb_q["q50"] - xf_te))),
                    "crps": crps_empirical(q_arr, xf_te),
                    "pinball": float(
                        (
                            pinball_loss(xf_te, lgb_q["q10"], 0.1)
                            + pinball_loss(xf_te, lgb_q["q50"], 0.5)
                            + pinball_loss(xf_te, lgb_q["q90"], 0.9)
                        )
                        / 3.0
                    ),
                }

            # 4. TailFlow Single-Pass Probabilistic Forecaster (exact 60/20/20 split parity)
            tf_ts = TailFlow(
                TailFlowConfig(
                    in_dim=raw.shape[1],
                    num_classes=0,
                    num_components=3,
                    num_blocks=3,
                    hidden_dim=48,
                    lookback=lookback,
                    horizon=h_len,
                    ma_kernel=25,
                    marginal_mode="gpd_pit",
                    base_mode="student_t",
                    locator_epochs=loc_epochs,
                    max_epochs=epochs,
                    batch_size=512,
                    patience=7,
                    lr=3e-3,
                    seed=42,
                )
            ).fit(xf_tr, x_hist=xh_tr, x_val=xf_va, x_hist_val=xh_va)

            # Single exact NLL pass + single chunked 32-antithetic-sample forecast/CRPS pass
            out_nll = tf_ts.predict_all(xf_te, x_hist=xh_te, num_samples=0)
            dev = torch.device(tf_ts.config.device)
            xh_te_t = tf_ts._to_device(xh_te)
            xh_norm_te = (xh_te_t - tf_ts.hist_mean) / tf_ts.hist_std
            mean_chunks: list[FloatArray] = []
            q10_chunks: list[FloatArray] = []
            q50_chunks: list[FloatArray] = []
            q90_chunks: list[FloatArray] = []
            crps_vals: list[float] = []
            n_samp = 32
            with torch.no_grad():
                for st in range(0, xh_te_t.shape[0], 128):
                    xh_raw_b = xh_te_t[st : st + 128]
                    xhn_b = xh_norm_te[st : st + 128]
                    bs = xhn_b.shape[0]
                    assert tf_ts.locator is not None and tf_ts.temporal_ctx is not None
                    mu0_b = tf_ts.locator(xh_raw_b)
                    delta_mu, ls_z, ctx_z = tf_ts.temporal_ctx(xhn_b)
                    u_s = tf_ts.base.sample(n_samp, bs * h_len, dev, xhn_b.dtype)
                    ctx_rep = (
                        ctx_z.reshape(bs * h_len, -1)
                        .unsqueeze(0)
                        .expand(n_samp, -1, -1)
                        .reshape(n_samp * bs * h_len, -1)
                    )
                    eps_s, _ = tf_ts._flow_inverse(u_s.reshape(n_samp * bs * h_len, raw.shape[1]), context=ctx_rep)
                    z_r_s = delta_mu.unsqueeze(0) + torch.exp(ls_z).unsqueeze(0) * eps_s.view(
                        n_samp, bs, h_len, raw.shape[1]
                    )
                    r_s, _ = tf_ts.pit.inverse(z_r_s)
                    x_s = mu0_b.unsqueeze(0) + r_s
                    trim = max(1, n_samp // 10)
                    x_sorted = torch.sort(x_s, dim=0).values
                    mean_chunks.append(x_sorted[trim:-trim].mean(dim=0).cpu().numpy().astype(np.float64))
                    q10_chunks.append(torch.quantile(x_s, 0.10, dim=0).cpu().numpy().astype(np.float64))
                    q50_chunks.append(torch.quantile(x_s, 0.50, dim=0).cpu().numpy().astype(np.float64))
                    q90_chunks.append(torch.quantile(x_s, 0.90, dim=0).cpu().numpy().astype(np.float64))
                    crps_vals.append(crps_empirical(x_s.cpu().numpy().astype(np.float64), xf_te[st : st + 128]))

            f_mean = np.concatenate(mean_chunks, axis=0)
            q10 = np.concatenate(q10_chunks, axis=0)
            q50 = np.concatenate(q50_chunks, axis=0)
            q90 = np.concatenate(q90_chunks, axis=0)

            methods["tailflow_unified"] = {
                "mse": float(np.mean((f_mean - xf_te) ** 2)),
                "mae": float(np.mean(np.abs(f_mean - xf_te))),
                "crps": float(np.mean(crps_vals)),
                "pinball": float(
                    (pinball_loss(xf_te, q10, 0.1) + pinball_loss(xf_te, q50, 0.5) + pinball_loss(xf_te, q90, 0.9))
                    / 3.0
                ),
                "nll": float(-out_nll.log_prob.mean().item()),
            }
            ds_res[h_key] = methods
        results[ds_name] = ds_res
        print(f"[Pillar 3] Finished {ds_name} in {time.time() - t_ds:.1f}s", flush=True)
    return results


# ---------------------------------------------------------------------------
# Pillar 4A & 4B: ADBench Tabular + SMD 38D Strict Streaming AD
# ---------------------------------------------------------------------------


def run_pillar_adbench(seeds: list[int], quick: bool) -> dict[str, Any]:
    epochs = 25 if quick else 40
    results: dict[str, Any] = {}
    for name in ADBENCH_URLS:
        t_ds = time.time()
        print(f"[Pillar 4A] Running ADBench {name} (seeds={seeds})...", flush=True)
        x_all, y_all = load_adbench_dataset(name)
        norm_idx = np.where(y_all == 0)[0]
        anom_idx = np.where(y_all == 1)[0]
        ds_res: dict[str, dict[str, list[float]]] = {}

        def rec(method: str, metric: str, val: float, _res: dict[str, dict[str, list[float]]] = ds_res) -> None:
            _res.setdefault(method, {}).setdefault(metric, []).append(val)

        for seed in seeds:
            rng = np.random.default_rng(seed)
            perm_n = rng.permutation(norm_idx)
            half = max(20, len(perm_n) // 2)
            tr_n = perm_n[:half]
            te_n = perm_n[half:]
            x_tr = x_all[tr_n]
            x_te = np.vstack((x_all[te_n], x_all[anom_idx]))
            y_te = np.concatenate((np.zeros(len(te_n)), np.ones(len(anom_idx))))

            s_ecod = ecod_scores(x_tr, x_te)
            rec("ecod", "roc_auc", roc_auc(y_te, s_ecod))
            rec("ecod", "pr_auc", pr_auc(y_te, s_ecod))

            s_copod = copod_scores(x_tr, x_te)
            rec("copod", "roc_auc", roc_auc(y_te, s_copod))
            rec("copod", "pr_auc", pr_auc(y_te, s_copod))

            s_knn = knn_anomaly_scores(x_tr, x_te, k=15)
            rec("knn_15", "roc_auc", roc_auc(y_te, s_knn))
            rec("knn_15", "pr_auc", pr_auc(y_te, s_knn))

            mu_tr = x_tr.mean(axis=0)
            sd_tr = np.maximum(x_tr.std(axis=0), 1e-6)
            gmm = _GMMDensity(k=6, max_iter=30, reg=1e-2, seed=seed).fit((x_tr - mu_tr) / sd_tr)
            s_gmm = -gmm.log_prob((x_te - mu_tr) / sd_tr)
            rec("gmm_em", "roc_auc", roc_auc(y_te, s_gmm))
            rec("gmm_em", "pr_auc", pr_auc(y_te, s_gmm))

            s_pca = pca_evt_scores(x_tr, x_te)
            rec("pca_evt", "roc_auc", roc_auc(y_te, s_pca))
            rec("pca_evt", "pr_auc", pr_auc(y_te, s_pca))

            tf_ad = TailFlow(
                TailFlowConfig(
                    in_dim=x_tr.shape[1],
                    num_classes=0,
                    num_components=4,
                    num_blocks=4,
                    hidden_dim=64,
                    marginal_mode="gpd_pit",
                    base_mode="student_t",
                    max_epochs=epochs,
                    batch_size=512,
                    patience=8,
                    seed=seed,
                )
            ).fit(x_tr)
            out_ad = tf_ad.predict_all(x_te, num_samples=0)
            s_tf = out_ad.anomaly_score.numpy().astype(np.float64)
            s_tf_nll = (-out_ad.log_prob).numpy().astype(np.float64)
            rec("tailflow_nll", "roc_auc", roc_auc(y_te, s_tf_nll))
            rec("tailflow_nll", "pr_auc", pr_auc(y_te, s_tf_nll))
            rec("tailflow_unified", "roc_auc", roc_auc(y_te, s_tf))
            rec("tailflow_unified", "pr_auc", pr_auc(y_te, s_tf))

        results[name] = {
            "n": int(x_all.shape[0]),
            "dim": int(x_all.shape[1]),
            "anom_rate": float(np.mean(y_all)),
            "methods": {m: {k: _mean_std(v) for k, v in mets.items()} for m, mets in ds_res.items()},
        }
        print(f"[Pillar 4A] Finished {name} in {time.time() - t_ds:.1f}s", flush=True)
    return results


def _rolling_zscore_max(train: FloatArray, test: FloatArray, window: int = 500) -> FloatArray:
    """Strictly causal rolling per-channel z-score max across 38 channels."""
    from collections import deque

    buf: deque[FloatArray] = deque(maxlen=window)
    for row in train[-window:]:
        buf.append(row)
    out = np.empty(test.shape[0], dtype=np.float64)
    arr = np.array(buf, dtype=np.float64)
    mu = arr.mean(axis=0)
    sd = np.maximum(arr.std(axis=0), 1e-4)
    for t in range(test.shape[0]):
        if t % 64 == 0 and t > 0:
            arr = np.array(buf, dtype=np.float64)
            mu = arr.mean(axis=0)
            sd = np.maximum(arr.std(axis=0), 1e-4)
        z = np.abs(test[t] - mu) / sd
        out[t] = float(np.max(z))
        buf.append(test[t])
    return out


def run_pillar_smd(quick: bool) -> dict[str, Any]:
    smd_dir = DATA_DIR / "smd"
    epochs = 15
    loc_epochs = 15
    results: dict[str, Any] = {}

    for m in SMD_MACHINES:
        t_m = time.time()
        print(f"[Pillar 4B] Running SMD {m}...", flush=True)
        train = np.loadtxt(smd_dir / "train" / f"{m}.txt", delimiter=",", dtype=np.float64)
        test = np.loadtxt(smd_dir / "test" / f"{m}.txt", delimiter=",", dtype=np.float64)
        labels = np.loadtxt(smd_dir / "test_label" / f"{m}.txt", dtype=np.float64).reshape(-1)

        mu = train.mean(axis=0)
        sd = np.maximum(train.std(axis=0), 1e-4)
        tr_n = (train - mu) / sd
        te_n = (test - mu) / sd

        l2_tr = np.linalg.norm(tr_n, axis=1)
        l2_te = np.linalg.norm(te_n, axis=1)

        # 1. rolling_zscore_max
        s_z = _rolling_zscore_max(tr_n, te_n, window=1000)

        # 2. jcube_rolling_evt (exclude=False vs exclude=True)
        det_noex = StreamingEVTDetector(
            window_size=1000, refit_stride=64, threshold_quantile=0.95, exclude_anomalies=False
        )
        det_noex.warmup(l2_tr[-1000:])
        s_evt_noex = np.array([a.surprise_bits for a in det_noex.score_batch(l2_te)], dtype=np.float64)

        det_spot = StreamingEVTDetector(
            window_size=1000,
            refit_stride=64,
            threshold_quantile=0.95,
            exclude_anomalies=True,
            min_consecutive_to_exclude=1,
        )
        det_spot.warmup(l2_tr[-1000:])
        s_evt_spot = np.array([a.surprise_bits for a in det_spot.score_batch(l2_te)], dtype=np.float64)

        # 3. TailFlow Conditional 38D Stream
        tf_smd = TailFlow(
            TailFlowConfig(
                in_dim=train.shape[1],
                num_classes=0,
                num_components=3,
                num_blocks=3,
                hidden_dim=64,
                lookback=16,
                horizon=1,
                ma_kernel=9,
                marginal_mode="gpd_pit",
                base_mode="student_t",
                locator_epochs=loc_epochs,
                max_epochs=epochs,
                batch_size=1024,
                patience=6,
                lr=2e-3,
                seed=42,
            )
        ).fit(tr_n)
        # Explicit legacy single-step SPOT args for historical benchmark reproduction (TD-012)
        seq_out = tf_smd.score_sequence_anomalies(
            te_n,
            history_seed=tr_n[-1200:],
            window_size=1000,
            refit_stride=64,
            threshold_quantile=0.95,
            exclude_anomalies=True,
            min_consecutive_to_exclude=1,
        )

        m_res: dict[str, Any] = {}
        for name, score in [
            ("rolling_zscore_max", s_z),
            ("jcube_rolling_evt_noex", s_evt_noex),
            ("jcube_rolling_evt_spot", s_evt_spot),
            ("tailflow_nll", seq_out["raw_nll"]),
            ("tailflow_spot_evt", seq_out["evt_bits"]),
        ]:
            m_res[name] = {
                "roc_auc": roc_auc(labels, score),
                "pr_auc": pr_auc(labels, score),
                "best_f1": best_f1_score(labels, score),
            }
        results[m] = {"anom_rate": float(np.mean(labels)), "methods": m_res}
        print(f"[Pillar 4B] Finished {m} in {time.time() - t_m:.1f}s", flush=True)
    return results


def _print_summary(report: dict[str, Any]) -> None:
    print("\n=== UNIFIED 4-PILLAR SOTA BENCHMARK SUMMARY ===")
    for ds, info in report["pillars"]["density_and_classification"].items():
        print(f"\n[Density+Cls] {ds} (n={info['n']}, d={info['dim']})")
        for m, mets in info["methods"].items():
            parts = [f"{k}={v['mean']:.4f}+/-{v['std']:.4f}" for k, v in mets.items()]
            print(f"  {m:30s} | " + " | ".join(parts))

    print("\n[Forecasting]")
    for ds, horizons in report["pillars"]["forecasting"].items():
        for h_k, methods in horizons.items():
            print(f"  {ds} {h_k}")
            for m, mets in methods.items():
                parts = [f"{k}={v:.4f}" for k, v in mets.items()]
                print(f"    {m:24s} | " + " | ".join(parts))

    print("\n[ADBench Tabular AD]")
    for ds, info in report["pillars"]["adbench"].items():
        print(f"  {ds} (d={info['dim']}, anom={info['anom_rate']:.3f})")
        for m, mets in info["methods"].items():
            print(
                f"    {m:20s} | roc={mets['roc_auc']['mean']:.4f}+/-{mets['roc_auc']['std']:.4f}"
                f" | pr={mets['pr_auc']['mean']:.4f}+/-{mets['pr_auc']['std']:.4f}"
            )

    print("\n[SMD 38D Strict Non-Point-Adjusted Streaming AD]")
    for mach, info in report["pillars"]["smd"].items():
        print(f"  {mach} (anom={info['anom_rate']:.3f})")
        for m, mets in info["methods"].items():
            print(f"    {m:24s} | roc={mets['roc_auc']:.4f} | pr={mets['pr_auc']:.4f} | f1={mets['best_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 4-Pillar TailFlow SOTA Benchmark")
    parser.add_argument("--quick", action="store_true", help="Fast single-seed verification run")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Random seeds")
    parser.add_argument(
        "--only",
        choices=["all", "density_cls", "forecasting", "adbench", "smd"],
        default="all",
        help="Re-run a single pillar and merge into existing report if present",
    )
    args = parser.parse_args()

    seeds = [args.seeds[0]] if args.quick else args.seeds
    t0 = time.time()

    if args.only != "all" and OUT_JSON.exists():
        report = json.loads(OUT_JSON.read_text())
        if args.only == "density_cls":
            report["pillars"]["density_and_classification"] = run_pillars_density_and_classification(
                seeds, quick=args.quick
            )
        elif args.only == "forecasting":
            report["pillars"]["forecasting"] = run_pillar_forecasting(quick=args.quick)
            report["protocol"]["forecasting_updated_sec"] = round(time.time() - t0, 2)
        elif args.only == "adbench":
            report["pillars"]["adbench"] = run_pillar_adbench(seeds, quick=args.quick)
        elif args.only == "smd":
            report["pillars"]["smd"] = run_pillar_smd(quick=args.quick)
    else:
        density_cls = run_pillars_density_and_classification(seeds, quick=args.quick)
        forecasting = run_pillar_forecasting(quick=args.quick)
        adbench = run_pillar_adbench(seeds, quick=args.quick)
        smd = run_pillar_smd(quick=args.quick)
        report = {
            "protocol": {
                "seeds": seeds,
                "quick": bool(args.quick),
                "smd_point_adjustment": False,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            "pillars": {
                "density_and_classification": density_cls,
                "forecasting": forecasting,
                "adbench": adbench,
                "smd": smd,
            },
        }

    elapsed = time.time() - t0
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False))
    _print_summary(report)
    print(f"\nSaved report -> {OUT_JSON} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
