"""Peer-Review Expansion Benchmark for TailFlow & HyperTailFlow.

Evaluates modern neural/tree/AD baselines and full-suite coverage required for
TMLR / AISTATS / ICML peer review, writing results to
``docs/benchmarks/peer-review-expansion.json``:
  1. UCI Modern Flow & Tree Baselines (NSF-Gaussian, TAF-Student-t, CatBoost)
  2. ETT Probabilistic Neural Forecasters (PatchTST-Quantile, DeepAR Student-t)
  3. Expanded 16-Dataset ADBench Classical Suite (ECOD, COPOD, k-NN, IForest, DeepSVDD,
     TailFlow Unified, HyperTailFlow Zero-Shot & Few-Shot-20)
  4. Full 28/28 Server Machine Dataset (SMD 38D, strict non-point-adjusted)

Usage:
    .venv/bin/python -u examples/peer_review_expansion_benchmark.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from event_jepa_cube.reference_hyper_tail_flow import HyperTailFlow, HyperTailFlowConfig  # noqa: E402
from event_jepa_cube.tail_analytics import StreamingEVTDetector  # noqa: E402
from event_jepa_cube.tail_flow import TailFlow, TailFlowConfig  # noqa: E402
from examples.platonic_hospital_jepa import roc_auc  # noqa: E402
from examples.unified_sota_benchmark import (  # noqa: E402
    DATA_DIR,
    _download,
    _mean_std,
    _rolling_zscore_max,
    best_f1_score,
    copod_scores,
    crps_empirical,
    ecod_scores,
    expected_calibration_error,
    knn_anomaly_scores,
    load_ett_dataset,
    load_uci_dataset,
    pinball_loss,
    pr_auc,
    stratified_split,
)

OUT_JSON = ROOT / "docs" / "benchmarks" / "peer-review-expansion.json"
FloatArray = NDArray[np.float64]

ADBENCH_16: dict[str, str] = {
    "thyroid": "38_thyroid.npz",
    "cardio": "6_cardio.npz",
    "shuttle": "32_shuttle.npz",
    "satimage-2": "31_satimage-2.npz",
    "mammography": "23_mammography.npz",
    "annthyroid": "2_annthyroid.npz",
    "breastw": "4_breastw.npz",
    "cardiotocography": "7_Cardiotocography.npz",
    "ionosphere": "18_Ionosphere.npz",
    "letter": "20_letter.npz",
    "pageblocks": "27_PageBlocks.npz",
    "pima": "29_Pima.npz",
    "satellite": "30_satellite.npz",
    "spambase": "35_SpamBase.npz",
    "vowels": "40_vowels.npz",
    "wilt": "44_Wilt.npz",
}
ADBENCH_BASE_URL = "https://github.com/Minqi824/ADBench/raw/main/adbench/datasets/Classical/"

SMD_28: list[str] = (
    [f"machine-1-{i}" for i in range(1, 9)]
    + [f"machine-2-{i}" for i in range(1, 10)]
    + [f"machine-3-{i}" for i in range(1, 12)]
)
SMD_BASE_URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/"


def _load_adbench_16(name: str) -> tuple[FloatArray, NDArray[np.int64]]:
    fname = ADBENCH_16[name]
    dest = _download(ADBENCH_BASE_URL + fname, DATA_DIR / "adbench" / fname)
    with np.load(dest, allow_pickle=False) as d:
        x = np.asarray(d["X"], dtype=np.float64)
        y = np.asarray(d["y"], dtype=np.int64).reshape(-1)
    x = np.where(np.isfinite(x), x, 0.0)
    return x, y


def _run_catboost_subprocess(datasets: list[str], seeds: list[int]) -> dict[str, dict[int, FloatArray]]:
    """Run genuine CatBoostClassifier in one ephemeral uv subprocess (no .venv / libomp conflicts)."""
    items: list[tuple[str, int, str]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        manifest: list[dict[str, Any]] = []
        for ds in datasets:
            x_all, y_all = load_uci_dataset(ds)
            for seed in seeds:
                x_tr, y_tr, x_te, _ = stratified_split(x_all, y_all, train_frac=0.70, seed=seed)
                in_p = tmp / f"{ds}_{seed}.npz"
                out_p = tmp / f"{ds}_{seed}_pred.npy"
                np.savez(in_p, x_tr=x_tr, y_tr=y_tr, x_te=x_te)
                manifest.append({"ds": ds, "seed": seed, "in": str(in_p), "out": str(out_p)})
                items.append((ds, seed, str(out_p)))

        man_path = tmp / "manifest.json"
        man_path.write_text(json.dumps(manifest))
        script = (
            "import json, numpy as np\n"
            "from catboost import CatBoostClassifier\n"
            f"tasks = json.loads(open({str(man_path)!r}).read())\n"
            "for t in tasks:\n"
            "    d = np.load(t['in'])\n"
            "    clf = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, "
            "random_seed=t['seed'], verbose=0, allow_writing_files=False)\n"
            "    clf.fit(d['x_tr'], d['y_tr'])\n"
            "    probs = clf.predict_proba(d['x_te'])[:, 1].astype(np.float64)\n"
            "    np.save(t['out'], probs)\n"
        )
        proc = subprocess.run(
            ["uv", "run", "--no-project", "--with", "catboost", "python", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CatBoost subprocess failed: {proc.stderr[-500:]}")

        preds: dict[str, dict[int, FloatArray]] = {}
        for ds, seed, out_p in items:
            preds.setdefault(ds, {})[seed] = np.load(out_p)
        return preds


def run_uci_modern_baselines(seeds: list[int]) -> dict[str, Any]:
    datasets = ["magic", "wine_white", "wdbc", "banknote"]
    cb_preds = _run_catboost_subprocess(datasets, seeds)
    results: dict[str, Any] = {}

    for ds in datasets:
        x_all, y_all = load_uci_dataset(ds)
        d = x_all.shape[1]
        metrics: dict[str, dict[str, list[float]]] = {}

        def rec(m: str, k: str, v: float, _m: dict[str, dict[str, list[float]]] = metrics) -> None:
            _m.setdefault(m, {}).setdefault(k, []).append(v)

        for seed in seeds:
            x_tr, y_tr, x_te, y_te = stratified_split(x_all, y_all, train_frac=0.70, seed=seed)
            for m_name, marg, base in [
                ("nsf_gaussian", "standard", "gaussian"),
                ("taf_student_t", "standard", "student_t"),
            ]:
                flow = TailFlow(
                    TailFlowConfig(
                        in_dim=d,
                        num_classes=0,
                        num_components=1,
                        num_blocks=4,
                        hidden_dim=64,
                        marginal_mode=marg,
                        base_mode=base,
                        max_epochs=35,
                        batch_size=min(256, max(32, len(x_tr) // 8)),
                        patience=8,
                        lr=3e-3,
                        seed=seed,
                    )
                ).fit(x_tr)
                nll = float(-flow.predict_all(x_te, num_samples=0).log_prob.mean().item())
                rec(m_name, "nll", nll)

            p_cb = cb_preds[ds][seed]
            rec("catboost", "roc_auc", roc_auc(y_te.astype(np.float64), p_cb))
            rec("catboost", "accuracy", float(np.mean((p_cb >= 0.5) == y_te)))
            rec("catboost", "ece", expected_calibration_error(y_te.astype(np.float64), p_cb))

        results[ds] = {
            "n": int(x_all.shape[0]),
            "dim": int(d),
            "methods": {m: {k: _mean_std(v) for k, v in ks.items()} for m, ks in metrics.items()},
        }
        print(f"[UCI Modern] Finished {ds}", flush=True)
    return results


# ---------------------------------------------------------------------------
# ETT Probabilistic Neural Baselines: PatchTST-Quantile & DeepAR (Student-t)
# ---------------------------------------------------------------------------


class _PatchTSTQuantileNet(nn.Module):
    """Channel-independent patched Transformer (Nie et al. ICLR 2023) outputting (q10, q50, q90)."""

    def __init__(self, lookback: int, horizon: int, patch_len: int = 16, stride: int = 8, d_model: int = 48) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.horizon = horizon
        n_patches = (lookback - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=96, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(n_patches * d_model, horizon * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B_uni, L) instance-normalized (RevIN-style mean/std per window)
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=1e-4)
        xn = (x - mean) / std
        patches = xn.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B, P, patch_len)
        h = self.proj(patches) + self.pos
        z = self.encoder(h).reshape(x.shape[0], -1)
        out = self.head(z).view(x.shape[0], self.horizon, 3)
        return out * std.unsqueeze(-1) + mean.unsqueeze(-1)


class _DeepARStudentTNet(nn.Module):
    """Channel-independent autoregressive LSTM (Salinas et al. IJF 2020) emitting Student-t params."""

    def __init__(self, horizon: int, hidden: int = 48) -> None:
        super().__init__()
        self.horizon = horizon
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, horizon * 3))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=1e-4)
        xn = (x - mean) / std
        _, (h_n, _) = self.lstm(xn.unsqueeze(-1))
        raw = self.head(h_n[-1]).view(x.shape[0], self.horizon, 3)
        mu = raw[..., 0] * std + mean
        scale = F.softplus(raw[..., 1]).clamp(min=1e-3, max=20.0) * std
        df = 2.1 + F.softplus(raw[..., 2])
        return mu, scale, df


def _student_t_1d_nll(y: torch.Tensor, mu: torch.Tensor, scale: torch.Tensor, df: torch.Tensor) -> torch.Tensor:
    z = (y - mu) / scale
    log_norm = (
        torch.lgamma(0.5 * (df + 1.0)) - torch.lgamma(0.5 * df) - 0.5 * torch.log(df * math.pi) - torch.log(scale)
    )
    return -(log_norm - 0.5 * (df + 1.0) * torch.log1p((z * z) / df))


def run_ett_neural_baselines() -> dict[str, Any]:
    lookback = 96
    horizons = [24, 96]
    results: dict[str, Any] = {}

    for ds_name in ["ETTh1", "ETTh2"]:
        raw = load_ett_dataset(ds_name)
        n_tot = raw.shape[0]
        n_tr = int(n_tot * 0.60)
        n_va = int(n_tot * 0.20)
        mu = raw[:n_tr].mean(axis=0)
        sd = np.maximum(raw[:n_tr].std(axis=0), 1e-6)
        norm = (raw - mu) / sd
        d_feat = raw.shape[1]

        ds_res: dict[str, Any] = {}
        for h_len in horizons:
            xh_tr, xf_tr = TailFlow.build_temporal_windows(norm[:n_tr], lookback, h_len)
            xh_va, xf_va = TailFlow.build_temporal_windows(norm[n_tr - lookback : n_tr + n_va], lookback, h_len)
            xh_te, xf_te = TailFlow.build_temporal_windows(norm[n_tr + n_va - lookback :], lookback, h_len)

            # Flatten channel-independently -> (B*D, L) & (B*D, H)
            tr_in = torch.as_tensor(xh_tr.transpose(0, 2, 1).reshape(-1, lookback), dtype=torch.float32)
            tr_tg = torch.as_tensor(xf_tr.transpose(0, 2, 1).reshape(-1, h_len), dtype=torch.float32)
            va_in = torch.as_tensor(xh_va.transpose(0, 2, 1).reshape(-1, lookback), dtype=torch.float32)
            va_tg = torch.as_tensor(xf_va.transpose(0, 2, 1).reshape(-1, h_len), dtype=torch.float32)
            te_in = torch.as_tensor(xh_te.transpose(0, 2, 1).reshape(-1, lookback), dtype=torch.float32)
            n_te = xh_te.shape[0]

            # 1. PatchTST-Quantile
            torch.manual_seed(42)
            pt_net = _PatchTSTQuantileNet(lookback, h_len)
            opt_p = torch.optim.AdamW(pt_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
            best_va = float("inf")
            best_pt: dict[str, torch.Tensor] | None = None
            qs_t = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32).view(1, 1, 3)

            for _ in range(14):
                pt_net.train()
                perm = torch.randperm(tr_in.shape[0])[: min(tr_in.shape[0], 16384)]
                for st in range(0, len(perm), 512):
                    idx = perm[st : st + 512]
                    pred = pt_net(tr_in[idx])
                    err = tr_tg[idx].unsqueeze(-1) - pred
                    loss = torch.maximum(qs_t * err, (qs_t - 1.0) * err).mean()
                    opt_p.zero_grad(set_to_none=True)
                    loss.backward()
                    opt_p.step()
                pt_net.eval()
                with torch.no_grad():
                    vp = pt_net(va_in[:4096])
                    ve = va_tg[:4096].unsqueeze(-1) - vp
                    vl = float(torch.maximum(qs_t * ve, (qs_t - 1.0) * ve).mean().item())
                if vl < best_va:
                    best_va = vl
                    best_pt = {k: v.detach().clone() for k, v in pt_net.state_dict().items()}
            if best_pt is not None:
                pt_net.load_state_dict(best_pt)
            pt_net.eval()
            with torch.no_grad():
                preds = np.concatenate([pt_net(te_in[s : s + 1024]).numpy() for s in range(0, te_in.shape[0], 1024)])
            # (n_te, D, H, 3) -> (n_te, H, D, 3)
            pq = preds.reshape(n_te, d_feat, h_len, 3).transpose(0, 2, 1, 3)
            pq = np.sort(pq, axis=-1)
            q10, q50, q90 = pq[..., 0], pq[..., 1], pq[..., 2]
            pt_res = {
                "mse": float(np.mean((q50 - xf_te) ** 2)),
                "mae": float(np.mean(np.abs(q50 - xf_te))),
                "crps": crps_empirical(np.stack((q10, q50, q90), axis=0), xf_te),
                "pinball": float(
                    (pinball_loss(xf_te, q10, 0.1) + pinball_loss(xf_te, q50, 0.5) + pinball_loss(xf_te, q90, 0.9))
                    / 3.0
                ),
            }

            # 2. DeepAR (Student-t)
            torch.manual_seed(42)
            da_net = _DeepARStudentTNet(h_len)
            opt_d = torch.optim.AdamW(da_net.parameters(), lr=2e-3, weight_decay=1e-4)
            best_da_va = float("inf")
            best_da: dict[str, torch.Tensor] | None = None
            for _ in range(14):
                da_net.train()
                perm = torch.randperm(tr_in.shape[0])[: min(tr_in.shape[0], 12288)]
                for st in range(0, len(perm), 512):
                    idx = perm[st : st + 512]
                    mu_b, sc_b, df_b = da_net(tr_in[idx])
                    loss = _student_t_1d_nll(tr_tg[idx], mu_b, sc_b, df_b).mean()
                    opt_d.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(da_net.parameters(), 3.0)
                    opt_d.step()
                da_net.eval()
                with torch.no_grad():
                    vm, vs, vd = da_net(va_in[:4096])
                    vl = float(_student_t_1d_nll(va_tg[:4096], vm, vs, vd).mean().item())
                if vl < best_da_va:
                    best_da_va = vl
                    best_da = {k: v.detach().clone() for k, v in da_net.state_dict().items()}
            if best_da is not None:
                da_net.load_state_dict(best_da)
            da_net.eval()

            mu_l, sc_l, df_l = [], [], []
            with torch.no_grad():
                for st in range(0, te_in.shape[0], 1024):
                    mb, sb, db = da_net(te_in[st : st + 1024])
                    mu_l.append(mb.numpy())
                    sc_l.append(sb.numpy())
                    df_l.append(db.numpy())
            mu_all = np.concatenate(mu_l, axis=0).reshape(n_te, d_feat, h_len).transpose(0, 2, 1)
            sc_all = np.concatenate(sc_l, axis=0).reshape(n_te, d_feat, h_len).transpose(0, 2, 1)
            df_all = np.concatenate(df_l, axis=0).reshape(n_te, d_feat, h_len).transpose(0, 2, 1)

            nll_val = float(
                _student_t_1d_nll(
                    torch.as_tensor(xf_te, dtype=torch.float32),
                    torch.as_tensor(mu_all, dtype=torch.float32),
                    torch.as_tensor(sc_all, dtype=torch.float32),
                    torch.as_tensor(df_all, dtype=torch.float32),
                )
                .sum(dim=-1)
                .mean()
                .item()
            )
            rng = np.random.default_rng(42)
            # Antithetic Student-t samples (64 pairs = 128 draws) clipped mildly only on raw extreme mean
            z_half = rng.standard_t(df=df_all[None, ...], size=(32, *mu_all.shape))
            samples = mu_all[None, ...] + sc_all[None, ...] * np.concatenate((z_half, -z_half), axis=0)
            q10_d = np.quantile(samples, 0.10, axis=0)
            q50_d = np.quantile(samples, 0.50, axis=0)
            q90_d = np.quantile(samples, 0.90, axis=0)
            # Chunked CRPS computation to keep peak RAM low
            crps_d = float(
                np.mean([crps_empirical(samples[:, s : s + 128], xf_te[s : s + 128]) for s in range(0, n_te, 128)])
            )
            da_res = {
                "mse": float(np.mean((q50_d - xf_te) ** 2)),
                "mae": float(np.mean(np.abs(q50_d - xf_te))),
                "crps": crps_d,
                "pinball": float(
                    (
                        pinball_loss(xf_te, q10_d, 0.1)
                        + pinball_loss(xf_te, q50_d, 0.5)
                        + pinball_loss(xf_te, q90_d, 0.9)
                    )
                    / 3.0
                ),
                "nll": nll_val,
            }
            ds_res[f"H={h_len}"] = {"patchtst_quantile": pt_res, "deepar_student_t": da_res}
            print(
                f"[ETT Neural] {ds_name} H={h_len} | PatchTST CRPS={pt_res['crps']:.4f} | "
                f"DeepAR CRPS={da_res['crps']:.4f} NLL={da_res['nll']:.4f}",
                flush=True,
            )
        results[ds_name] = ds_res
    return results


# ---------------------------------------------------------------------------
# Expanded 16-Dataset ADBench Classical Suite
# ---------------------------------------------------------------------------


def _deepsvdd_scores(x_tr: FloatArray, x_te: FloatArray, seed: int = 42) -> FloatArray:
    """Ruff et al. (ICML 2018) bias-free DeepSVDD one-class hypersphere detector."""
    torch.manual_seed(seed)
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-6)
    tr_t = torch.as_tensor((x_tr - mu) / sd, dtype=torch.float32)
    te_t = torch.as_tensor((x_te - mu) / sd, dtype=torch.float32)
    d = x_tr.shape[1]
    net = nn.Sequential(
        nn.Linear(d, 64, bias=False),
        nn.ReLU(),
        nn.Linear(64, 32, bias=False),
    )
    net.eval()
    with torch.no_grad():
        c = net(tr_t[: min(2048, len(tr_t))]).mean(dim=0)
        c = torch.where(c.abs() < 0.05, torch.sign(c + 1e-6) * 0.05, c)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = min(256, max(32, len(tr_t) // 8))
    net.train()
    for _ in range(25):
        perm = torch.randperm(len(tr_t))[: min(len(tr_t), 4096)]
        for st in range(0, len(perm), bs):
            idx = perm[st : st + bs]
            z = net(tr_t[idx])
            loss = ((z - c) ** 2).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        z_te = net(te_t)
        return ((z_te - c) ** 2).sum(dim=-1).numpy().astype(np.float64)


def _run_iforest_subprocess(splits: list[dict[str, Any]]) -> dict[tuple[str, int], FloatArray]:
    """Run sklearn IsolationForest across all 16 x 3 ADBench splits in one uv subprocess."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        man: list[dict[str, Any]] = []
        for item in splits:
            in_p = tmp / f"{item['ds']}_{item['seed']}.npz"
            out_p = tmp / f"{item['ds']}_{item['seed']}_if.npy"
            np.savez(in_p, x_tr=item["x_tr"], x_te=item["x_te"])
            man.append({"ds": item["ds"], "seed": item["seed"], "in": str(in_p), "out": str(out_p)})
        man_p = tmp / "man.json"
        man_p.write_text(json.dumps(man))
        script = (
            "import json, numpy as np\n"
            "from sklearn.ensemble import IsolationForest\n"
            f"for t in json.loads(open({str(man_p)!r}).read()):\n"
            "    d = np.load(t['in'])\n"
            "    clf = IsolationForest(n_estimators=200, random_state=t['seed'], n_jobs=-1)\n"
            "    clf.fit(d['x_tr'])\n"
            "    s = (-clf.score_samples(d['x_te'])).astype(np.float64)\n"
            "    np.save(t['out'], s)\n"
        )
        proc = subprocess.run(
            ["uv", "run", "--no-project", "--with", "scikit-learn", "python", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"IForest subprocess failed: {proc.stderr[-500:]}")
        return {(m["ds"], int(m["seed"])): np.load(m["out"]) for m in man}


def run_adbench_16(seeds: list[int]) -> dict[str, Any]:
    raw_splits: list[dict[str, Any]] = []
    loaded: dict[str, tuple[FloatArray, NDArray[np.int64]]] = {}
    for name in ADBENCH_16:
        x_all, y_all = _load_adbench_16(name)
        loaded[name] = (x_all, y_all)
        norm_idx = np.where(y_all == 0)[0]
        anom_idx = np.where(y_all == 1)[0]
        for seed in seeds:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(norm_idx)
            half = max(20, len(perm) // 2)
            x_tr = x_all[perm[:half]]
            x_te = np.vstack((x_all[perm[half:]], x_all[anom_idx]))
            y_te = np.concatenate((np.zeros(len(perm) - half), np.ones(len(anom_idx))))
            raw_splits.append({"ds": name, "seed": seed, "x_tr": x_tr, "x_te": x_te, "y_te": y_te})

    print(f"[ADBench-16] Running IsolationForest across {len(raw_splits)} splits...", flush=True)
    if_preds = _run_iforest_subprocess(raw_splits)

    max_d = max(v[0].shape[1] for v in loaded.values())
    print(f"[ADBench-16] Meta-fitting pure-synthetic HyperTailFlow (dim_range=(4, {max_d}))...", flush=True)
    t_mf = time.perf_counter()
    hyper = HyperTailFlow(
        HyperTailFlowConfig(
            col_dim=32, hidden_dim=64, num_blocks=3, lora_rank=8, num_reflections=4, enable_temporal=False, seed=42
        )
    ).meta_fit(synthetic_steps=180, dim_range=(4, max_d), n_sup=160, n_qry=128, seed=42)
    meta_sec = round(time.perf_counter() - t_mf, 2)

    out_ds: dict[str, Any] = {}
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for sp in raw_splits:
        by_ds.setdefault(sp["ds"], []).append(sp)

    method_means_roc: dict[str, list[float]] = {}
    method_means_pr: dict[str, list[float]] = {}

    for name in ADBENCH_16:
        x_all, y_all = loaded[name]
        ds_m: dict[str, dict[str, list[float]]] = {}

        def rec(m: str, k: str, v: float, _res: dict[str, dict[str, list[float]]] = ds_m) -> None:
            _res.setdefault(m, {}).setdefault(k, []).append(v)

        for sp in by_ds[name]:
            seed = int(sp["seed"])
            x_tr, x_te, y_te = sp["x_tr"], sp["x_te"], sp["y_te"]

            scores_map: dict[str, FloatArray] = {
                "ecod": ecod_scores(x_tr, x_te),
                "copod": copod_scores(x_tr, x_te),
                "knn_15": knn_anomaly_scores(x_tr, x_te, k=15),
                "iforest": if_preds[(name, seed)],
                "deepsvdd": _deepsvdd_scores(x_tr, x_te, seed=seed),
            }

            tf_ad = TailFlow(
                TailFlowConfig(
                    in_dim=x_all.shape[1],
                    num_classes=0,
                    num_components=3,
                    num_blocks=3,
                    hidden_dim=48,
                    marginal_mode="gpd_pit",
                    base_mode="student_t",
                    max_epochs=25,
                    batch_size=min(256, max(32, len(x_tr) // 8)),
                    patience=7,
                    lr=3e-3,
                    seed=seed,
                )
            ).fit(x_tr)
            scores_map["tailflow_unified"] = tf_ad.score_anomalies(x_te, mode="latent")

            comp_zs = hyper.compile_table(x_tr, adapt_steps=0, seed=seed)
            scores_map["hyper_zeroshot"] = hyper.predict_all(comp_zs, x_te).anomaly_score.numpy().astype(np.float64)
            comp_fs = hyper.compile_table(x_tr, adapt_steps=20, seed=seed)
            scores_map["hyper_fewshot_20"] = hyper.predict_all(comp_fs, x_te).anomaly_score.numpy().astype(np.float64)

            for m_name, s in scores_map.items():
                rec(m_name, "roc_auc", roc_auc(y_te, s))
                rec(m_name, "pr_auc", pr_auc(y_te, s))

        summary = {m: {k: _mean_std(v) for k, v in ks.items()} for m, ks in ds_m.items()}
        for m, ks in summary.items():
            method_means_roc.setdefault(m, []).append(ks["roc_auc"]["mean"])
            method_means_pr.setdefault(m, []).append(ks["pr_auc"]["mean"])

        out_ds[name] = {
            "n": int(x_all.shape[0]),
            "dim": int(x_all.shape[1]),
            "anom_rate": float(np.mean(y_all)),
            "methods": summary,
        }
        print(
            f"[ADBench-16] {name:16s} (D={x_all.shape[1]:2d}) | "
            f"TF={summary['tailflow_unified']['roc_auc']['mean']:.4f} | "
            f"ZS={summary['hyper_zeroshot']['roc_auc']['mean']:.4f} | "
            f"FS={summary['hyper_fewshot_20']['roc_auc']['mean']:.4f} | "
            f"ECOD={summary['ecod']['roc_auc']['mean']:.4f} | "
            f"IF={summary['iforest']['roc_auc']['mean']:.4f}",
            flush=True,
        )

    aggregate = {
        m: {"mean_roc_auc": float(np.mean(method_means_roc[m])), "mean_pr_auc": float(np.mean(method_means_pr[m]))}
        for m in method_means_roc
    }
    return {"meta_train_sec": meta_sec, "n_datasets": len(ADBENCH_16), "datasets": out_ds, "aggregate_mean": aggregate}


# ---------------------------------------------------------------------------
# Full 28/28 Server Machine Dataset (SMD 38D Strict Non-Point-Adjusted)
# ---------------------------------------------------------------------------


def run_smd_all_28() -> dict[str, Any]:
    smd_dir = DATA_DIR / "smd"
    machines_res: dict[str, Any] = {}
    agg_roc: dict[str, list[float]] = {}
    agg_pr: dict[str, list[float]] = {}
    agg_f1: dict[str, list[float]] = {}
    group_roc: dict[str, dict[str, list[float]]] = {}
    group_pr: dict[str, dict[str, list[float]]] = {}

    for m in SMD_28:
        t0 = time.time()
        tr_p = _download(f"{SMD_BASE_URL}train/{m}.txt", smd_dir / "train" / f"{m}.txt")
        te_p = _download(f"{SMD_BASE_URL}test/{m}.txt", smd_dir / "test" / f"{m}.txt")
        lb_p = _download(f"{SMD_BASE_URL}test_label/{m}.txt", smd_dir / "test_label" / f"{m}.txt")

        train = np.loadtxt(tr_p, delimiter=",", dtype=np.float64)
        test = np.loadtxt(te_p, delimiter=",", dtype=np.float64)
        labels = np.loadtxt(lb_p, dtype=np.float64).reshape(-1)

        mu = train.mean(axis=0)
        sd = np.maximum(train.std(axis=0), 1e-4)
        tr_n = (train - mu) / sd
        te_n = (test - mu) / sd
        l2_tr = np.linalg.norm(tr_n, axis=1)
        l2_te = np.linalg.norm(te_n, axis=1)

        s_z = _rolling_zscore_max(tr_n, te_n, window=1000)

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

        # Fit TailFlow on uniformly strided training slice if huge so 28 machines stay fast on CPU
        tr_fit = tr_n[-8000:] if len(tr_n) > 8000 else tr_n
        tf_smd = TailFlow(
            TailFlowConfig(
                in_dim=train.shape[1],
                num_classes=0,
                num_components=3,
                num_blocks=2,
                hidden_dim=48,
                lookback=16,
                horizon=1,
                ma_kernel=9,
                marginal_mode="gpd_pit",
                base_mode="student_t",
                locator_epochs=10,
                max_epochs=10,
                batch_size=1024,
                patience=5,
                lr=2e-3,
                seed=42,
            )
        ).fit(tr_fit)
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
        grp = m.rsplit("-", 1)[0]
        for method, score in [
            ("rolling_zscore_max", s_z),
            ("jcube_rolling_evt_noex", s_evt_noex),
            ("jcube_rolling_evt_spot", s_evt_spot),
            ("tailflow_nll", seq_out["raw_nll"]),
            ("tailflow_spot_evt", seq_out["evt_bits"]),
        ]:
            ra = roc_auc(labels, score)
            pa = pr_auc(labels, score)
            bf = best_f1_score(labels, score)
            m_res[method] = {"roc_auc": ra, "pr_auc": pa, "best_f1": bf}
            agg_roc.setdefault(method, []).append(ra)
            agg_pr.setdefault(method, []).append(pa)
            agg_f1.setdefault(method, []).append(bf)
            group_roc.setdefault(grp, {}).setdefault(method, []).append(ra)
            group_pr.setdefault(grp, {}).setdefault(method, []).append(pa)

        machines_res[m] = {"n_test": int(len(labels)), "anom_rate": float(np.mean(labels)), "methods": m_res}
        print(
            f"[SMD-28] {m:12s} | z={m_res['rolling_zscore_max']['pr_auc']:.4f} | "
            f"evt={m_res['jcube_rolling_evt_noex']['pr_auc']:.4f} | "
            f"TF={m_res['tailflow_nll']['roc_auc']:.4f}/{m_res['tailflow_nll']['pr_auc']:.4f} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )

    agg = {
        method: {
            "mean_roc_auc": float(np.mean(agg_roc[method])),
            "mean_pr_auc": float(np.mean(agg_pr[method])),
            "mean_best_f1": float(np.mean(agg_f1[method])),
        }
        for method in agg_roc
    }
    by_group = {
        grp: {
            method: {
                "mean_roc_auc": float(np.mean(group_roc[grp][method])),
                "mean_pr_auc": float(np.mean(group_pr[grp][method])),
            }
            for method in group_roc[grp]
        }
        for grp in sorted(group_roc.keys())
    }
    return {"n_machines": len(SMD_28), "machines": machines_res, "by_group": by_group, "aggregate_mean": agg}


def main() -> None:
    t0 = time.time()
    seeds = [42, 43, 44]
    uci_mod = run_uci_modern_baselines(seeds)
    ett_neural = run_ett_neural_baselines()
    adbench_16 = run_adbench_16(seeds)
    smd_28 = run_smd_all_28()

    report = {
        "protocol": {"seeds": seeds, "total_elapsed_sec": round(time.time() - t0, 2)},
        "uci_modern_baselines": uci_mod,
        "ett_neural_baselines": ett_neural,
        "adbench_16": adbench_16,
        "smd_28": smd_28,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False))

    print("\n=== PEER REVIEW EXPANSION SUMMARY ===")
    print("UCI Modern:", {k: {m: v["methods"][m] for m in v["methods"]} for k, v in uci_mod.items()})
    print("ADBench-16 Mean:", json.dumps(adbench_16["aggregate_mean"], indent=2))
    print("SMD-28 Mean:", json.dumps(smd_28["aggregate_mean"], indent=2))
    print(f"Saved -> {OUT_JSON} (elapsed={time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
