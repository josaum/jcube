"""Single-hospital probe — chronological, admission-time leakage-aware evaluation."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from event_jepa_cube.evaluation import chronological_entity_split

try:
    import modal
except ImportError:
    from event_jepa_cube.train_local import _install_modal_stub

    _install_modal_stub()
    import modal

scale_app = modal.App("jcube-probe-hospital")
cache_volume = modal.Volume.from_name("jepa-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("jcube-data", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch>=2.6", "numpy>=2.0", "pyarrow>=23.0.1", "duckdb>=2.0", "scipy>=1.10", "lightgbm>=4.0"
)

#: Mutable post-discharge or post-admission outcome predicates that MUST be excluded
#: from admission-time causal graphs (`TD-009`, `INV-007`).
POST_ADMISSION_LEAK_PREDICATES: frozenset[str] = frozenset(
    {
        "HAS_FINAL_MONITORAMENTO_VIA_agg_tb_capta_internacao_cain",
        "HAS_SAIDA_VIA_agg_tb_capta_internacao_cain",
        "HAS_PREST_ALTA_VIA_agg_tb_capta_internacao_cain",
        "HAS_NEGATIVA_BL_VIA_agg_tb_capta_internacao_cain",
        "HAS_LOGIN_FEEDBACK_VIA_agg_tb_capta_internacao_cain",
        "HAS_TIPO_PLANO_TERAPEUTICO_VIA_agg_tb_capta_internacao_cain",
        "HAS_TIPO_CURATIVO_VIA_agg_tb_capta_internacao_cain",
        "HAS_TIPO_GRAU_CONSCIENCIA_VIA_agg_tb_capta_internacao_cain",
        "HAS_PACOTE_VIA_agg_tb_capta_internacao_cain",
        "HAS_OBJETO_LIMINAR_VIA_agg_tb_capta_internacao_cain",
        "HAS_TIPO_RECURSO_VIA_agg_tb_capta_internacao_cain",
        "HAS_LOGIN_CENSO_VIA_agg_tb_capta_internacao_cain",
        "HAS_GRAU_DEPENDENCIA_NAT_VIA_agg_tb_capta_internacao_cain",
    }
)


def roc_auc_exact(y_true: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
    """Compute exact Mann-Whitney / rank-based ROC-AUC with tie handling (zero sklearn)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(s):
        raise ValueError(f"y_true and scores must have equal length, got {len(y)} vs {len(s)}")
    if len(y) == 0 or not (bool(np.all(np.isfinite(y))) and bool(np.all(np.isfinite(s)))):
        return float("nan")
    pos = y > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def pr_auc_exact(y_true: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
    """Compute exact step-wise average precision (PR-AUC) with tie handling (zero sklearn)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(s):
        raise ValueError(f"y_true and scores must have equal length, got {len(y)} vs {len(s)}")
    if len(y) == 0 or not (bool(np.all(np.isfinite(y))) and bool(np.all(np.isfinite(s)))):
        return float("nan")
    pos_total = int(np.sum(y > 0.5))
    if pos_total == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_ord = (y[order] > 0.5).astype(np.float64)
    s_ord = s[order]
    # Group exact score ties together before computing step precision/recall.
    change_idx = np.flatnonzero(s_ord[1:] != s_ord[:-1]) + 1
    group_ends = np.append(change_idx, len(s_ord))
    tp = np.cumsum(y_ord)[group_ends - 1]
    fp = group_ends - tp
    recall = tp / float(pos_total)
    precision = tp / np.maximum(tp + fp, 1.0)
    prev_recall = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - prev_recall) * precision))


def paired_bootstrap_ci(
    y_true: NDArray[np.float64],
    pred_a: NDArray[np.float64],
    pred_b: NDArray[np.float64] | None,
    metric_fn: Callable[[NDArray[np.float64], NDArray[np.float64]], float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute point estimate and paired percentile 95% CI (for `metric(a)` or `metric(a) - metric(b)`)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    a = np.asarray(pred_a, dtype=np.float64).reshape(-1)
    b = np.asarray(pred_b, dtype=np.float64).reshape(-1) if pred_b is not None else None
    n = len(y)
    point_a = float(metric_fn(y, a))
    point = point_a if b is None else float(point_a - float(metric_fn(y, b)))

    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        va = float(metric_fn(y[idx], a[idx]))
        if not math.isfinite(va):
            continue
        if b is None:
            draws.append(va)
        else:
            vb = float(metric_fn(y[idx], b[idx]))
            if math.isfinite(vb):
                draws.append(va - vb)

    if not draws:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "n_valid_draws": 0.0}
    arr = np.asarray(draws, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_valid_draws": float(len(draws)),
    }


def _fit_predict_linear_cls(
    x_tr: NDArray[np.float64],
    y_tr: NDArray[np.float64],
    x_te: NDArray[np.float64],
    *,
    l2: float = 1.0,
    max_iter: int = 50,
) -> NDArray[np.float64]:
    """Deterministic L2-regularized Newton-IRLS logistic regression (zero sklearn/lightgbm)."""
    mu = np.mean(x_tr, axis=0, keepdims=True)
    sd = np.where(np.std(x_tr, axis=0, keepdims=True) > 1e-8, np.std(x_tr, axis=0, keepdims=True), 1.0)
    z_tr = np.hstack([np.ones((len(x_tr), 1), dtype=np.float64), (x_tr - mu) / sd])
    z_te = np.hstack([np.ones((len(x_te), 1), dtype=np.float64), (x_te - mu) / sd])
    d = z_tr.shape[1]
    w = np.zeros(d, dtype=np.float64)
    reg = np.diag([0.0] + [l2] * (d - 1))
    for _ in range(max_iter):
        logits = np.clip(z_tr @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = z_tr.T @ (p - y_tr) + reg @ w
        weights = np.clip(p * (1.0 - p), 1e-6, 0.25)
        hess = (z_tr.T * weights) @ z_tr + reg + 1e-6 * np.eye(d)
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z_te @ w, -30.0, 30.0))), dtype=np.float64)


def _fit_predict_linear_reg(
    x_tr: NDArray[np.float64],
    y_tr: NDArray[np.float64],
    x_te: NDArray[np.float64],
    *,
    l2: float = 1.0,
) -> NDArray[np.float64]:
    """Deterministic log1p L2-regularized Ridge regression (zero sklearn/lightgbm)."""
    mu = np.mean(x_tr, axis=0, keepdims=True)
    sd = np.where(np.std(x_tr, axis=0, keepdims=True) > 1e-8, np.std(x_tr, axis=0, keepdims=True), 1.0)
    z_tr = np.hstack([np.ones((len(x_tr), 1), dtype=np.float64), (x_tr - mu) / sd])
    z_te = np.hstack([np.ones((len(x_te), 1), dtype=np.float64), (x_te - mu) / sd])
    d = z_tr.shape[1]
    reg = np.diag([0.0] + [l2] * (d - 1))
    target = np.log1p(np.maximum(y_tr, 0.0))
    w = np.linalg.solve(z_tr.T @ z_tr + reg + 1e-6 * np.eye(d), z_tr.T @ target)
    return np.asarray(np.expm1(np.clip(z_te @ w, -10.0, 15.0)), dtype=np.float64)


def evaluate_admission_probe(
    entity_ids: Sequence[str],
    admission_times: Sequence[float],
    labels: Sequence[float],
    embeddings_by_id: Mapping[str, NDArray[np.float64]],
    *,
    task: str = "classification",
    backend: str = "auto",
    train_fraction: float = 0.8,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a chronological probe over keyed admission embeddings with bootstrap 95% CIs."""
    if backend not in ("auto", "lightgbm", "linear"):
        raise ValueError(f"Unsupported backend: {backend!r} (expected 'auto', 'lightgbm', or 'linear')")

    use_lgb = False
    lgb_mod: Any = None
    if backend in ("auto", "lightgbm"):
        try:
            import lightgbm as lgb_imported

            lgb_mod = lgb_imported
            use_lgb = True
        except ImportError:
            if backend == "lightgbm":
                raise

    matched_ids: list[str] = []
    matched_times: list[float] = []
    matched_labels: dict[str, float] = {}
    matched_embs: dict[str, NDArray[np.float64]] = {}
    for eid, ts, y in zip(entity_ids, admission_times, labels, strict=True):
        if eid in embeddings_by_id and math.isfinite(float(ts)) and math.isfinite(float(y)):
            vec = np.asarray(embeddings_by_id[eid], dtype=np.float64)
            if vec.ndim != 1 or vec.size == 0 or not bool(np.all(np.isfinite(vec))):
                raise ValueError(f"Non-finite or invalid embedding vector for entity {eid!r}")
            matched_ids.append(eid)
            matched_times.append(float(ts))
            matched_labels[eid] = float(y)
            matched_embs[eid] = vec

    if len(matched_ids) < 20:
        raise ValueError(f"Need at least 20 matched admissions for causal probe, got {len(matched_ids)}")

    train_ids, test_ids, split_time = chronological_entity_split(
        matched_ids, matched_times, train_fraction=train_fraction
    )
    x_tr = np.vstack([matched_embs[eid] for eid in train_ids]).astype(np.float64)
    y_tr = np.asarray([matched_labels[eid] for eid in train_ids], dtype=np.float64)
    x_te = np.vstack([matched_embs[eid] for eid in test_ids]).astype(np.float64)
    y_te = np.asarray([matched_labels[eid] for eid in test_ids], dtype=np.float64)

    if task == "classification":
        if use_lgb:
            dtrain = lgb_mod.Dataset(x_tr, label=y_tr.astype(np.float64))
            booster = lgb_mod.train(
                {
                    "objective": "binary",
                    "learning_rate": 0.05,
                    "max_depth": 6,
                    "num_leaves": 31,
                    "is_unbalance": True,
                    "seed": seed,
                    "verbosity": -1,
                    "n_jobs": -1,
                },
                dtrain,
                num_boost_round=250,
            )
            preds = np.asarray(booster.predict(x_te), dtype=np.float64)
        else:
            preds = _fit_predict_linear_cls(x_tr, y_tr, x_te)
        return {
            "task": "classification",
            "backend": "lightgbm" if use_lgb else "linear",
            "n_train": len(train_ids),
            "n_test": len(test_ids),
            "split_time": split_time,
            "pos_rate_test": float(np.mean(y_te > 0.5)),
            "roc_auc": paired_bootstrap_ci(y_te, preds, None, roc_auc_exact, n_bootstrap=n_bootstrap, seed=seed),
            "pr_auc": paired_bootstrap_ci(y_te, preds, None, pr_auc_exact, n_bootstrap=n_bootstrap, seed=seed),
            "test_ids": test_ids,
            "y_test": y_te,
            "preds": preds,
        }

    if task == "regression":
        if use_lgb:
            dtrain = lgb_mod.Dataset(x_tr, label=np.log1p(np.maximum(y_tr, 0.0)))
            booster = lgb_mod.train(
                {
                    "objective": "regression",
                    "learning_rate": 0.05,
                    "max_depth": 6,
                    "num_leaves": 31,
                    "seed": seed,
                    "verbosity": -1,
                    "n_jobs": -1,
                },
                dtrain,
                num_boost_round=250,
            )
            preds = np.expm1(np.asarray(booster.predict(x_te), dtype=np.float64))
        else:
            preds = _fit_predict_linear_reg(x_tr, y_tr, x_te)
        mae_fn = lambda yt, yp: float(np.mean(np.abs(yt - yp)))  # noqa: E731
        r2_fn = lambda yt, yp: float(1.0 - np.sum((yt - yp) ** 2) / max(float(np.sum((yt - np.mean(yt)) ** 2)), 1e-12))  # noqa: E731
        p90_thr = float(np.quantile(y_tr, 0.90))
        y_te_p90 = (y_te > p90_thr).astype(np.float64)
        return {
            "task": "regression",
            "backend": "lightgbm" if use_lgb else "linear",
            "n_train": len(train_ids),
            "n_test": len(test_ids),
            "split_time": split_time,
            "p90_threshold_train": p90_thr,
            "mae": paired_bootstrap_ci(y_te, preds, None, mae_fn, n_bootstrap=n_bootstrap, seed=seed),
            "r2": paired_bootstrap_ci(y_te, preds, None, r2_fn, n_bootstrap=n_bootstrap, seed=seed),
            "extreme_p90_auc": paired_bootstrap_ci(
                y_te_p90, preds, None, roc_auc_exact, n_bootstrap=n_bootstrap, seed=seed
            ),
            "test_ids": test_ids,
            "y_test": y_te,
            "preds": preds,
        }

    raise ValueError(f"Unsupported probe task: {task!r} (expected 'classification' or 'regression')")


@scale_app.function(
    volumes={"/cache": cache_volume, "/data": data_volume},
    image=image,
    memory=16384,
    cpu=4,
    timeout=3600,
)
def run_hospital_probes(
    hospital: str = "GHO-BRADESCO",
    *,
    chronological: bool = True,
    causal_graph_verified: bool = False,
) -> None:
    import time

    import duckdb
    import lightgbm as lgb
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import torch

    cache_volume.reload()
    data_volume.reload()

    GRAPH = "/data/jcube_graph_v6.parquet"
    DB = "/data/aggregated_fixed_union.db"

    # Find the latest hospital checkpoint
    hospital_safe = hospital.replace("/", "_").replace(" ", "_")
    hospital_dir = f"/cache/tkg-v6-{hospital_safe}"
    weights_candidates = [
        f"{hospital_dir}/node_embeddings.pt",
        f"{hospital_dir}/node_emb_epoch_4.pt",
        f"{hospital_dir}/node_emb_epoch_3.pt",
    ]
    # Also check if BRADESCO wrote to tkg-v6 directly (the bug)
    for i in range(10, 0, -1):
        weights_candidates.append(f"/cache/tkg-v6/node_emb_epoch_{i}.pt")
    weights_candidates.append("/cache/tkg-v6/node_embeddings.pt")

    WEIGHTS = None
    for w in weights_candidates:
        if os.path.exists(w):
            size_gb = os.path.getsize(w) / 1e9
            # BRADESCO weights should be ~1.4 GB, not 16.8 GB
            if size_gb < 5.0:  # single-hospital
                WEIGHTS = w
                break

    if not WEIGHTS:
        print(f"ERROR: No single-hospital weights found for {hospital}")
        return

    print("=" * 60)
    print(f"JCUBE SINGLE-HOSPITAL PROBE: {hospital}")
    print(f"Weights: {WEIGHTS} ({os.path.getsize(WEIGHTS) / 1e9:.1f} GB)")
    print(f"Split mode: {'chronological (DH_ADMISSAO_HOSP)' if chronological else 'random (NON-CAUSAL)'}")
    if not causal_graph_verified:
        print(
            "WARNING [NON-CAUSAL CAVEAT]: Embeddings were not verified as admission-time "
            "truncated (`truncate_graph_at_cutoffs`); treat downstream AUC/MAE as leaked upper bounds."
        )
    print("=" * 60)

    # 1. Load filtered graph vocab
    print("\n[1] Loading filtered graph vocabulary...")
    t0 = time.time()
    table = pq.read_table(GRAPH)
    mask_s = pc.match_substring(table.column("subject_id"), hospital)
    mask_o = pc.match_substring(table.column("object_id"), hospital)
    table = table.filter(pc.or_(mask_s, mask_o))
    print(f"  {table.num_rows:,} edges for {hospital}")

    all_nodes = pa.chunked_array(table.column("subject_id").chunks + table.column("object_id").chunks)
    unique_nodes = pc.unique(all_nodes)
    node_names = unique_nodes.to_numpy(zero_copy_only=False).astype(object)
    print(f"  {len(node_names):,} nodes in {time.time() - t0:.1f}s")

    # 2. Load embeddings
    print("\n[2] Loading embeddings...")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if isinstance(state, torch.Tensor):
        embeddings = state.float().numpy()
    elif isinstance(state, dict) and "weight" in state:
        embeddings = state["weight"].float().numpy()
    else:
        embeddings = list(state.values())[0].float().numpy()
    print(f"  Shape: {embeddings.shape}")

    assert len(node_names) == embeddings.shape[0], f"Mismatch: {len(node_names)} names vs {embeddings.shape[0]} vectors"

    dim = embeddings.shape[1]

    # 3. Entity type index
    print("\n[3] Building entity type index...")
    type_map: dict[str, list[int]] = {}
    for i, name in enumerate(node_names):
        s = str(name)
        # Parse: GHO-BRADESCO/ID_CD_INTERNACAO_123 -> INTERNACAO
        if "/ID_CD_" in s:
            etype = s.split("/ID_CD_")[1].split("_")[0]
        elif "ID_CD_" in s:
            etype = s.split("ID_CD_")[1].split("_")[0]
        else:
            etype = "OTHER"
        if etype not in type_map:
            type_map[etype] = []
        type_map[etype].append(i)

    print(f"  {len(type_map)} entity types")
    for etype in sorted(type_map, key=lambda x: -len(type_map[x]))[:10]:
        print(f"    {etype}: {len(type_map[etype]):,}")

    # 4. Type coherence
    print(f"\n[PROBE A] TYPE COHERENCE — {hospital}")
    inter_centroids = []
    for etype, indices in sorted(type_map.items(), key=lambda x: -len(x[1]))[:20]:
        if len(indices) < 10:
            continue
        idx = np.array(indices[:10000])
        vecs = embeddings[idx]
        centroid = vecs.mean(axis=0, keepdims=True)
        dists = np.linalg.norm(vecs - centroid, axis=1)
        intra = dists.mean()
        inter_centroids.append(centroid[0])
        print(f"  {etype:25s} n={len(indices):>8,}  intra_dist={intra:.4f}")

    if len(inter_centroids) > 1:
        centroids = np.array(inter_centroids)
        from scipy.spatial.distance import pdist

        inter = pdist(centroids).mean()
        print(f"\n  Avg inter-type centroid distance: {inter:.4f}")

    # 5. Anomaly detection
    print(f"\n[PROBE B] ANOMALY DETECTION — INTERNACAO ({hospital})")
    if "INTERNACAO" in type_map:
        idx = np.array(type_map["INTERNACAO"])
        vecs = embeddings[idx]
        centroid = vecs.mean(axis=0, keepdims=True)
        dists = np.linalg.norm(vecs - centroid, axis=1)
        mean_d, std_d = dists.mean(), max(dists.std(), 1e-8)
        z_scores = (dists - mean_d) / std_d
        top10 = np.argsort(-z_scores)[:10]
        print(f"  {len(idx):,} admissions, mean_dist={mean_d:.4f}, std={std_d:.4f}")
        for _rank, i in enumerate(top10):
            print(f"    {node_names[idx[i]]:50s} z={z_scores[i]:.2f}")

    # 6. Glosa prediction (chronological by admission timestamp)
    print(f"\n[PROBE C] GLOSA — LightGBM ({hospital})")
    con = duckdb.connect(DB, read_only=True)
    node_to_idx = {str(n): i for i, n in enumerate(node_names)}

    try:
        rows = con.execute(
            """
            WITH adm AS (
                SELECT ID_CD_INTERNACAO, EPOCH(MIN(DH_ADMISSAO_HOSP)) AS t_adm
                FROM agg_tb_capta_internacao_cain
                WHERE source_db = ? AND DH_ADMISSAO_HOSP IS NOT NULL
                GROUP BY ID_CD_INTERNACAO
            )
            SELECT CAST(f.ID_CD_INTERNACAO AS VARCHAR) AS iid,
                   MAX(CASE WHEN f.FL_GLOSA = 'S' THEN 1 ELSE 0 END) AS has_glosa,
                   COALESCE(MAX(a.t_adm), EPOCH(MIN(f.DH_CADASTRO))) AS t_adm
            FROM agg_tb_fatura_fatu f
            LEFT JOIN adm a ON f.ID_CD_INTERNACAO = a.ID_CD_INTERNACAO
            WHERE f.source_db = ? AND f.ID_CD_INTERNACAO IS NOT NULL
            GROUP BY f.ID_CD_INTERNACAO
            """,
            [hospital, hospital],
        ).fetchall()

        keys, times, y_list = [], [], []
        emb_by_key: dict[str, NDArray[np.float64]] = {}
        for iid, glosa, t_adm in rows:
            key = f"{hospital}/ID_CD_INTERNACAO_{iid}"
            if key in node_to_idx and t_adm is not None and math.isfinite(float(t_adm)):
                keys.append(key)
                times.append(float(t_adm))
                y_list.append(float(glosa))
                emb_by_key[key] = embeddings[node_to_idx[key]].astype(np.float64)

        y = np.asarray(y_list, dtype=np.float64)
        glosa_pct = f"{100 * y.mean():.1f}%" if len(y) > 0 else "n/a"
        print(f"  Dataset: {len(keys):,} admissions, {int(y.sum()):,} with glosa ({glosa_pct})")

        if len(keys) > 100 and y.sum() > 10 and (len(y) - y.sum()) > 10:
            if chronological:
                res_c = evaluate_admission_probe(keys, times, y_list, emb_by_key, task="classification")
                auc_ci = res_c["roc_auc"]
                print(
                    f"  Chronological ROC-AUC: {auc_ci['point']:.4f} [{auc_ci['ci_low']:.4f}, {auc_ci['ci_high']:.4f}]"
                )
            else:
                rng = np.random.default_rng(42)
                perm = rng.permutation(len(keys))
                cut = int(0.8 * len(keys))
                x_all = np.vstack([emb_by_key[k] for k in keys])
                dtrain_rand = lgb.Dataset(x_all[perm[:cut]], label=y[perm[:cut]].astype(np.float64))
                booster_rand = lgb.train(
                    {
                        "objective": "binary",
                        "learning_rate": 0.05,
                        "max_depth": 6,
                        "num_leaves": 31,
                        "is_unbalance": True,
                        "seed": 42,
                        "verbosity": -1,
                        "n_jobs": -1,
                    },
                    dtrain_rand,
                    num_boost_round=300,
                )
                probs = np.asarray(booster_rand.predict(x_all[perm[cut:]]), dtype=np.float64)
                print(f"  Random ROC-AUC (NON-CAUSAL): {roc_auc_exact(y[perm[cut:]], probs):.4f}")
        else:
            print("  Not enough data for LightGBM")
    except Exception as e:
        print(f"  Error: {e}")

    # 7. LOS prediction (chronological by admission timestamp; finalized stays only)
    print(f"\n[PROBE D] LOS — LightGBM ({hospital})")
    try:
        rows = con.execute(
            """
            SELECT CAST(ID_CD_INTERNACAO AS VARCHAR) AS iid,
                   DATEDIFF('day', DH_ADMISSAO_HOSP, DH_FINALIZACAO) AS los,
                   EPOCH(DH_ADMISSAO_HOSP) AS t_adm
            FROM agg_tb_capta_internacao_cain
            WHERE source_db = ?
              AND DH_ADMISSAO_HOSP IS NOT NULL
              AND DH_FINALIZACAO IS NOT NULL
              AND DATEDIFF('day', DH_ADMISSAO_HOSP, DH_FINALIZACAO) BETWEEN 1 AND 365
            """,
            [hospital],
        ).fetchall()

        seen_los: set[str] = set()
        keys_l, times_l, y_list_l = [], [], []
        emb_by_key_l: dict[str, NDArray[np.float64]] = {}
        for iid, los, t_adm in rows:
            key = f"{hospital}/ID_CD_INTERNACAO_{iid}"
            if key in node_to_idx and key not in seen_los and t_adm is not None and math.isfinite(float(t_adm)):
                seen_los.add(key)
                keys_l.append(key)
                times_l.append(float(t_adm))
                y_list_l.append(float(los))
                emb_by_key_l[key] = embeddings[node_to_idx[key]].astype(np.float64)

        y_l = np.asarray(y_list_l, dtype=np.float64)
        med_str = f"{np.median(y_l):.0f}d" if len(y_l) > 0 else "n/a"
        print(f"  Dataset: {len(keys_l):,} finalized admissions, median LOS={med_str}")

        if len(keys_l) > 100:
            if chronological:
                res_r = evaluate_admission_probe(keys_l, times_l, y_list_l, emb_by_key_l, task="regression")
                mae_ci = res_r["mae"]
                r2_ci = res_r["r2"]
                y_te = res_r["y_test"]
                preds = res_r["preds"]
                print(f"  Chronological R²  = {r2_ci['point']:.4f} [{r2_ci['ci_low']:.4f}, {r2_ci['ci_high']:.4f}]")
                print(f"  Chronological MAE = {mae_ci['point']:.2f}d [{mae_ci['ci_low']:.2f}, {mae_ci['ci_high']:.2f}]")
            else:
                rng_r = np.random.default_rng(42)
                perm_r = rng_r.permutation(len(keys_l))
                cut_r = int(0.8 * len(keys_l))
                x_all_l = np.vstack([emb_by_key_l[k] for k in keys_l])
                dtrain_l = lgb.Dataset(x_all_l[perm_r[:cut_r]], label=np.log1p(y_l[perm_r[:cut_r]]))
                booster_l = lgb.train(
                    {
                        "objective": "regression",
                        "learning_rate": 0.05,
                        "max_depth": 6,
                        "num_leaves": 31,
                        "seed": 42,
                        "verbosity": -1,
                        "n_jobs": -1,
                    },
                    dtrain_l,
                    num_boost_round=300,
                )
                y_te = y_l[perm_r[cut_r:]]
                preds = np.expm1(
                    np.clip(np.asarray(booster_l.predict(x_all_l[perm_r[cut_r:]]), dtype=np.float64), 0, 10)
                )
                ss_res = float(np.sum((y_te - preds) ** 2))
                ss_tot = float(np.sum((y_te - float(np.mean(y_te))) ** 2))
                r2_rand = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                mae_rand = float(np.mean(np.abs(y_te - preds)))
                print(f"  Random R²  (NON-CAUSAL) = {r2_rand:.4f}")
                print(f"  Random MAE (NON-CAUSAL) = {mae_rand:.2f}d")

            for label, lo, hi in [
                ("Short 1-3d", 1, 3),
                ("Medium 4-14d", 4, 14),
                ("Long 15-60d", 15, 60),
                ("Extended 60+d", 60, 365),
            ]:
                mask = (y_te >= lo) & (y_te <= hi)
                if mask.sum() > 0:
                    bucket_mae = float(np.mean(np.abs(y_te[mask] - preds[mask])))
                    print(f"    {label:15s}: n={int(mask.sum()):>5,}  MAE={bucket_mae:.1f}d")
        else:
            print("  Not enough data")
    except Exception as e:
        print(f"  Error: {e}")

    # 8. Isotropy
    print(f"\n[PROBE E] ISOTROPY ({hospital})")
    rng_iso = np.random.default_rng(42)
    sample_idx = rng_iso.choice(len(embeddings), min(50000, len(embeddings)), replace=False)
    sample = embeddings[sample_idx]
    var_per_dim = sample.var(axis=0)
    iso = var_per_dim.min() / max(var_per_dim.max(), 1e-12)
    active = (var_per_dim > 0.01 * var_per_dim.max()).sum()
    print(f"  Isotropy: {iso:.4f}")
    print(f"  Active dims: {active}/{dim}")

    # 9. Semantic search
    print(f"\n[PROBE F] SEMANTIC SEARCH ({hospital})")
    if "INTERNACAO" in type_map and len(type_map["INTERNACAO"]) > 5:
        query_idx = type_map["INTERNACAO"][0]
        query_vec = embeddings[query_idx].reshape(1, -1)
        intern_idx = np.array(type_map["INTERNACAO"])
        intern_vecs = embeddings[intern_idx]
        nq = np.linalg.norm(query_vec).clip(min=1e-8)
        ni = np.linalg.norm(intern_vecs, axis=1).clip(min=1e-8)
        sims = (intern_vecs @ query_vec.T).squeeze() / (ni * nq)
        top5 = np.argsort(-sims)[1:6]
        print(f"  Query: {node_names[query_idx]}")
        for i in top5:
            print(f"    {node_names[intern_idx[i]]:50s} sim={sims[i]:.4f}")

    con.close()
    print(f"\n{'=' * 60}")
    print("PROBES COMPLETE")
    print(f"{'=' * 60}")


@scale_app.local_entrypoint()
def main() -> None:
    run_hospital_probes.remote(hospital="GHO-BRADESCO")
