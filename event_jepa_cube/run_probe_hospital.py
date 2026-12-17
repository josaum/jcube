"""Single-hospital probe — chronological, admission-time leakage-aware evaluation."""

from __future__ import annotations

import math
import os

import numpy as np
from numpy.typing import NDArray

from event_jepa_cube.evaluation import (
    evaluate_temporal_probe,
    paired_bootstrap_ci,
    pr_auc_exact,
    roc_auc_exact,
)

__all__ = [
    "POST_ADMISSION_LEAK_PREDICATES",
    "evaluate_admission_probe",
    "evaluate_temporal_probe",
    "paired_bootstrap_ci",
    "pr_auc_exact",
    "roc_auc_exact",
    "run_hospital_probes",
]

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


evaluate_admission_probe = evaluate_temporal_probe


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
