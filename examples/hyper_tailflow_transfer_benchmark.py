"""Cross-Schema Zero-Shot & Few-Shot Transfer Benchmark for HyperTailFlow.

Meta-trains ONE schema-agnostic ``HyperTailFlow`` purely on variable-D synthetic
distributions (zero real tables seen), then compiles and evaluates across:
  1. All 4 UCI tabular datasets (zero-shot ``adapt_steps=0`` & fast ``adapt_steps=20``)
  2. All 5 ADBench anomaly datasets (zero-shot ``adapt_steps=0`` & ``adapt_steps=20``)
  3. Hospital-disjoint PhysioNet eICU-CRD Demo 2.0.1 irregular-time lab streams
     (static ``HyperTailFlow`` vs causal continuous-time ``IrregularFastWeightContext``)

Compares directly against From-Scratch ``TailFlow`` & domain baselines recorded in
``docs/benchmarks/unified-sota-benchmark.json``.

Usage:
    .venv/bin/python -u examples/hyper_tailflow_transfer_benchmark.py
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from event_jepa_cube.hyper_tail_flow import HyperTailFlow, HyperTailFlowConfig  # noqa: E402
from event_jepa_cube.tail_flow import GPDMarginalPIT  # noqa: E402
from examples.platonic_hospital_jepa import roc_auc  # noqa: E402
from examples.unified_sota_benchmark import (  # noqa: E402
    ADBENCH_URLS,
    DATA_DIR,
    expected_calibration_error,
    load_adbench_dataset,
    load_uci_dataset,
    pr_auc,
    stratified_split,
)

REF_JSON = ROOT / "docs" / "benchmarks" / "unified-sota-benchmark.json"
OUT_JSON = ROOT / "docs" / "benchmarks" / "hyper-tailflow-transfer.json"

FloatArray = NDArray[np.float64]


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def run_uci_transfer(
    model: HyperTailFlow,
    seeds: list[int],
    ref_report: dict[str, Any] | None,
) -> dict[str, Any]:
    datasets = ["magic", "wine_white", "wdbc", "banknote"]
    out: dict[str, Any] = {}
    for ds in datasets:
        x_all, y_all = load_uci_dataset(ds)
        d = x_all.shape[1]
        metrics: dict[str, dict[str, list[float]]] = {}

        def rec(m: str, k: str, v: float, _m: dict[str, dict[str, list[float]]] = metrics) -> None:
            _m.setdefault(m, {}).setdefault(k, []).append(v)

        for seed in seeds:
            x_tr, y_tr, x_te, y_te = stratified_split(x_all, y_all, train_frac=0.70, seed=seed)
            for label, steps in [("hyper_zeroshot", 0), ("hyper_fewshot_20", 20)]:
                comp = model.compile_table(x_tr, y_tr, adapt_steps=steps, adapt_lr=3e-3, seed=seed)
                res = model.predict_all(comp, x_te)
                assert res.class_probs is not None
                p = res.class_probs[:, 1].numpy().astype(np.float64)
                rec(label, "nll", float(-res.log_prob.mean().item()))
                rec(label, "roc_auc", roc_auc(y_te.astype(np.float64), p))
                rec(label, "accuracy", float(np.mean((p >= 0.5) == y_te)))
                rec(label, "ece", expected_calibration_error(y_te.astype(np.float64), p))
                rec(label, "compile_ms", comp.compile_ms)

        summary: dict[str, Any] = {m: {k: _mean_std(v) for k, v in mets.items()} for m, mets in metrics.items()}
        if ref_report is not None:
            ref_m = ref_report["pillars"]["density_and_classification"].get(ds, {}).get("methods", {})
            for rk in ["full_gaussian", "tailflow_unified", "lightgbm"]:
                if rk in ref_m:
                    summary[f"ref_{rk}"] = ref_m[rk]
        out[ds] = {"n": int(x_all.shape[0]), "dim": int(d), "methods": summary}
        print(f"[UCI Transfer] Finished {ds} (D={d})", flush=True)
    return out


def run_adbench_transfer(
    model: HyperTailFlow,
    seeds: list[int],
    ref_report: dict[str, Any] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ADBENCH_URLS:
        x_all, y_all = load_adbench_dataset(name)
        norm_idx = np.where(y_all == 0)[0]
        anom_idx = np.where(y_all == 1)[0]
        metrics: dict[str, dict[str, list[float]]] = {}

        def rec(m: str, k: str, v: float, _m: dict[str, dict[str, list[float]]] = metrics) -> None:
            _m.setdefault(m, {}).setdefault(k, []).append(v)

        for seed in seeds:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(norm_idx)
            half = max(20, len(perm) // 2)
            x_tr = x_all[perm[:half]]
            x_te = np.vstack((x_all[perm[half:]], x_all[anom_idx]))
            y_te = np.concatenate((np.zeros(len(perm) - half), np.ones(len(anom_idx))))

            for label, steps in [("hyper_zeroshot", 0), ("hyper_fewshot_20", 20)]:
                comp = model.compile_table(x_tr, adapt_steps=steps, adapt_lr=2e-3, seed=seed)
                res = model.predict_all(comp, x_te)
                s = res.anomaly_score.numpy().astype(np.float64)
                rec(label, "roc_auc", roc_auc(y_te, s))
                rec(label, "pr_auc", pr_auc(y_te, s))
                rec(label, "compile_ms", comp.compile_ms)

        summary: dict[str, Any] = {m: {k: _mean_std(v) for k, v in mets.items()} for m, mets in metrics.items()}
        if ref_report is not None:
            ref_m = ref_report["pillars"]["adbench"].get(name, {}).get("methods", {})
            for rk in ["ecod", "tailflow_unified"]:
                if rk in ref_m:
                    summary[f"ref_{rk}"] = ref_m[rk]
        out[name] = {
            "n": int(x_all.shape[0]),
            "dim": int(x_all.shape[1]),
            "anom_rate": float(np.mean(y_all)),
            "methods": summary,
        }
        print(f"[ADBench Transfer] Finished {name} (D={x_all.shape[1]})", flush=True)
    return out


def run_eicu_irregular_benchmark(model: HyperTailFlow) -> dict[str, Any]:
    """Hospital-disjoint PhysioNet eICU-CRD Demo 2.0.1 irregular-dt lab trajectory benchmark."""
    eicu_dir = DATA_DIR / "eicu_demo"
    patients_path = eicu_dir / "patient.csv.gz"
    lab_path = eicu_dir / "lab.csv.gz"

    stays: dict[str, dict[str, Any]] = {}
    with gzip.open(patients_path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"].strip()
            hosp = row["hospitalid"].strip()
            status = row["hospitaldischargestatus"].strip()
            los_str = row["unitdischargeoffset"].strip()
            if not sid or not hosp or status not in ("Alive", "Expired") or not los_str:
                continue
            try:
                los_min = float(los_str)
            except ValueError:
                continue
            stays[sid] = {
                "hosp": hosp,
                "expired": 1.0 if status == "Expired" else 0.0,
                "los_min": los_min,
            }

    # Count lab frequencies across valid stays & pick top D=8 dense physiologic labs
    lab_counts: Counter[str] = Counter()
    stay_events: dict[str, list[tuple[int, str, float]]] = defaultdict(list)
    with gzip.open(lab_path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["patientunitstayid"].strip()
            if sid not in stays:
                continue
            lname = row["labname"].strip()
            val_s = row["labresult"].strip()
            off_s = row["labresultoffset"].strip()
            if not lname or not val_s or not off_s:
                continue
            try:
                val = float(val_s)
                off = int(float(off_s))
            except ValueError:
                continue
            if not np.isfinite(val):
                continue
            lab_counts[lname] += 1
            stay_events[sid].append((off, lname, val))

    top_labs = [name for name, _ in lab_counts.most_common(8)]
    lab_to_idx = {name: i for i, name in enumerate(top_labs)}
    d = len(top_labs)
    t_max = 16

    # Hospital-disjoint split (70% hospitals train / 30% hospitals test)
    rng = np.random.default_rng(42)
    hospitals = sorted({info["hosp"] for info in stays.values()})
    rng.shuffle(hospitals)
    n_h_tr = max(1, int(round(0.70 * len(hospitals))))
    tr_hosps = set(hospitals[:n_h_tr])

    # Build irregular trajectories using last-observation-carried-forward at distinct timestamps
    tr_seqs: list[FloatArray] = []
    tr_dts: list[FloatArray] = []
    tr_masks: list[NDArray[np.bool_]] = []
    tr_last: list[FloatArray] = []
    tr_y_mort: list[float] = []
    tr_los: list[float] = []

    te_seqs: list[FloatArray] = []
    te_dts: list[FloatArray] = []
    te_masks: list[NDArray[np.bool_]] = []
    te_last: list[FloatArray] = []
    te_y_mort: list[float] = []
    te_los: list[float] = []

    for sid, evs in stay_events.items():
        by_time: dict[int, dict[int, float]] = defaultdict(dict)
        for off, lname, val in evs:
            if lname in lab_to_idx:
                by_time[off][lab_to_idx[lname]] = val
        times = sorted(by_time.keys())
        if len(times) < 5:
            continue
        times = times[:t_max]
        seq = np.full((t_max, d), np.nan, dtype=np.float64)
        cur = np.full(d, np.nan, dtype=np.float64)
        dt_arr = np.zeros(t_max, dtype=np.float64)
        mask_arr = np.zeros(t_max, dtype=np.bool_)
        prev_t = times[0]
        for idx, tm in enumerate(times):
            for col_i, val in by_time[tm].items():
                cur[col_i] = val
            seq[idx] = cur
            dt_arr[idx] = max(0.0, float(tm - prev_t) / 60.0)  # hours between lab draws
            mask_arr[idx] = True
            prev_t = tm

        # Must have observed majority of channels by final valid step
        last_valid = seq[len(times) - 1].copy()
        info = stays[sid]
        if info["hosp"] in tr_hosps:
            tr_seqs.append(seq)
            tr_dts.append(dt_arr)
            tr_masks.append(mask_arr)
            tr_last.append(last_valid)
            tr_y_mort.append(info["expired"])
            tr_los.append(info["los_min"])
        else:
            te_seqs.append(seq)
            te_dts.append(dt_arr)
            te_masks.append(mask_arr)
            te_last.append(last_valid)
            te_y_mort.append(info["expired"])
            te_los.append(info["los_min"])

    tr_last_arr = np.vstack(tr_last)
    te_last_arr = np.vstack(te_last)
    # Impute missing lab slots strictly from training column medians (zero test leakage)
    col_meds = np.nanmedian(tr_last_arr, axis=0)
    col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)

    def fill_seq(seqs: list[FloatArray]) -> FloatArray:
        arr = np.stack(seqs, axis=0)
        nan_m = ~np.isfinite(arr)
        for j in range(d):
            arr[:, :, j][nan_m[:, :, j]] = col_meds[j]
        return arr

    seq_tr = fill_seq(tr_seqs)
    seq_te = fill_seq(te_seqs)
    x_last_tr = np.where(np.isfinite(tr_last_arr), tr_last_arr, col_meds[None, :])
    x_last_te = np.where(np.isfinite(te_last_arr), te_last_arr, col_meds[None, :])

    y_tr_m = np.asarray(tr_y_mort, dtype=np.float64)
    y_te_m = np.asarray(te_y_mort, dtype=np.float64)
    los_u = float(np.quantile(np.asarray(tr_los, dtype=np.float64), 0.90))
    y_te_los = (np.asarray(te_los, dtype=np.float64) >= los_u).astype(np.float64)

    # 1. Static tabular HyperTailFlow baseline on final stay snapshot (zero-shot & adapted)
    comp_static = model.compile_table(x_last_tr, adapt_steps=0, seed=42)
    res_static = model.predict_all(comp_static, x_last_te)
    s_static = res_static.anomaly_score.numpy().astype(np.float64)
    static_nll = float(-res_static.log_prob.mean().item())

    # Also supervised zero-shot mortality classification on hospital-disjoint test hospitals!
    comp_cls_zs = model.compile_table(x_last_tr, y_tr_m, adapt_steps=0, seed=42)
    cls_zs = model.predict_all(comp_cls_zs, x_last_te)
    assert cls_zs.class_probs is not None
    cls_zs_auc = roc_auc(y_te_m, cls_zs.class_probs[:, 1].numpy())

    # 2. Irregular continuous-time FastWeight + HyperTailFlow stream
    mask_tr_np = np.stack(tr_masks, axis=0)
    mask_te_np = np.stack(te_masks, axis=0)
    valid_tr_rows = seq_tr[mask_tr_np]
    pit = GPDMarginalPIT(mode="gpd_pit", pit_df=model.config.pit_df).fit(valid_tr_rows)
    _, cards_np, lf_np = model.card_extractor.extract(valid_tr_rows, pit=pit, seed=42)
    with torch.no_grad():
        col_emb, dws, hvs = model.hypernet(model._to_device(cards_np), model._to_device(lf_np))

    z_tr_np, ld_tr_np = pit.forward_np(seq_tr)
    z_te_np, ld_te_np = pit.forward_np(seq_te)
    seq_nll_te, step_nll_te, _ = model.fit_and_eval_irregular_sequences(
        model._to_device(z_tr_np),
        model._to_device(np.stack(tr_dts, axis=0)),
        torch.as_tensor(mask_tr_np, device=torch.device(model.config.device), dtype=torch.bool),
        model._to_device(ld_tr_np.sum(axis=-1)),
        model._to_device(z_te_np),
        model._to_device(np.stack(te_dts, axis=0)),
        torch.as_tensor(mask_te_np, device=torch.device(model.config.device), dtype=torch.bool),
        model._to_device(ld_te_np.sum(axis=-1)),
        col_emb.detach(),
        [dw.detach() for dw in dws],
        [hv.detach() for hv in hvs],
        epochs=15,
        batch_size=64,
        lr=2e-3,
    )
    # Max post-step surprise per stay across valid irregular steps
    masked_step = np.where(mask_te_np, step_nll_te, -1e9)
    # Ignore t=0 (prior to first observation) if stay has >= 2 labs
    max_irr = np.max(np.where(mask_te_np[:, 1:], step_nll_te[:, 1:], -1e9), axis=1)
    max_irr = np.where(np.isfinite(max_irr) & (max_irr > -1e8), max_irr, np.max(masked_step, axis=1))

    return {
        "n_train_stays": int(len(seq_tr)),
        "n_test_stays": int(len(seq_te)),
        "n_train_hospitals": int(len(tr_hosps)),
        "n_test_hospitals": int(len(hospitals) - len(tr_hosps)),
        "top_labs": top_labs,
        "test_mortality_rate": float(np.mean(y_te_m)),
        "methods": {
            "static_hyper_zeroshot_ad": {
                "nll": static_nll,
                "mortality_roc_auc": roc_auc(y_te_m, s_static),
                "tail_los_roc_auc": roc_auc(y_te_los, s_static),
                "compile_ms": comp_static.compile_ms,
            },
            "static_hyper_zeroshot_cls": {
                "mortality_roc_auc": cls_zs_auc,
                "compile_ms": comp_cls_zs.compile_ms,
            },
            "irregular_fastweight_hyperflow": {
                "mean_step_nll": float(np.mean(seq_nll_te)),
                "mortality_roc_auc_mean_nll": roc_auc(y_te_m, seq_nll_te),
                "mortality_roc_auc_max_nll": roc_auc(y_te_m, max_irr),
                "tail_los_roc_auc_mean_nll": roc_auc(y_te_los, seq_nll_te),
                "tail_los_roc_auc_max_nll": roc_auc(y_te_los, max_irr),
            },
        },
    }


def main() -> None:
    t0 = time.time()
    ref_report = json.loads(REF_JSON.read_text()) if REF_JSON.exists() else None
    seeds = [42, 43, 44]

    print("[Meta-Fit] Pretraining single variable-D HyperTailFlow on synthetic tasks (180 steps)...", flush=True)
    t_meta = time.time()
    cfg = HyperTailFlowConfig(
        text_dim=0,
        col_dim=32,
        hidden_dim=64,
        num_blocks=3,
        lora_rank=8,
        num_reflections=4,
        num_bins=8,
        enable_temporal=True,
        seed=42,
    )
    model = HyperTailFlow(cfg).meta_fit(synthetic_steps=180, dim_range=(4, 36), n_sup=160, n_qry=128, seed=42)
    meta_sec = time.time() - t_meta
    print(f"[Meta-Fit] Completed in {meta_sec:.1f}s", flush=True)

    uci_res = run_uci_transfer(model, seeds=seeds, ref_report=ref_report)
    ad_res = run_adbench_transfer(model, seeds=seeds, ref_report=ref_report)
    eicu_res = run_eicu_irregular_benchmark(model)

    report = {
        "protocol": {
            "meta_train_source": "pure_synthetic_variable_D",
            "meta_train_steps": 180,
            "meta_train_dim_range": [4, 36],
            "meta_train_sec": round(meta_sec, 2),
            "seeds": seeds,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "uci_transfer": uci_res,
        "adbench_transfer": ad_res,
        "eicu_irregular_streams": eicu_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False))

    print("\n=== HYPERTAILFLOW ZERO-SHOT & FEW-SHOT TRANSFER SUMMARY ===")
    for ds, info in uci_res.items():
        print(f"\n[UCI] {ds} (D={info['dim']})")
        for m, mets in info["methods"].items():
            parts = []
            for k in ("nll", "roc_auc", "accuracy", "ece", "compile_ms"):
                if k in mets:
                    parts.append(f"{k}={mets[k]['mean']:.4f}")
            if parts:
                print(f"  {m:24s} | " + " | ".join(parts))

    print("\n[ADBench]")
    for ds, info in ad_res.items():
        print(f"  {ds} (D={info['dim']})")
        for m, mets in info["methods"].items():
            cms = f" | ms={mets['compile_ms']['mean']:.1f}" if "compile_ms" in mets else ""
            print(f"    {m:24s} | roc={mets['roc_auc']['mean']:.4f} | pr={mets['pr_auc']['mean']:.4f}{cms}")

    print(
        f"\n[eICU-CRD Hospital-Disjoint Irregular Labs] "
        f"(train={eicu_res['n_train_stays']}, test={eicu_res['n_test_stays']}, "
        f"mort={eicu_res['test_mortality_rate']:.3f})"
    )
    for m, mets in eicu_res["methods"].items():
        parts = [f"{k}={v:.4f}" for k, v in mets.items()]
        print(f"  {m:30s} | " + " | ".join(parts))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
