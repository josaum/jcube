"""Run the paired-view pilot on the local hospital warehouse, emitting only aggregate scores."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean, stdev
from typing import TypeAlias

import duckdb
import numpy as np
from numpy.typing import NDArray

from examples.platonic_views import (
    SEEDS,
    FloatArray,
    IntArray,
    _ridge_head,
    fit_rotation,
    fit_spectral_encoder,
)

SOURCE = "GOHOSP-CNU"
LABEL_BUDGETS = (16, 32)
LATENT_DIM = 2
DROPOUT = 0.20
POLICIES = ("matched_admission", "same_observation", "shuffled_admission")
Codes: TypeAlias = list[str | None]

COHORT_SQL = """
WITH discharge AS (
    SELECT id_cd_internacao, min(dh_desospitalizacao::DATE) AS discharge_day
    FROM agg_tb_capta_evo_status_caes
    WHERE source_db = $source AND dh_desospitalizacao >= DATE '2000-01-01'
    GROUP BY id_cd_internacao
    HAVING count(DISTINCT dh_desospitalizacao::DATE) = 1
), admissions AS (
    SELECT a.id_cd_internacao, min(a.id_cd_paciente) AS patient,
           min(a.dh_admissao_hosp) AS admit, min(d.discharge_day) AS discharge_day
    FROM agg_tb_capta_internacao_cain a JOIN discharge d USING (id_cd_internacao)
    WHERE a.source_db = $source AND a.in_situacao = 2 AND a.id_cd_paciente > 0
      AND a.dh_admissao_hosp >= DATE '2000-01-01'
    GROUP BY a.id_cd_internacao
    HAVING count(DISTINCT a.dh_admissao_hosp) = 1 AND count(DISTINCT a.id_cd_paciente) = 1
), cohort AS (
    SELECT *, admit + INTERVAL '7 days' AS cutoff
    FROM admissions WHERE discharge_day > (admit + INTERVAL '7 days')::DATE
), bed_rows AS (
    SELECT DISTINCT a.id_cd_internacao, b.id_cd_localizacao AS obs,
           b.id_cd_evolucao AS parent, b.dh_de AS event_at,
           greatest(b.dh_de, b.dh_cadastro, b.dh_atualizacao) AS available_at,
           [b.id_cd_origem::VARCHAR, b.fl_uso_drogavasoativa, b.fl_ventilacao_mec,
            b.fl_uti_naoaplica, b.fl_instabilidade_clinic] AS codes
    FROM cohort a JOIN agg_tb_capta_hist_leitos_cahl b USING (id_cd_internacao)
    WHERE b.source_db = $source AND b.id_cd_localizacao > 0 AND b.id_cd_origem IS NOT NULL
      AND b.dh_de >= a.admit AND b.dh_cadastro IS NOT NULL
      AND greatest(b.dh_de, b.dh_cadastro, b.dh_atualizacao) < a.cutoff
), evolution_rows AS (
    SELECT DISTINCT a.id_cd_internacao, e.id_cd_evolucao AS obs, e.dh_evolucao AS event_at,
           greatest(e.dh_evolucao, e.dh_cadastro, e.dh_atualizacao) AS available_at,
           [e.fl_evolucao::VARCHAR, e.id_cd_classificacao_evo::VARCHAR, e.id_cd_tipo_grau_consciencia::VARCHAR,
            e.fl_consciente::VARCHAR, e.fl_deambula::VARCHAR, e.fl_afebril::VARCHAR,
            e.fl_tem_medicamentos::VARCHAR, e.fl_tem_exames::VARCHAR, e.fl_tem_av_especialista::VARCHAR] AS codes
    FROM cohort a JOIN agg_tb_capta_evolucao_caev e USING (id_cd_internacao)
    WHERE e.source_db = $source AND e.id_cd_evolucao > 0 AND e.dh_evolucao >= a.admit AND e.dh_cadastro IS NOT NULL
      AND greatest(e.dh_evolucao, e.dh_cadastro, e.dh_atualizacao) < a.cutoff
      AND (e.fl_evolucao IS NOT NULL OR e.id_cd_classificacao_evo IS NOT NULL
           OR e.id_cd_tipo_grau_consciencia IS NOT NULL)
      AND NOT EXISTS (
          SELECT 1 FROM bed_rows b WHERE b.id_cd_internacao = a.id_cd_internacao AND b.parent = e.id_cd_evolucao
      )
), bed_unique AS (
    SELECT * FROM bed_rows QUALIFY count(*) OVER (PARTITION BY id_cd_internacao, obs) = 1
), evolution_unique AS (
    SELECT * FROM evolution_rows QUALIFY count(*) OVER (PARTITION BY id_cd_internacao, obs) = 1
), bed AS (
    SELECT id_cd_internacao, arg_max(codes, (event_at, available_at, obs), 2) AS codes,
           arg_max(event_at, (event_at, available_at, obs), 2) AS events
    FROM bed_unique GROUP BY id_cd_internacao HAVING count(*) >= 2
), evolution AS (
    SELECT id_cd_internacao, arg_max(codes, (event_at, available_at, obs), 2) AS codes,
           arg_max(event_at, (event_at, available_at, obs), 2) AS events
    FROM evolution_unique GROUP BY id_cd_internacao HAVING count(*) >= 2
), selected AS (
    SELECT a.admit, a.id_cd_internacao, a.cutoff, a.discharge_day, e.codes AS clinical, b.codes AS beds,
           e.events AS clinical_times, b.events AS bed_times
    FROM cohort a JOIN bed b USING (id_cd_internacao) JOIN evolution e USING (id_cd_internacao)
    QUALIFY row_number() OVER (PARTITION BY a.patient ORDER BY a.admit, a.id_cd_internacao) = 1
)
SELECT admit::DATE AS admission_day, date_diff('day', cutoff::DATE, discharge_day) AS remaining_days,
       clinical, beds,
       date_diff('second', least(clinical_times[2], bed_times[2]), greatest(clinical_times[1], bed_times[1])) / 3600.0,
       abs(date_diff('second', clinical_times[1], bed_times[1])) / 3600.0
FROM selected ORDER BY admit, id_cd_internacao
"""


@dataclass(frozen=True)
class Cohort:
    days: list[date]
    remaining: FloatArray
    clinical: list[list[Codes]]
    beds: list[list[Codes]]
    spans: FloatArray
    latest_gaps: FloatArray


def load_cohort(db_path: Path) -> Cohort:
    """Read source records into memory without exporting any row data."""
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 3, "memory_limit": "1400MB"}) as con:
        rows = con.execute(COHORT_SQL, {"source": SOURCE}).fetchall()
    if not rows:
        raise ValueError(f"No eligible admissions in source {SOURCE}")
    days, remaining, clinical, beds, spans, gaps = zip(*rows, strict=True)
    return Cohort(
        list(days), np.array(remaining, dtype=np.float64), list(clinical), list(beds), np.array(spans), np.array(gaps)
    )


def split_cohort(days: list[date]) -> tuple[int, int, int]:
    """Keep entire calendar days in the same chronological split."""
    dates = np.array(days, dtype="datetime64[D]")
    boundaries = (dates[int(len(dates) * fraction)] for fraction in (0.50, 0.65, 0.80))
    encoder, alignment, probe = (int(np.searchsorted(dates, day)) for day in boundaries)
    if min(encoder, alignment - encoder, len(dates) - probe) < 2 or probe - alignment < max(LABEL_BUDGETS):
        raise ValueError("Insufficient admissions in a chronological cohort")
    return encoder, alignment, probe


def categorical_observations(rows: list[list[Codes]], encoder_end: int) -> FloatArray:
    """Fit one-hot categories on the encoder cohort; ignore rare and unseen codes."""
    observations = np.array(rows, dtype=str).transpose(1, 0, 2)
    features: list[NDArray[np.bool_]] = []
    for column in range(observations.shape[-1]):
        values = observations[:, :, column]
        levels, counts = np.unique(values[:, :encoder_end], return_counts=True)
        features.extend(values == level for level in levels[(levels != "None") & (counts >= 5)])
    if not features:
        raise ValueError("No supported feature levels were observed in the encoder cohort")
    return np.stack(features, axis=-1).astype(np.float64)


@dataclass(frozen=True)
class EncoderInputs:
    clean: FloatArray
    left: FloatArray
    right: FloatArray


def prepare_inputs(observations: FloatArray, n: int, rng: np.random.Generator) -> EncoderInputs:
    """Construct input variants once and drop only null directions in the training covariance."""
    raw = observations[:, :n]
    left, right = raw * (rng.random((2, *raw.shape)) >= DROPOUT)
    both = np.concatenate((left, right)).reshape(-1, raw.shape[-1])
    _, singular, axes = np.linalg.svd(both - both.mean(axis=0), full_matrices=False)
    basis = axes[singular > singular[0] * 1e-7].T
    return EncoderInputs(observations[0] @ basis, left @ basis, right @ basis)


def fit_policy(inputs: EncoderInputs, policy: str, shuffled: IntArray) -> FloatArray:
    """Use every endpoint exactly once in each policy, changing its pairing only."""
    left, right = inputs.left, inputs.right
    if policy != "same_observation":
        right = right[::-1]
    if policy == "shuffled_admission":
        right = right[:, shuffled]
    width = left.shape[-1]
    fitted = fit_spectral_encoder(left.reshape(-1, width), right.reshape(-1, width), LATENT_DIM)
    return fitted.encode(inputs.clean)


def prediction_mae(x: FloatArray, y: FloatArray, xt: FloatArray, yt: FloatArray) -> float:
    weights, intercept = _ridge_head(x, np.log1p(y))
    prediction = np.expm1(np.maximum(0.0, xt @ weights + intercept))
    return float(np.mean(np.abs(yt - prediction)))


def seed_scores(
    clinical: FloatArray, beds: FloatArray, labels: FloatArray, cuts: tuple[int, int, int], seed: int
) -> dict[str, dict[str, float]]:
    """Fit the three pairing controls and aggregate held-out outcomes for one seed."""
    encoder, alignment, probe = cuts
    rng = np.random.default_rng(seed)
    a = prepare_inputs(clinical, encoder, rng)
    b = prepare_inputs(beds, encoder, rng)
    order = rng.permutation(encoder)
    shuffled = np.empty_like(order)
    shuffled[order] = np.roll(order, 1)
    probe_order = alignment + rng.permutation(probe - alignment)
    result = {}
    for policy in POLICIES:
        za, zb = fit_policy(a, policy, shuffled), fit_policy(b, policy, shuffled)
        rotation = fit_rotation(zb[encoder:alignment], za[encoder:alignment])
        ta, tb = za[probe:], zb[probe:]
        aligned_b = tb @ rotation
        distance = np.square(ta[None, :, :] - aligned_b[:, None, :]).sum(axis=-1)
        ranks = 1 + (distance < distance.diagonal()[:, None]).sum(axis=1)
        ranks = ranks + 0.5 * ((distance == distance.diagonal()[:, None]).sum(axis=1) - 1)
        metrics = {
            "alignment_rmse": float(np.sqrt(np.square(ta - aligned_b).mean())),
            "b_to_a_retrieval_mrr": float(np.reciprocal(ranks).mean()),
        }
        for budget in LABEL_BUDGETS:
            picks = probe_order[:budget]
            y, yt = labels[picks], labels[probe:]
            metrics[f"a_to_b_mae_{budget}"] = prediction_mae(za[picks], y, aligned_b, yt)
            metrics[f"b_to_a_mae_{budget}"] = prediction_mae(zb[picks], y, ta @ rotation.T, yt)
            metrics[f"a_to_a_mae_{budget}"] = prediction_mae(za[picks], y, ta, yt)
            metrics[f"b_to_b_mae_{budget}"] = prediction_mae(zb[picks], y, tb, yt)
            metrics[f"median_mae_{budget}"] = float(np.abs(yt - np.median(y)).mean())
        result[policy] = metrics
    return result


def main() -> None:
    """Print aggregate and per-seed results, with no healthcare records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/aggregated_fixed_union.db"))
    args = parser.parse_args()
    db_path: Path = args.db
    cohort = load_cohort(db_path)
    encoder, alignment, probe = cuts = split_cohort(cohort.days)
    a = categorical_observations(cohort.clinical, encoder)
    b = categorical_observations(cohort.beds, encoder)
    runs = {seed: seed_scores(a, b, cohort.remaining, cuts, seed) for seed in SEEDS}
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for policy in POLICIES:
        summary[policy] = {}
        for metric in runs[SEEDS[0]][policy]:
            values = [run[policy][metric] for run in runs.values()]
            summary[policy][metric] = {"mean": mean(values), "sd": stdev(values)}
    matched = summary[POLICIES[0]]
    lower = ("alignment_rmse", "a_to_b_mae_16", "b_to_a_mae_16")
    passed = all(
        all(matched[metric]["mean"] < summary[control][metric]["mean"] for metric in lower)
        and matched["b_to_a_retrieval_mrr"]["mean"] > summary[control]["b_to_a_retrieval_mrr"]["mean"]
        for control in POLICIES[1:]
    )
    print(
        json.dumps(
            {
                "dataset": db_path.name,
                "duckdb": duckdb.__version__,
                "numpy": np.__version__,
                "source": SOURCE,
                "landmark_days": 7,
                "latent_dim": LATENT_DIM,
                "dropout": DROPOUT,
                "label_budgets": LABEL_BUDGETS,
                "counts": {
                    "encoder": encoder,
                    "alignment": alignment - encoder,
                    "probe": probe - alignment,
                    "test": len(cohort.days) - probe,
                },
                "feature_levels": {"clinical": a.shape[-1], "beds": b.shape[-1]},
                "distinct_test_input_vectors": {
                    "clinical": len(np.unique(a[0, probe:], axis=0)),
                    "beds": len(np.unique(b[0, probe:], axis=0)),
                },
                "split_start_days": [cohort.days[i].isoformat() for i in (0, encoder, alignment, probe)],
                "period_end": cohort.days[-1].isoformat(),
                "observation_span_hours_p50_p90": np.quantile(cohort.spans, [0.5, 0.9]).tolist(),
                "latest_observation_gap_hours_p50_p90": np.quantile(cohort.latest_gaps, [0.5, 0.9]).tolist(),
                "test_remaining_days_p50_p90": np.quantile(cohort.remaining[probe:], [0.5, 0.9]).tolist(),
                "directional_check_passed": passed,
                "summary": summary,
                "runs": runs,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
