"""Benchmark next recorded event tokens from the local hospital DuckDB warehouse."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import TypeAlias

import duckdb
import numpy as np
import torch
from torch import nn

from examples.platonic_hospital import SOURCE
from examples.platonic_views import FloatArray, IntArray

WINDOW_DAYS = 7
CONTEXT = 8
EXACT_CODES = 128
BACKOFF = 10
EPOCHS = 4
BATCH_SIZE = 1024
SEED = 42
SOURCES = (
    ("evolution", "capta_evolucao_caev", "id_cd_evolucao", "fl_evolucao", "dh_evolucao", "dh_atualizacao"),
    ("bed", "capta_hist_leitos_cahl", "id_cd_localizacao", "id_cd_origem", "dh_de", "dh_atualizacao"),
    ("exam", "capta_av_exame_caex", "id_cd_avexame", "id_cd_tipo_exame", "dt_realizacao", "dh_cadastro"),
    ("procedure", "capta_dados_cli_ccli", "id_cd_dado_cli", "ds_codigo_proced", "dh_procedimento", "dh_cadastro"),
    ("incident", "capta_evo_inter_cevi", "id_cd_evo_inter", "id_cd_intercorrencias", "dh_cadastro", "dh_cadastro"),
    (
        "device",
        "capta_internacao_dispositivos_cidi",
        "id_cd_capta_dispositivo",
        "id_cd_tipo_dispositivo",
        "dh_inicio",
        "dh_cadastro",
    ),
    ("specialist", "capta_av_especialista_caae", "id_cd_avesp", "id_cd_especialidade", "dt_realizacao", "dh_cadastro"),
    ("intervention", "capta_inter_cait", "id_cd_capta_inter", "fl_tipo", "dh_cadastro", "dh_cadastro"),
)
Admission: TypeAlias = tuple[date, list[list[str]]]


def load_sequences(db_path: Path) -> list[Admission]:
    """Extract event codes grouped by availability time, without exporting patient identifiers."""
    streams = []
    for family, table, row_id, code, occurred, updated in SOURCES:
        available = f"greatest(e.{occurred}, e.dh_cadastro, e.{updated})"
        token = f"trim(e.{code}::VARCHAR)"
        streams.append(
            f"""
            SELECT DISTINCT c.id_cd_internacao, '{family}' AS family, e.{row_id} AS obs,
                   '{family}:' || {token} AS token, {available} AS available
            FROM cohort c JOIN agg_tb_{table} e USING (id_cd_internacao)
            WHERE e.source_db = $source AND e.{row_id} > 0
              AND regexp_full_match({token}, '[A-Za-z0-9._/-]{{1,24}}')
              AND e.{occurred} >= c.admitted AND e.dh_cadastro IS NOT NULL
              AND {available} < c.admitted + INTERVAL '{WINDOW_DAYS} days'
            """
        )
    sql = f"""
        WITH cohort AS (
            SELECT id_cd_internacao, min(id_cd_paciente) AS patient,
                   min(dh_admissao_hosp) AS admitted
            FROM agg_tb_capta_internacao_cain
            WHERE source_db = $source AND id_cd_paciente > 0
              AND id_cd_internacao > 0 AND dh_admissao_hosp >= DATE '2000-01-01'
            GROUP BY id_cd_internacao
            HAVING count(DISTINCT dh_admissao_hosp) = 1 AND count(DISTINCT id_cd_paciente) = 1
        ), streams AS ({" UNION ALL ".join(streams)}),
        unique_rows AS (
            SELECT * FROM streams QUALIFY count(*) OVER (PARTITION BY id_cd_internacao, family, obs) = 1
        ), time_groups AS (
            SELECT id_cd_internacao, available, list(DISTINCT token ORDER BY token) AS tokens
            FROM unique_rows GROUP BY id_cd_internacao, available
        ), ranked AS (
            SELECT *, row_number() OVER (PARTITION BY id_cd_internacao ORDER BY available) AS time_rank
            FROM time_groups
        ), sequences AS (
            SELECT id_cd_internacao, list(tokens ORDER BY available) AS timeline
            FROM ranked GROUP BY id_cd_internacao
            HAVING count(*) FILTER (WHERE len(tokens) = 1 AND time_rank > 1) > 0
        ), selected AS (
            SELECT c.admitted, c.id_cd_internacao, s.timeline
            FROM cohort c JOIN sequences s USING (id_cd_internacao)
            QUALIFY row_number() OVER (PARTITION BY c.patient ORDER BY c.admitted, c.id_cd_internacao) = 1
        )
        SELECT admitted::DATE, timeline FROM selected ORDER BY admitted, id_cd_internacao
    """
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 3, "memory_limit": "1400MB"}) as con:
        rows: list[Admission] = con.execute(sql, {"source": SOURCE}).fetchall()
    return rows


def split_admissions(rows: list[Admission]) -> tuple[list[Admission], list[Admission], list[Admission]]:
    """Embargo full observation windows before the validation and test admission dates."""
    if len(rows) < 20:
        raise ValueError("Insufficient admissions for a chronological holdout")
    val_day = rows[int(len(rows) * 0.70)][0]
    test_day = rows[int(len(rows) * 0.85)][0]
    embargo = timedelta(days=WINDOW_DAYS)
    train = [row for row in rows if row[0] + embargo < val_day]
    validation = [row for row in rows if val_day <= row[0] and row[0] + embargo < test_day]
    test = [row for row in rows if row[0] >= test_day]
    if not train or not validation or not test:
        raise ValueError("One or more chronological cohorts are empty after the embargo")
    return train, validation, test


def build_vocabulary(train: list[Admission]) -> tuple[dict[str, int], int]:
    counts = Counter(token for _, timeline in train for group in timeline for token in group)
    common = sorted(counts, key=lambda token: (-counts[token], token))[:EXACT_CODES]
    tokens = common + [f"{family}:<rare>" for family, *_ in SOURCES]
    return {token: i for i, token in enumerate(tokens)}, len(common)


def examples(rows: list[Admission], vocabulary: dict[str, int]) -> tuple[IntArray, IntArray]:
    """Emit a target only when the next timestamp contains exactly one distinct code."""
    pad = len(vocabulary)
    features: list[list[int]] = []
    targets: list[int] = []
    for _, groups in rows:
        history: list[int] = []
        for group in groups:
            token_ids = [vocabulary.get(token, vocabulary[f"{token.split(':', 1)[0]}:<rare>"]) for token in group]
            if history and len(group) == 1:
                features.append([pad] * (CONTEXT - len(history)) + history)
                targets.append(token_ids[0])
            history = (history + token_ids)[-CONTEXT:]
    return np.array(features, dtype=np.int64).reshape(-1, CONTEXT), np.array(targets, dtype=np.int64)


@dataclass
class Score:
    """Accumulate metrics over the same targets across models."""

    total: int = 0
    hits: int = 0
    top5_hits: int = 0
    exact: int = 0
    exact_hits: int = 0
    changes: int = 0
    change_hits: int = 0
    nll: float = 0.0

    def add(
        self, x: IntArray, y: IntArray, exact_limit: int, *, guesses: IntArray, probabilities: FloatArray | None
    ) -> None:
        correct = guesses == y
        exact = y < exact_limit
        change = x[:, -1] != y
        self.total += len(y)
        self.hits += int(correct.sum())
        self.exact += int(exact.sum())
        self.exact_hits += int((correct & exact).sum())
        self.changes += int(change.sum())
        self.change_hits += int((correct & change).sum())
        if probabilities is not None:
            self.nll -= float(np.log(probabilities[np.arange(len(y)), y]).sum())
            top_choices = np.argsort(-probabilities, axis=1, kind="stable")[:, :5]
            self.top5_hits += int((top_choices == y[:, None]).any(axis=1).sum())

    def report(self, probabilities: bool = True) -> dict[str, float | None]:
        metrics: dict[str, float | None] = {
            "top1": self.hits / self.total,
            "top1_exact": self.exact_hits / self.exact if self.exact else None,
            "top1_changed": self.change_hits / self.changes if self.changes else None,
        }
        if probabilities:
            log_loss = self.nll / self.total
            metrics.update(top5=self.top5_hits / self.total, log_loss=log_loss, perplexity=math.exp(log_loss))
        return metrics


def transition_models(x: IntArray, y: IntArray, classes: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    unigram = (np.bincount(y, minlength=classes) + 1) / (len(y) + classes)
    bigram_counts = np.bincount(x[:, -1] * classes + y, minlength=(classes + 1) * classes).reshape(-1, classes)
    bigram = (bigram_counts + BACKOFF * unigram) / (bigram_counts.sum(axis=-1, keepdims=True) + BACKOFF)
    contexts = classes + 1
    keys = (x[:, -2] * contexts + x[:, -1]) * classes + y
    trigram_counts = np.bincount(keys, minlength=contexts * contexts * classes).reshape(contexts, contexts, classes)
    trigram = (trigram_counts + BACKOFF * bigram) / (trigram_counts.sum(axis=-1, keepdims=True) + BACKOFF)
    return unigram, bigram, trigram


class TokenGRU(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(classes + 1, 32, padding_idx=classes)
        self.gru = nn.GRU(32, 48, batch_first=True)
        self.head = nn.Linear(48, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, last = self.gru(self.embedding(x))
        logits: torch.Tensor = self.head(last[0])
        return logits


def train_gru(
    train: tuple[IntArray, IntArray], validation: tuple[IntArray, IntArray], classes: int, *, seed: int = SEED
) -> tuple[TokenGRU, list[float]]:
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    model = TokenGRU(classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss = nn.CrossEntropyLoss()
    tx, ty = map(torch.from_numpy, train)
    vx, vy = map(torch.from_numpy, validation)
    best = {}
    losses: list[float] = []
    for _ in range(EPOCHS):
        model.train()
        for ids in torch.randperm(len(tx)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss(model(tx[ids]), ty[ids]).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = sum(
                float(nn.functional.cross_entropy(model(x), y, reduction="sum"))
                for x, y in zip(vx.split(BATCH_SIZE), vy.split(BATCH_SIZE), strict=True)
            ) / len(vx)
        if not losses or val_loss < min(losses):
            best = {name: value.clone() for name, value in model.state_dict().items()}
        losses.append(val_loss)
    model.load_state_dict(best)
    return model, losses


def benchmark(db_path: Path) -> dict[str, object]:
    cohorts = split_admissions(load_sequences(db_path))
    vocabulary, exact_limit = build_vocabulary(cohorts[0])
    train, validation, test = (examples(cohort, vocabulary) for cohort in cohorts)
    classes = len(vocabulary)
    uni, bi, tri = transition_models(*train, classes)
    gru, losses = train_gru(train, validation, classes)
    scores = {name: Score() for name in ("copy_last", "unigram", "bigram", "trigram", "gru")}
    test_x, test_y = test
    for start in range(0, len(test_y), BATCH_SIZE):
        x, y = test_x[start : start + BATCH_SIZE], test_y[start : start + BATCH_SIZE]
        scores["copy_last"].add(x, y, exact_limit, guesses=x[:, -1], probabilities=None)
        with torch.inference_mode():
            neural = gru(torch.from_numpy(x)).softmax(dim=1).double().numpy()
        for name, probs in (
            ("unigram", np.broadcast_to(uni, (len(x), classes))),
            ("bigram", bi[x[:, -1]]),
            ("trigram", tri[x[:, -2], x[:, -1]]),
            ("gru", neural),
        ):
            scores[name].add(x, y, exact_limit, guesses=probs.argmax(axis=1), probabilities=probs)
    subsets = scores["trigram"]
    return {
        "dataset": db_path.name,
        "source": SOURCE,
        "duckdb": duckdb.__version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "seed": SEED,
        "observation_days": WINDOW_DAYS,
        "context_tokens": CONTEXT,
        "vocabulary_size": classes,
        "exact_training_tokens": exact_limit,
        "cohorts": {
            name: {
                "admissions": len(cohort),
                "first_day": cohort[0][0].isoformat(),
                "last_day": cohort[-1][0].isoformat(),
                "targets": len(split[1]),
            }
            for name, cohort, split in zip(
                ("train", "validation", "test"), cohorts, (train, validation, test), strict=True
            )
        },
        "test_exact_targets": subsets.exact,
        "test_changed_targets": subsets.changes,
        "validation_gru_log_loss_by_epoch": losses,
        "selected_gru_epoch": losses.index(min(losses)) + 1,
        "test_metrics": {name: score.report(name != "copy_last") for name, score in scores.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/aggregated_fixed_union.db"))
    db_path: Path = parser.parse_args().db
    print(json.dumps(benchmark(db_path), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
