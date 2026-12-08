from datetime import date, timedelta

import numpy as np
import pytest

pytest.importorskip("torch")

from examples.hospital_history_ablation import keep_suffix, reverse_older  # noqa: E402
from examples.hospital_next_token import (  # noqa: E402
    CONTEXT,
    WINDOW_DAYS,
    build_vocabulary,
    examples,
    split_admissions,
)


def test_simultaneous_events_enter_history_without_becoming_targets() -> None:
    day = date(2022, 1, 1)
    vocabulary, expected = build_vocabulary([(day, [["bed:1"], ["evolution:2"], ["exam:1"], ["device:2"]])])
    x, y = examples([(day, [["evolution:2"], ["bed:1", "exam:1"], ["device:3"], ["bed:1"]])], vocabulary)
    bed, exam, evolution = (vocabulary[token] for token in ("bed:1", "exam:1", "evolution:2"))
    unknown_device = vocabulary["device:<rare>"]
    pad = len(vocabulary)
    assert expected == 4
    np.testing.assert_array_equal(y, [unknown_device, bed])
    np.testing.assert_array_equal(x[0], [pad] * (CONTEXT - 3) + [evolution, bed, exam])
    np.testing.assert_array_equal(x[1], [pad] * (CONTEXT - 4) + [evolution, bed, exam, unknown_device])


def test_split_embargo_keeps_full_admission_windows_earlier_than_next_cohort() -> None:
    day = date(2022, 1, 1)
    timeline = [["bed:1"], ["bed:2"]]
    rows = [(day + timedelta(days=i), timeline) for i in range(100)]
    train, validation, test = split_admissions(rows)
    assert train[-1][0] + timedelta(days=WINDOW_DAYS) < validation[0][0]
    assert validation[-1][0] + timedelta(days=WINDOW_DAYS) < test[0][0]


def test_history_ablation_preserves_padding_and_the_recent_suffix() -> None:
    pad = 99
    tokens = np.array(
        [
            [pad, pad, pad, pad, pad, pad, pad, 2],
            [pad, pad, pad, 10, 11, 12, 1, 2],
            [3, 4, 5, 6, 7, 8, 1, 2],
        ]
    )
    original = tokens.copy()
    masked = keep_suffix(tokens, pad)
    np.testing.assert_array_equal(masked[:, :-2], np.full((3, 6), pad))
    np.testing.assert_array_equal(masked[:, -2:], tokens[:, -2:])
    np.testing.assert_array_equal(
        reverse_older(tokens, pad),
        [
            [pad, pad, pad, pad, pad, pad, pad, 2],
            [pad, pad, pad, 12, 11, 10, 1, 2],
            [8, 7, 6, 5, 4, 3, 1, 2],
        ],
    )
    np.testing.assert_array_equal(tokens, original)
