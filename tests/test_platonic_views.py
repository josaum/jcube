import numpy as np

from examples.platonic_views import (
    LABEL_BUDGETS,
    PAIRINGS,
    ObservationViews,
    _training_pairs,
    fit_rotation,
    fit_spectral_encoder,
    run_seed,
)


def test_pairing_changes_only_the_assignment_of_training_endpoints() -> None:
    left = np.arange(12, dtype=float).reshape(2, 6, 1)
    views = ObservationViews(clean=left[0], left=left, right=left + 20)
    shuffled = np.array([2, 3, 0, 1])
    expected_right = (
        [26, 27, 28, 29, 20, 21, 22, 23],
        [20, 21, 22, 23, 26, 27, 28, 29],
        [27, 26, 29, 28, 21, 20, 23, 22],
        [28, 29, 26, 27, 22, 23, 20, 21],
    )
    for pairing, expected in zip(PAIRINGS, expected_right, strict=True):
        first, second = _training_pairs(views, pairing, encoder_end=4, shuffled=shuffled)
        np.testing.assert_array_equal(first.ravel(), [0, 1, 2, 3, 6, 7, 8, 9])
        np.testing.assert_array_equal(second.ravel(), expected)


def test_spectral_fit_preserves_whitening_and_selects_the_shared_direction() -> None:
    left = np.array([[-3.0, -2.0], [-1.0, 2.0], [1.0, -2.0], [3.0, 2.0]])
    right = left * [1, -1]
    encoder = fit_spectral_encoder(left, right, latent_dim=1)
    a, b = encoder.encode(left), encoder.encode(right)
    all_endpoints = np.vstack((a, b))
    np.testing.assert_allclose(all_endpoints.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(all_endpoints.T @ all_endpoints / len(all_endpoints), [[1.0]])
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose((-b) @ fit_rotation(-b, a), a, atol=1e-12)
    assert encoder.eigengap > 0


def test_matched_state_wins_controlled_alignment_and_transfer_fixture() -> None:
    scores = run_seed(42)
    matched = scores["matched_state"]
    transfer = f"a_to_b_mae_{min(LABEL_BUDGETS)}"
    for pairing in PAIRINGS[1:]:
        assert matched["alignment_rmse"] < scores[pairing]["alignment_rmse"]
        assert matched["checkpoint_accuracy"] > scores[pairing]["checkpoint_accuracy"]
        assert matched[transfer] < scores[pairing][transfer]
