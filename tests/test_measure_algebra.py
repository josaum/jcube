"""Unit tests for typed spaces, atoms, measures, morphisms, and Arrow interchange."""

from __future__ import annotations

import math

import numpy as np
import pytest

from event_jepa_cube.measure_algebra import (
    AffineMorphism,
    Atom,
    ConstraintMorphism,
    DerivationMorphism,
    IdentityMorphism,
    JEPAPredictMorphism,
    Measure,
    OrthogonalMorphism,
    Space,
    SpaceMismatchError,
    TailFlowMorphism,
    ValueKind,
    atoms_from_arrow,
    atoms_to_arrow,
    combine_measures,
    compare_atoms,
    measures_from_arrow,
    measures_to_arrow,
    spaces_from_arrow,
    spaces_to_arrow,
)
from event_jepa_cube.measure_diagnostics import generalized_entropy_bits, kl_divergence_bits


def _space(space_id: str = "embed", dim: int = 2) -> Space:
    return Space(space_id=space_id, version="1", dimension=dim, geometry="euclidean", metric="l2")


def test_space_mismatch_without_morphism() -> None:
    left = Atom(_space("a"), (1.0, 0.0), atom_id="L")
    right = Atom(_space("b"), (1.0, 0.0), atom_id="R")
    with pytest.raises(SpaceMismatchError, match="explicit Morphism"):
        compare_atoms(left, right)


def test_identity_preserves_gaussian_parameters() -> None:
    space = _space()
    gaussian = Measure.gaussian(space, (0.0, 0.0), (1.0, 1.0), n_particles=2, seed=1)
    transported = IdentityMorphism(space).apply(gaussian)
    assert transported.kind is gaussian.kind
    assert transported.mean == gaussian.mean
    assert transported.scale == gaussian.scale


def test_identity_and_affine_morphisms() -> None:
    space = _space()
    atom = Atom(space, (1.0, 2.0), atom_id="x")
    ident = IdentityMorphism(space)
    assert ident.apply_atom(atom).coordinates == (1.0, 2.0)
    target = _space("proj", dim=1)
    affine = AffineMorphism(
        morphism_id="sum",
        source=space,
        target=target,
        weight=((1.0,), (1.0,)),
        bias=(0.0,),
    )
    mapped = affine.apply_atom(atom)
    assert mapped.space.space_id == "proj"
    assert mapped.coordinates[0] == pytest.approx(3.0)
    composed = ident.then(affine)
    assert composed.apply_atom(atom).coordinates[0] == pytest.approx(3.0)


def test_combine_requires_compatible_spaces() -> None:
    a = Measure.dirac(_space("a"), (0.0, 1.0))
    b = Measure.dirac(_space("b"), (1.0, 0.0))
    with pytest.raises(SpaceMismatchError):
        combine_measures(a, b)
    mixed = combine_measures(a, Measure.dirac(_space("a"), (1.0, 0.0)))
    assert mixed.space.space_id == "a"
    assert len(mixed.particles) == 2


def test_constraint_and_derivation_morphisms() -> None:
    space = Space("bmi.inputs", "1", 2)
    target = Space("bmi", "1", 1, geometry="interval")
    atom = Atom(space, (81.0, 1.8))
    bmi = DerivationMorphism("bmi", space, target, "bmi").apply_atom(atom)
    assert bmi.coordinates[0] == pytest.approx(81.0 / (1.8 * 1.8))
    with pytest.raises(ValueError, match="empty"):
        ConstraintMorphism("clip", target, low=(0.0,), high=(20.0,)).apply(bmi.as_measure())


def test_tailflow_morphism_pushforward() -> None:
    source = Space("panel", "1", 2)
    target = Space("score", "1", 1, geometry="interval")
    morphism = TailFlowMorphism("tf", source, target, ("glucose", "sodium"), nu=4.0)
    measure = Measure.empirical(source, [(5.4, 140.0), (11.8, 141.0), (6.0, 139.5), (5.9, 140.2)])
    scores = morphism.apply(measure)
    assert scores.space.space_id == "score"
    assert scores.as_matrix().shape == (4, 1)
    assert np.all(np.isfinite(scores.as_matrix()))


def test_orthogonal_morphism_from_pairs() -> None:
    rng = np.random.default_rng(0)
    source = rng.normal(size=(12, 3))
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    target = source @ rotation
    src_space = Space("src", "1", 3)
    tgt_space = Space("tgt", "1", 3)
    morphism = OrthogonalMorphism.from_pairs(src_space, tgt_space, source, target)
    mapped = morphism.apply(Measure.empirical(src_space, source))
    assert mapped.space.compatible_with(tgt_space)
    recon = mapped.as_matrix()
    assert recon.shape == target.shape


def test_arrow_roundtrip_spaces_atoms_measures() -> None:
    space = _space()
    atoms = [Atom(space, (0.1, 0.2), atom_id="a0"), Atom(space, (0.3, 0.4), atom_id="a1")]
    measures = [
        Measure.dirac(space, (0.1, 0.2)),
        Measure.gaussian(space, (0.0, 0.0), (1.0, 1.0), seed=1),
        Measure.missing(space),
        Measure.uniform(space, (-1.0, -1.0), (1.0, 1.0), value_kind=ValueKind.BOUNDED),
    ]
    space_tbl = spaces_to_arrow([space])
    restored_spaces = {(s.space_id, s.version): s for s in spaces_from_arrow(space_tbl)}
    restored_atoms = atoms_from_arrow(atoms_to_arrow(atoms), restored_spaces)
    restored_measures = measures_from_arrow(measures_to_arrow(measures), restored_spaces)
    assert [a.atom_id for a in restored_atoms] == ["a0", "a1"]
    assert restored_atoms[0].coordinates == pytest.approx((0.1, 0.2))
    assert [m.kind for m in restored_measures] == [m.kind for m in measures]
    assert restored_measures[2].value_kind is ValueKind.MISSING


def test_kl_divergence_respects_disjoint_dirac_support() -> None:
    space = Space("score", "1", 1, geometry="interval")
    left = Measure.dirac(space, (0.0,))
    right = Measure.dirac(space, (100.0,))
    assert math.isinf(kl_divergence_bits(left, right))
    assert kl_divergence_bits(left, left) == pytest.approx(0.0, abs=1e-9)


def test_metric_is_part_of_space_compatibility() -> None:
    left = Space("embed", "1", 2, geometry="euclidean", metric="l2")
    right = Space("embed", "1", 2, geometry="euclidean", metric="cosine")
    with pytest.raises(SpaceMismatchError, match="explicit Morphism"):
        compare_atoms(Atom(left, (1.0, 0.0)), Atom(right, (0.0, 1.0)))


def test_weighted_mutual_information_uses_particle_mass() -> None:
    from event_jepa_cube.measure_diagnostics import mutual_information_bits

    space = Space("score", "1", 1, geometry="interval")
    measure = Measure.empirical(space, [(0.0,), (1.0,)], weights=(0.999, 0.001))
    mi = mutual_information_bits(measure, measure)
    assert mi < 0.05


def test_paired_subsampling_keeps_positive_weight_mass() -> None:
    from event_jepa_cube.measure_diagnostics import mutual_information_bits

    space = Space("grade", "1", 1, geometry="discrete")
    particles = [(0.0,), (1.0,), *([(0.0,)] * 2000)]
    weights = [0.5, 0.5, *([0.0] * 2000)]
    measure = Measure.empirical(space, particles, weights=weights)
    assert mutual_information_bits(measure, measure) == pytest.approx(1.0, abs=1e-9)


def test_mutual_information_does_not_reweight_subsampled_particles() -> None:
    from event_jepa_cube.measure_diagnostics import mutual_information_bits

    space = Space("grade", "1", 1, geometry="discrete")
    particles = [(0.0,)] * 1000 + [(1.0,)] * 9000
    weights = [0.5 / 1000.0] * 1000 + [0.5 / 9000.0] * 9000
    measure = Measure.empirical(space, particles, weights=weights)
    assert mutual_information_bits(measure, measure) == pytest.approx(1.0, abs=1e-9)


def test_mutual_information_requires_matching_particle_masses() -> None:
    from event_jepa_cube.measure_diagnostics import mutual_information_bits

    space = Space("grade", "1", 1, geometry="discrete")
    left = Measure.empirical(space, [(0.0,), (1.0,)], weights=(0.5, 0.5))
    right = Measure.empirical(space, [(0.0,), (1.0,)], weights=(0.999, 0.001))
    with pytest.raises(ValueError, match="matching particle masses"):
        mutual_information_bits(left, right)
    with pytest.raises(ValueError, match="matching particle masses"):
        mutual_information_bits(right, left)


def test_continuous_mutual_information_uses_each_marginal_support() -> None:
    from event_jepa_cube.measure_diagnostics import mutual_information_bits

    space = Space("score", "1", 1, geometry="interval")
    left = Measure.empirical(space, [(0.0,), (1.0,)])
    right = Measure.empirical(space, [(1000.0,), (1001.0,)])
    assert mutual_information_bits(left, right) == pytest.approx(1.0, abs=1e-9)


def test_mutual_information_ignores_zero_mass_bin_outliers() -> None:
    from event_jepa_cube.measure_diagnostics import mutual_information_bits

    space = Space("score", "1", 1, geometry="interval")
    measure = Measure.empirical(space, [(0.0,), (1.0,), (1_000_000.0,)], weights=(0.5, 0.5, 0.0))
    assert mutual_information_bits(measure, measure) == pytest.approx(1.0, abs=1e-9)


def test_geometry_report_entropy_uses_transported_right_measure() -> None:
    from event_jepa_cube.measure_algebra import AffineMorphism
    from event_jepa_cube.measure_diagnostics import geometry_report

    space = Space("score", "1", 1, geometry="interval")
    left = Measure.dirac(space, (0.0,))
    right = Measure.empirical(space, [(0.0,), (1.0,), (2.0,)])
    collapse = AffineMorphism("zero", space, space, weight=((0.0,),), bias=(0.0,))
    report = geometry_report(left, right, morphism=collapse)
    assert report["entropy_right_bits"] == pytest.approx(0.0)
    assert report["entropy_delta_bits"] == pytest.approx(0.0)


def test_mmd_bandwidth_uses_both_measures() -> None:
    from event_jepa_cube.measure_diagnostics import rbf_mmd

    space = Space("score", "1", 1, geometry="interval")
    left = Measure.dirac(space, (0.0,))
    right = Measure.empirical(space, [(-8.0,), (8.0,), (-7.5,), (7.5,)])
    forward = rbf_mmd(left, right, seed=1)
    reverse = rbf_mmd(right, left, seed=1)
    assert forward == pytest.approx(reverse, rel=0.25, abs=0.05)


def test_multidimensional_mutual_information_uses_coordinates() -> None:
    from event_jepa_cube.measure_diagnostics import mutual_information_bits

    space = Space("embed", "1", 2)
    measure = Measure.empirical(space, [(1.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.0, 1.0)])
    assert mutual_information_bits(measure, measure) > 0.5


def test_hamming_distance_ignores_category_code_order() -> None:
    space = Space("grade", "1", 1, geometry="discrete", metric="hamming")
    left = Atom(space, (0.0,))
    mid = Atom(space, (1.0,))
    right = Atom(space, (2.0,))
    assert left.distance(mid) == pytest.approx(1.0)
    assert left.distance(right) == pytest.approx(1.0)


def test_constraint_preserves_missing_value_kind() -> None:
    space = Space("age", "1", 1, geometry="interval")
    missing = Measure.missing(space, low=(0.0,), high=(120.0,))
    clipped = ConstraintMorphism("age-bounds", space, low=(0.0,), high=(80.0,)).apply(missing)
    assert clipped.value_kind is ValueKind.MISSING


def test_collapsed_missing_constraint_has_zero_entropy() -> None:
    space = Space("score", "1", 1, geometry="interval")
    missing = Measure.missing(space)
    collapsed = ConstraintMorphism("point", space, low=(0.0,), high=(0.0,)).apply(missing)
    assert collapsed.value_kind is ValueKind.MISSING
    assert generalized_entropy_bits(missing) == pytest.approx(1.0)
    assert generalized_entropy_bits(collapsed) == pytest.approx(0.0)


def test_entropy_degeneracy_is_translation_invariant() -> None:
    space = Space("offset", "1", 1, geometry="interval")
    local = Measure.uniform(space, (0.0,), (1.0,), value_kind=ValueKind.BOUNDED)
    shifted = Measure.uniform(space, (1_000_000.0,), (1_000_001.0,), value_kind=ValueKind.BOUNDED)
    assert generalized_entropy_bits(local) == pytest.approx(0.0)
    assert generalized_entropy_bits(shifted) == pytest.approx(0.0)


def test_identity_transport_preserves_paired_cka() -> None:
    from event_jepa_cube.measure_algebra import IdentityMorphism
    from event_jepa_cube.measure_diagnostics import linear_cka

    space = Space("embed", "1", 3)
    measure = Measure.empirical(space, [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0)])
    assert linear_cka(measure, measure, morphism=IdentityMorphism(space)) == pytest.approx(1.0, abs=1e-9)


def test_high_dimensional_entropy_uses_all_axes() -> None:
    space = Space("embed", "1", 17)
    particles = []
    for i in range(8):
        row = [0.0] * 17
        row[16] = float(i)
        particles.append(tuple(row))
    measure = Measure.empirical(space, particles)
    assert generalized_entropy_bits(measure, bins=16, n=64) > 0.5


def test_jepa_required_native_reraises_kernel_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JCUBE_REQUIRE_NATIVE", "1")

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("JCube learning kernel unavailable")

    monkeypatch.setattr("event_jepa_cube.native_learning.predict_sequence", _boom)
    space = Space("series", "1", 1, geometry="interval")
    history = Measure.empirical(space, [(0.0,), (1.0,), (2.0,), (3.0,)])
    with pytest.raises(RuntimeError, match="learning kernel unavailable"):
        JEPAPredictMorphism("jepa", space, space).apply(history)


def test_jepa_falls_back_when_native_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JCUBE_REQUIRE_NATIVE", raising=False)

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("JCube learning kernel unavailable")

    monkeypatch.setattr("event_jepa_cube.native_learning.predict_sequence", _boom)
    space = Space("series", "1", 1, geometry="interval")
    history = Measure.empirical(space, [(0.0,), (1.0,), (2.0,), (3.0,)])
    future = JEPAPredictMorphism("jepa", space, space).apply(history)
    assert future.value_kind is ValueKind.FUTURE
    assert np.all(np.isfinite(future.as_matrix()))


def test_tailflow_required_native_reraises_missing_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JCUBE_REQUIRE_NATIVE", "1")
    monkeypatch.setattr("event_jepa_cube.native_graph.tailflow_score_table", lambda *_args, **_kwargs: None)
    source = Space("panel", "1", 2)
    target = Space("score", "1", 1, geometry="interval")
    morphism = TailFlowMorphism("tf", source, target, ("glucose", "sodium"), nu=4.0)
    measure = Measure.empirical(source, [(5.4, 140.0), (11.8, 141.0)])
    with pytest.raises(RuntimeError, match="JCUBE_REQUIRE_NATIVE=1"):
        morphism.apply(measure)


def test_combine_dirac_and_gaussian_builds_mixture() -> None:
    from event_jepa_cube.measure_algebra import MeasureKind

    space = Space("mix", "1", 1, geometry="interval")
    mixed = combine_measures(Measure.dirac(space, (0.0,)), Measure.gaussian(space, (1.0,), (0.5,), n_particles=8))
    assert mixed.kind is MeasureKind.MIXTURE
    assert mixed.atom_weight == pytest.approx(0.5)
    assert mixed.continuous_kind is MeasureKind.GAUSSIAN
    assert mixed.particles == ((0.0,),)
    assert mixed.mean == (1.0,)


def test_invertible_affine_preserves_gaussian_parameters() -> None:
    space = Space("aff", "1", 1, geometry="interval")
    gaussian = Measure.gaussian(space, (1.0,), (2.0,), n_particles=8)
    morphism = AffineMorphism("scale", space, space, ((3.0,),), (4.0,))
    pushed = morphism.apply(gaussian)
    assert pushed.kind.value == "gaussian"
    assert pushed.mean == pytest.approx((7.0,))
    assert pushed.scale == pytest.approx((6.0,))
    assert morphism.log_det_jacobian()[0] == pytest.approx(math.log(3.0))
    restored = morphism.inverse().apply(pushed)
    assert restored.mean == pytest.approx((1.0,))
    atom = morphism.apply(Measure.dirac(space, (1.0,)))
    assert atom.kind.value == "dirac"
    assert atom.particles == ((7.0,),)


def test_orthogonal_rejects_non_orthogonal_matrix() -> None:
    space = Space("rot", "1", 1, geometry="interval")
    with pytest.raises(ValueError, match="Q\\^T Q"):
        OrthogonalMorphism("bad", space, space, ((5.0,),), (0.0,), (0.0,))


def test_uniform_constraint_conditions_support() -> None:
    space = Space("box", "1", 1, geometry="interval")
    prior = Measure.uniform(space, (0.0,), (10.0,))
    conditioned = ConstraintMorphism("cut", space, low=(0.0,), high=(2.0,)).apply(prior)
    assert conditioned.kind.value == "uniform"
    assert conditioned.low == (0.0,)
    assert conditioned.high == (2.0,)
    draws = conditioned.sample(64, seed=1)
    assert float(draws.min()) >= 0.0
    assert float(draws.max()) <= 2.0
    assert float(np.mean(np.isclose(draws, 2.0))) < 0.2


def test_vocabulary_constraint_renormalizes_allowed_mass() -> None:
    space = Space("grade", "1", 1, geometry="discrete", metric="hamming")
    prior = Measure.empirical(space, [(0.0,), (1.0,), (2.0,)], weights=(0.2, 0.3, 0.5))
    conditioned = ConstraintMorphism("vocab", space, allowed=(1.0, 2.0)).apply(prior)
    masses = {particle[0]: weight for particle, weight in zip(conditioned.particles, conditioned.weights, strict=True)}
    assert 0.0 not in masses
    assert masses[1.0] == pytest.approx(0.375)
    assert masses[2.0] == pytest.approx(0.625)
    with pytest.raises(ValueError, match="zero remaining mass"):
        ConstraintMorphism("vocab", space, allowed=(1.0,)).apply(Measure.dirac(space, (0.0,)))


def test_analytic_entropy_and_support_mismatch_kl() -> None:
    from event_jepa_cube.measure_algebra import MeasureKind

    space = Space("info", "1", 1, geometry="interval")
    uniform = Measure.uniform(space, (0.0,), (4.0,))
    gaussian = Measure.gaussian(space, (0.0,), (1.0,), n_particles=8)
    assert generalized_entropy_bits(uniform) == pytest.approx(2.0)
    assert generalized_entropy_bits(gaussian) == pytest.approx(0.5 * math.log2(2.0 * math.pi * math.e))
    assert math.isinf(kl_divergence_bits(Measure.dirac(space, (0.0,)), Measure.dirac(space, (5.0,))))
    assert math.isinf(kl_divergence_bits(Measure.dirac(space, (0.0,)), gaussian))
    mixed = combine_measures(Measure.dirac(space, (0.0,)), gaussian)
    assert mixed.kind is MeasureKind.MIXTURE
    assert math.isinf(kl_divergence_bits(mixed, gaussian))


@pytest.mark.parametrize("scale", [-1.0, -1e-14, 1e-14])
def test_student_t_entropy_uses_absolute_scale(scale: float) -> None:
    space = _space(dim=1)
    unit = Measure.student_t(space, (0.0,), (1.0,), df=4.0)
    scaled = Measure.student_t(space, (0.0,), (scale,), df=4.0)
    expected = generalized_entropy_bits(unit) + math.log2(abs(scale))
    assert generalized_entropy_bits(scaled) == pytest.approx(expected)


def test_continuous_combination_keeps_both_gaussian_components() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    left = Measure.gaussian(space, (0.0,), (1.0,), n_particles=8)
    right = Measure.gaussian(space, (100.0,), (1.0,), n_particles=8)
    combined = combine_measures(left, right)
    assert combined.mean_vector()[0] == pytest.approx(50.0)
    assert combined.sample(512, seed=1).mean() == pytest.approx(50.0, abs=8.0)


def test_combining_identity_derivations_preserves_point_support() -> None:
    space = _space(dim=1)
    derived = DerivationMorphism("id", space, space, "identity").apply(Measure.dirac(space, (0.0,)))
    combined = combine_measures(derived, derived)
    np.testing.assert_array_equal(combined.sample(128, seed=3), np.zeros((128, 1)))
    assert generalized_entropy_bits(combined) == 0.0


@pytest.mark.parametrize("kind", ["computable", "predictive"])
def test_combining_weighted_particles_preserves_support_and_mass(kind: str) -> None:
    from event_jepa_cube.measure_algebra import MeasureKind

    space = _space(dim=1)
    law = Measure.empirical(space, [(1.0,), (3.0,)], [0.75, 0.25], kind=MeasureKind(kind))
    mixed = combine_measures(Measure.dirac(space, (2.0,)), law)
    assert mixed.mean_vector()[0] == pytest.approx(1.75)
    continuous = mixed.continuous_component()
    assert continuous is not None and continuous.kind is law.kind
    assert continuous.particles == law.particles
    assert continuous.weights == law.weights
    pooled = combine_measures(mixed, law)
    restored = measures_from_arrow(measures_to_arrow([pooled]), {(space.space_id, space.version): space})[0]
    draws = restored.sample(4096, seed=7)
    assert set(draws[:, 0]) == {1.0, 2.0, 3.0}
    assert np.mean(draws == 3.0) == pytest.approx(0.75 * 0.25, abs=0.02)
    conditioned = ConstraintMorphism("cut", space, low=(2.0,), high=(3.0,)).apply(restored)
    assert conditioned.atom_weight == pytest.approx(4.0 / 7.0)
    assert set(conditioned.sample(128, seed=7)[:, 0]) == {2.0, 3.0}
    only_atom = ConstraintMorphism("atom", space, low=(1.5,), high=(2.5,)).apply(restored)
    assert only_atom.atom_weight == 1.0
    assert only_atom.particles == ((2.0,),)
    shifted = AffineMorphism("shift", space, space, ((1.0,),), (4.0,)).apply(restored)
    assert set(shifted.sample(128, seed=7)[:, 0]) == {5.0, 6.0, 7.0}


def test_mixture_means_respect_conditioned_components() -> None:
    space = _space(dim=1)
    gaussian = Measure.gaussian(space, (0.0,), (1.0,))
    bounded = ConstraintMorphism("cut", space, low=(1.0,), high=(2.0,)).apply(gaussian)
    combined = combine_measures(bounded, bounded)
    assert combined.mean_vector()[0] == pytest.approx(1.3831690466)
    assert combined.mean == pytest.approx(bounded.mean_vector())
    mixed = combine_measures(Measure.dirac(space, (0.0,)), combined)
    assert mixed.mean_vector()[0] == pytest.approx(0.5 * bounded.mean_vector()[0])


def test_mixed_kl_includes_atom_weight_divergence() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    atom = Measure.dirac(space, (0.0,))
    gaussian = Measure.gaussian(space, (0.0,), (1.0,), n_particles=8)
    left = Measure.mixture(space, atom, gaussian, atom_weight=0.1)
    right = Measure.mixture(space, atom, gaussian, atom_weight=0.9)
    expected = 0.1 * math.log2(0.1 / 0.9) + 0.9 * math.log2(0.9 / 0.1)
    assert kl_divergence_bits(left, right) == pytest.approx(expected)


def test_mixture_conditioning_renormalizes_atom_weight() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    mixed = Measure.mixture(
        space,
        Measure.dirac(space, (0.0,)),
        Measure.uniform(space, (0.0,), (10.0,)),
        atom_weight=0.5,
    )
    conditioned = ConstraintMorphism("cut", space, low=(0.0,), high=(1.0,)).apply(mixed)
    assert conditioned.atom_weight == pytest.approx(10.0 / 11.0)
    shifted = ConstraintMorphism("shift", space, low=(1.0,), high=(2.0,)).apply(mixed)
    assert shifted.kind.value == "uniform"
    assert shifted.low == (1.0,)
    assert shifted.high == (2.0,)


def test_mixture_conditioning_checks_fixed_uniform_coordinates_as_points() -> None:
    space = _space()
    line = Measure.uniform(space, (0.0, 0.0), (0.0, 1.0))
    mixed = combine_measures(Measure.dirac(space, (0.0, 0.0)), line)
    full = ConstraintMorphism("full", space, low=(-1.0, -1.0), high=(1.0, 2.0))
    assert full.apply(mixed).atom_weight == pytest.approx(0.5)
    assert full.apply(combine_measures(line, line)).mean_vector() == pytest.approx((0.0, 0.5))

    half = ConstraintMorphism("half", space, low=(0.0, 0.0), high=(0.0, 0.5))
    assert half.apply(mixed).atom_weight == pytest.approx(2.0 / 3.0)
    excluded = ConstraintMorphism("outside", space, low=(1.0, 0.0), high=(2.0, 1.0))
    with pytest.raises(ValueError, match="empty"):
        excluded.apply(mixed)


def test_student_t_mixture_conditioning_uses_student_t_mass() -> None:
    space = _space(dim=1)
    student = Measure.student_t(space, (0.0,), (1.0,), df=4.0)
    cut = ConstraintMorphism("cut", space, low=(-1.0,), high=(1.0,))
    # Integrating the standard t4 density on [-1, 1] gives 7 / (5 sqrt(5)).
    mass = 7.0 / (5.0 * math.sqrt(5.0))
    mixed = combine_measures(Measure.dirac(space, (0.0,)), student)
    assert cut.apply(mixed).atom_weight == pytest.approx(1.0 / (1.0 + mass))

    cauchy = Measure.student_t(space, (0.0,), (1.0,), df=1.0)
    bounded = cut.apply(combine_measures(student, cauchy))
    weights = [record["weight"] for record in bounded.params["continuous_components"]]
    assert weights == pytest.approx([mass / (mass + 0.5), 0.5 / (mass + 0.5)])


def test_student_t_conditioning_at_normal_limit() -> None:
    space = _space(dim=1)
    student = Measure.student_t(space, (0.0,), (1.0,), df=1e20)
    mixed = combine_measures(Measure.dirac(space, (0.0,)), student)
    cut = ConstraintMorphism("cut", space, low=(-2.0,), high=(2.0,))
    assert cut.apply(mixed).atom_weight == pytest.approx(1.0 / (1.0 + math.erf(math.sqrt(2.0))))


def test_student_t_conditioning_accounts_for_previous_bounds() -> None:
    space = _space(dim=1)
    cauchy = Measure.student_t(space, (1.0,), (2.0,), df=1.0)
    prior = ConstraintMorphism("wide", space, low=(1.0,), high=(5.0,)).apply(cauchy)
    mixed = combine_measures(Measure.dirac(space, (4.0,)), prior)
    bounded = ConstraintMorphism("narrow", space, low=(3.0,), high=(5.0,)).apply(mixed)
    survival = (math.atan(2.0) - math.atan(1.0)) / math.atan(2.0)
    assert bounded.atom_weight == pytest.approx(1.0 / (1.0 + survival))


@pytest.mark.parametrize("df", [1.0, 4.0])
def test_mixed_student_t_uses_conditional_mean_independent_of_atom_particles(df: float) -> None:
    space = _space(dim=1)
    student = Measure.student_t(space, (0.0,), (1.0,), df=df)
    bounded = ConstraintMorphism("cut", space, low=(1.0,), high=(2.0,)).apply(student)
    # Independent quadrature of the unnormalized density over [1, 2].
    x = np.linspace(1.0, 2.0, 10000, endpoint=False) + 0.00005
    expected = np.average(x, weights=(1.0 + x * x / df) ** (-(df + 1.0) / 2.0))
    assert combine_measures(bounded, bounded).mean_vector()[0] == pytest.approx(expected)
    mixed = combine_measures(Measure.dirac(space, (1.0,)), bounded)
    assert mixed.mean_vector()[0] == pytest.approx(0.5 * (1.0 + expected))


def test_orthogonal_swap_transforms_anisotropic_scale_and_bounds() -> None:
    space = Space("rot", "1", 2)
    swap = OrthogonalMorphism("swap", space, space, ((0.0, 1.0), (1.0, 0.0)), (0.0, 0.0), (0.0, 0.0))
    gaussian = swap.apply(Measure.gaussian(space, (0.0, 0.0), (1.0, 10.0), n_particles=8))
    uniform = swap.apply(Measure.uniform(space, (0.0, 10.0), (1.0, 20.0)))
    assert gaussian.scale == pytest.approx((10.0, 1.0))
    assert uniform.low == pytest.approx((10.0, 0.0))
    assert uniform.high == pytest.approx((20.0, 1.0))


def test_affine_shear_of_small_gaussian_preserves_correlation() -> None:
    space = _space()
    gaussian = Measure.gaussian(space, (0.0, 0.0), (1e-5, 1e-5))
    shear = AffineMorphism("shear", space, space, ((1.0, 1.0), (0.0, 1.0)), (0.0, 0.0))
    # The covariance is only 1e-10, but the correlation is 1 / sqrt(2).
    pushed = shear.apply(gaussian)
    assert pushed.kind.value == "empirical"
    np.testing.assert_allclose(pushed.as_matrix(), gaussian.as_matrix() @ shear.weight)
    assert shear.apply(combine_measures(gaussian, gaussian)).kind.value == "empirical"


@pytest.mark.parametrize("scale", [1e-5, 1.0, 1e8, 1e160])
def test_rotation_of_isotropic_gaussian_preserves_scale(scale: float) -> None:
    space = _space()
    gaussian = Measure.gaussian(space, (0.0, 0.0), (scale, scale))
    q = math.sqrt(0.5)
    rotation = OrthogonalMorphism("rotate", space, space, ((q, -q), (q, q)), (0.0, 0.0), (0.0, 0.0))
    pushed = rotation.apply(gaussian)
    assert pushed.kind is gaussian.kind
    assert pushed.scale == pytest.approx((scale, scale))


def test_gaussian_covariance_uses_the_same_minimum_scale_as_sampling() -> None:
    space = _space()
    gaussian = Measure.gaussian(space, (0.0, 0.0), (1e-14, 1e-15))
    q = math.sqrt(0.5)
    rotation = OrthogonalMorphism("rotate", space, space, ((q, -q), (q, q)), (0.0, 0.0), (0.0, 0.0))
    pushed = rotation.apply(gaussian)
    assert pushed.kind is gaussian.kind
    assert pushed.scale == pytest.approx((1e-12, 1e-12), abs=1e-24)


def test_rotation_of_independent_student_t_coordinates_uses_particles() -> None:
    space = _space()
    t = Measure.student_t(space, (0.0, 0.0), (1.0, 1.0), df=6.0)
    q = math.sqrt(0.5)
    rotation = OrthogonalMorphism("rotate", space, space, ((q, -q), (q, q)), (0.0, 0.0), (0.0, 0.0))
    pushed = rotation.apply(t)
    assert pushed.kind.value == "empirical"
    np.testing.assert_allclose(pushed.as_matrix(), t.as_matrix() @ rotation.rotation)

    gaussian = Measure.gaussian(space, (0.0, 0.0), (1.0, 1.0))
    assert rotation.apply(gaussian).kind is gaussian.kind
    assert rotation.apply(combine_measures(gaussian, t)).kind.value == "empirical"


def test_scaled_permutation_preserves_independent_student_t_coordinates() -> None:
    space = _space()
    t = Measure.student_t(space, (1.0, 2.0), (2.0, 3.0), df=6.0)
    bounded = ConstraintMorphism("cut", space, low=(-1.0, -2.0), high=(3.0, 6.0)).apply(t)
    swap = AffineMorphism("swap", space, space, ((0.0, 2.0), (-3.0, 0.0)), (1.0, 2.0))
    pushed = swap.apply(bounded)
    assert pushed.kind is t.kind
    assert pushed.df == t.df
    assert pushed.mean == pytest.approx((-5.0, 4.0))
    assert pushed.scale == pytest.approx((9.0, 4.0))
    assert pushed.low == pytest.approx((-17.0, 0.0))
    assert pushed.high == pytest.approx((7.0, 8.0))


def test_truncated_gaussian_kl_respects_support() -> None:
    space = Space("trunc", "1", 1, geometry="interval")
    base = Measure.gaussian(space, (0.0,), (1.0,), n_particles=8)
    left = Measure(
        space=space,
        kind=base.kind,
        value_kind=base.value_kind,
        particles=base.particles,
        weights=base.weights,
        mean=base.mean,
        scale=base.scale,
        low=(-2.0,),
        high=(-1.0,),
        atom_weight=0.0,
        continuous_kind=base.kind,
    )
    right = Measure(
        space=space,
        kind=base.kind,
        value_kind=base.value_kind,
        particles=base.particles,
        weights=base.weights,
        mean=base.mean,
        scale=base.scale,
        low=(1.0,),
        high=(2.0,),
        atom_weight=0.0,
        continuous_kind=base.kind,
    )
    assert math.isinf(kl_divergence_bits(left, right))


def test_bounded_student_t_mean_stays_inside_support() -> None:
    space = Space("tail", "1", 1, geometry="interval")
    base = Measure.student_t(space, (0.0,), (1.0,), df=4.0, n_particles=32)
    bounded = Measure(
        space=space,
        kind=base.kind,
        value_kind=base.value_kind,
        particles=base.particles,
        weights=base.weights,
        mean=base.mean,
        scale=base.scale,
        df=base.df,
        low=(1.0,),
        high=(2.0,),
        atom_weight=0.0,
        continuous_kind=base.kind,
    )
    mean = float(bounded.mean_vector()[0])
    assert 1.0 <= mean <= 2.0


def test_constraint_apply_atom_rejects_infeasible_atoms() -> None:
    space = Space("box", "1", 1, geometry="interval")
    with pytest.raises(ValueError, match="empty"):
        ConstraintMorphism("bounds", space, low=(0.0,), high=(1.0,)).apply_atom(Atom(space, (10.0,)))


def test_arrow_roundtrip_preserves_measure_params() -> None:
    space = Space("age", "1", 1, geometry="interval")
    measure = Measure(
        space=space,
        kind=Measure.dirac(space, (150.0,)).kind,
        value_kind=ValueKind.BOUNDED,
        particles=((150.0,),),
        weights=(1.0,),
        mean=(150.0,),
        low=(0.0,),
        high=(120.0,),
        params={"bounds_violation": True, "observed": 150.0},
        atom_weight=1.0,
    )
    restored = measures_from_arrow(measures_to_arrow([measure]), {(space.space_id, space.version): space})[0]
    assert restored.params["bounds_violation"] is True
    assert restored.params["observed"] == 150.0


def test_geometry_report_entropy_delta_uses_requested_seed() -> None:
    from event_jepa_cube.measure_diagnostics import geometry_report

    space = Space("score", "1", 1, geometry="interval")
    left = Measure.empirical(space, [(0.0,), (1.0,), (2.0,), (3.0,)])
    right = Measure.gaussian(space, (0.0,), (1.0,), n_particles=16, seed=3)
    report = geometry_report(left, right, seed=7)
    assert report["entropy_delta_bits"] == pytest.approx(report["entropy_right_bits"] - report["entropy_left_bits"])


def test_bounded_continuous_mixture_samples_stay_conditioned() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    left = Measure.gaussian(space, (1.5,), (0.2,), n_particles=8)
    right = Measure.gaussian(space, (1.6,), (0.2,), n_particles=8)
    left = Measure(
        space=space,
        kind=left.kind,
        value_kind=left.value_kind,
        particles=left.particles,
        weights=left.weights,
        mean=left.mean,
        scale=left.scale,
        low=(1.0,),
        high=(2.0,),
        atom_weight=0.0,
        continuous_kind=left.kind,
    )
    right = Measure(
        space=space,
        kind=right.kind,
        value_kind=right.value_kind,
        particles=right.particles,
        weights=right.weights,
        mean=right.mean,
        scale=right.scale,
        low=(1.0,),
        high=(2.0,),
        atom_weight=0.0,
        continuous_kind=right.kind,
    )
    draws = combine_measures(left, right).sample(64, seed=1)
    assert float(draws.min()) >= 1.0
    assert float(draws.max()) <= 2.0


def test_identity_affine_preserves_continuous_mixture_components() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    mixed = combine_measures(
        Measure.gaussian(space, (0.0,), (1.0,), n_particles=8),
        Measure.gaussian(space, (100.0,), (1.0,), n_particles=8),
    )
    pushed = AffineMorphism("id", space, space, ((1.0,),), (0.0,)).apply(mixed)
    assert pushed.kind.value == "mixture"
    assert pushed.params["continuous_components"]
    assert pushed.sample(256, seed=1).std() > 10.0


def test_combining_mixture_with_atom_pools_atomic_support() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    mixed = Measure.mixture(
        space,
        Measure.dirac(space, (0.0,)),
        Measure.gaussian(space, (100.0,), (1.0,), n_particles=8),
        atom_weight=0.5,
    )
    combined = combine_measures(mixed, Measure.dirac(space, (10.0,)))
    masses = {particle[0]: weight for particle, weight in zip(combined.particles, combined.weights, strict=True)}
    assert combined.atom_weight == pytest.approx(0.75)
    assert masses[0.0] == pytest.approx(1.0 / 3.0)
    assert masses[10.0] == pytest.approx(2.0 / 3.0)


def test_bounded_student_t_entropy_respects_support_width() -> None:
    space = Space("tail", "1", 1, geometry="interval")
    base = Measure.student_t(space, (0.0,), (1.0,), df=4.0, n_particles=32)
    bounded = Measure(
        space=space,
        kind=base.kind,
        value_kind=base.value_kind,
        particles=base.particles,
        weights=base.weights,
        mean=base.mean,
        scale=base.scale,
        df=base.df,
        low=(1.0,),
        high=(2.0,),
        atom_weight=0.0,
        continuous_kind=base.kind,
    )
    assert generalized_entropy_bits(bounded) <= 0.0
    assert generalized_entropy_bits(base) > 2.0


def test_uniform_kl_checks_every_axis_after_degenerate_match() -> None:
    space = Space("box", "1", 2, geometry="interval")
    left = Measure.uniform(space, (0.0, 0.0), (0.0, 1.0))
    right = Measure.uniform(space, (0.0, 2.0), (0.0, 3.0))
    assert math.isinf(kl_divergence_bits(left, right))


def test_identity_affine_maps_high_dimensional_bounds_without_corner_enumeration() -> None:
    dim = 32
    space = Space("box", "1", dim, geometry="interval")
    low = tuple(0.0 for _ in range(dim))
    high = tuple(1.0 for _ in range(dim))
    weight = tuple(tuple(1.0 if i == j else 0.0 for j in range(dim)) for i in range(dim))
    pushed = AffineMorphism("id", space, space, weight, tuple(0.0 for _ in range(dim))).apply(
        Measure.uniform(space, low, high)
    )
    assert pushed.low == pytest.approx(low)
    assert pushed.high == pytest.approx(high)


def test_combining_mixture_with_continuous_pools_both_continuous_laws() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    mixed = Measure.mixture(
        space,
        Measure.dirac(space, (0.0,)),
        Measure.gaussian(space, (0.0,), (1.0,), n_particles=8),
        atom_weight=0.5,
    )
    combined = combine_measures(mixed, Measure.gaussian(space, (100.0,), (1.0,), n_particles=8))
    assert combined.atom_weight == pytest.approx(0.25)
    assert combined.mean_vector()[0] == pytest.approx(50.0)
    assert combined.params["continuous_components"]
    assert combined.sample(1024, seed=1).mean() == pytest.approx(50.0, abs=8.0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_gaussian_tail_conditioning(sign: int) -> None:
    space = _space(dim=1)
    gaussian = Measure.gaussian(space, (0.0,), (1.0,))
    lo, hi = sorted([sign * 9.0, sign * 10.0])
    cut = ConstraintMorphism("tail", space, low=(lo,), high=(hi,))
    bounded = cut.apply(gaussian)
    draws = bounded.sample(4096, seed=12)
    assert lo <= draws.min() < draws.max() <= hi
    assert bounded.mean_vector()[0] == pytest.approx(sign * 9.108456288)
    assert draws.mean() == pytest.approx(bounded.mean_vector()[0], abs=0.01)
    assert cut.apply(bounded).mean_vector() == pytest.approx(bounded.mean_vector())


def test_gaussian_tail_mixture_normalizes_small_surviving_masses() -> None:
    space = _space(dim=1)
    mixture = combine_measures(Measure.gaussian(space, (0.0,), (1.0,)), Measure.gaussian(space, (0.1,), (1.0,)))
    cut = ConstraintMorphism("tail", space, low=(9.0,), high=(10.0,))
    conditioned = cut.apply(mixture)
    weights = [record["weight"] for record in conditioned.params["continuous_components"]]
    assert sum(weights) == pytest.approx(1.0)
    assert weights[0] == pytest.approx(0.28783888728849)
    assert 9.0 < conditioned.mean_vector()[0] < 10.0
    assert cut.apply(conditioned).mean_vector() == pytest.approx(conditioned.mean_vector())


def test_extreme_and_narrow_gaussian_intervals_remain_sampleable() -> None:
    space = _space(dim=1)
    gaussian = Measure.gaussian(space, (0.0,), (1.0,))
    mixture = combine_measures(gaussian, gaussian)
    for lo, hi in [(40.0, 41.0), (25.0, 25.0000004), (-1e-16, 1e-16)]:
        bounded = ConstraintMorphism("cut", space, low=(lo,), high=(hi,)).apply(mixture)
        draws = bounded.sample(256, seed=1)
        assert lo <= draws.min() < bounded.mean_vector()[0] < draws.max() <= hi
    far_tail = ConstraintMorphism("tail", space, low=(40.0,), high=(41.0,)).apply(mixture)
    assert far_tail.mean_vector()[0] == pytest.approx(40.024968847)
    assert kl_divergence_bits(far_tail, gaussian) == pytest.approx(1160.80460915)


def test_bounded_gaussian_entropy_respects_support_width() -> None:
    space = Space("gauss", "1", 1, geometry="interval")
    base = Measure.gaussian(space, (0.0,), (1.0,), n_particles=32)
    bounded = Measure(
        space=space,
        kind=base.kind,
        value_kind=base.value_kind,
        particles=base.particles,
        weights=base.weights,
        mean=base.mean,
        scale=base.scale,
        low=(1.0,),
        high=(2.0,),
        atom_weight=0.0,
        continuous_kind=base.kind,
    )
    assert generalized_entropy_bits(bounded) <= 0.0
    assert generalized_entropy_bits(base) > 2.0


def test_continuous_mixture_kl_self_divergence_is_zero() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    mixed = combine_measures(
        Measure.gaussian(space, (0.0,), (1.0,), n_particles=8),
        Measure.gaussian(space, (100.0,), (1.0,), n_particles=8),
    )
    assert kl_divergence_bits(mixed, mixed) == pytest.approx(0.0)


def test_disjoint_uniform_mixture_entropy_uses_component_laws() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    mixed = combine_measures(
        Measure.uniform(space, (0.0,), (1.0,)),
        Measure.uniform(space, (10.0,), (11.0,)),
    )
    assert mixed.low == (0.0,)
    assert mixed.high == (11.0,)
    assert generalized_entropy_bits(mixed) == pytest.approx(1.0)
    assert kl_divergence_bits(mixed, mixed) == pytest.approx(0.0)


def test_nonbinding_constraint_preserves_continuous_mixture_components() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    mixed = combine_measures(
        Measure.uniform(space, (0.0,), (1.0,)),
        Measure.uniform(space, (10.0,), (11.0,)),
    )
    conditioned = ConstraintMorphism("wide", space, low=(-1.0,), high=(12.0,)).apply(mixed)
    draws = conditioned.sample(512, seed=1)
    assert conditioned.params["continuous_components"]
    assert float(np.mean((draws > 1.0) & (draws < 10.0))) == 0.0


def test_repeated_mixture_conditioning_is_idempotent() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    base = Measure.gaussian(space, (0.0,), (1.0,), n_particles=16)
    bounded = Measure(
        space=space,
        kind=base.kind,
        value_kind=base.value_kind,
        particles=base.particles,
        weights=base.weights,
        mean=base.mean,
        scale=base.scale,
        low=(-1.0,),
        high=(1.0,),
        atom_weight=0.0,
        continuous_kind=base.kind,
    )
    mixed = Measure.mixture(space, Measure.dirac(space, (0.0,)), bounded, atom_weight=0.5)
    constraint = ConstraintMorphism("same", space, low=(-1.0,), high=(1.0,))
    once = constraint.apply(mixed)
    twice = constraint.apply(once)
    assert once.atom_weight == pytest.approx(0.5)
    assert twice.atom_weight == pytest.approx(0.5)


def test_composed_constraint_apply_atom_rejects_infeasible_atoms() -> None:
    space = Space("s", "1", 1, geometry="interval")
    composed = IdentityMorphism(space).then(ConstraintMorphism("c", space, low=(0.0,), high=(1.0,)))
    with pytest.raises(ValueError, match="empty"):
        composed.apply_atom(Atom(space, (10.0,)))
    assert composed.apply_atom(Atom(space, (0.5,))).coordinates == (0.5,)


def test_identity_derivation_keeps_mixture_mass() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    mixed = Measure.mixture(
        space,
        Measure.dirac(space, (0.0,)),
        Measure.gaussian(space, (100.0,), (1.0,), n_particles=8),
        atom_weight=0.5,
    )
    derived = DerivationMorphism("id", space, space, "identity").apply(mixed)
    assert derived.mean_vector()[0] == pytest.approx(50.0, abs=15.0)
    assert derived.sample(256, seed=1).mean() == pytest.approx(50.0, abs=15.0)


def test_narrow_student_t_constraint_keeps_positive_support() -> None:
    space = Space("tail", "1", 1, geometry="interval")
    prior = Measure.student_t(space, (0.0,), (1.0,), df=4.0, n_particles=32)
    conditioned = ConstraintMorphism("narrow", space, low=(1.0,), high=(1.01,)).apply(prior)
    draws = conditioned.sample(16, seed=1)
    assert conditioned.low == (1.0,)
    assert conditioned.high == (1.01,)
    assert float(draws.min()) >= 1.0
    assert float(draws.max()) <= 1.01


def test_scaled_affine_inverse_uses_slogdet() -> None:
    dim = 16
    space = Space("aff", "1", dim)
    weight = tuple(tuple(0.1 if i == j else 0.0 for j in range(dim)) for i in range(dim))
    affine = AffineMorphism("scale", space, space, weight, tuple(0.0 for _ in range(dim)))
    inverse = affine.inverse()
    pushed = affine.apply(Measure.gaussian(space, tuple(0.0 for _ in range(dim)), tuple(1.0 for _ in range(dim))))
    assert inverse.weight[0][0] == pytest.approx(10.0)
    assert float(affine.log_det_jacobian()[0]) == pytest.approx(dim * math.log(0.1))
    assert pushed.kind.value == "gaussian"
    assert pushed.scale is not None
    assert pushed.scale[0] == pytest.approx(0.1)


def test_nonsquare_affine_keeps_mixture_continuous_mass() -> None:
    source = Space("src", "1", 2)
    target = Space("dst", "1", 1, geometry="interval")
    mixed = Measure.mixture(
        source,
        Measure.dirac(source, (0.0, 0.0)),
        Measure.gaussian(source, (100.0, 0.0), (1.0, 1.0), n_particles=8),
        atom_weight=0.5,
    )
    projected = AffineMorphism("proj", source, target, ((1.0,), (0.0,)), (0.0,)).apply(mixed)
    assert projected.mean_vector()[0] == pytest.approx(50.0, abs=15.0)
    assert projected.sample(256, seed=1).mean() == pytest.approx(50.0, abs=15.0)


@pytest.mark.parametrize("family", ["gaussian", "student_t", "uniform"])
def test_high_dimensional_mixture_entropy_and_kl(family: str) -> None:
    dim = 1024
    space = _space(dim=dim)
    zeros, ones = (0.0,) * dim, (1.0,) * dim
    if family == "gaussian":
        base = Measure.gaussian(space, zeros, ones)
    elif family == "student_t":
        base = Measure.student_t(space, zeros, ones, df=4.0)
    else:
        base = Measure.uniform(space, zeros, (0.25,) * dim)
    mixed = combine_measures(base, base)
    equivalent = combine_measures(base, base)

    assert generalized_entropy_bits(mixed, seed=42) == pytest.approx(generalized_entropy_bits(base), rel=0.01)
    assert kl_divergence_bits(mixed, equivalent, seed=42) == pytest.approx(0.0)


@pytest.mark.parametrize("n", [1, 128])
def test_student_t_kl_ignores_particle_seeds_and_empty_histogram_bins(n: int) -> None:
    space = _space(dim=1)
    left = Measure.student_t(space, (0.0,), (1.0,), df=4.0, seed=1)
    right = Measure.student_t(space, (0.0,), (1.0,), df=4.0, seed=2)
    assert kl_divergence_bits(left, right, n=n) == pytest.approx(0.0)


def test_student_t_kl_estimates_log_density_ratio_for_distinct_laws() -> None:
    space = _space(dim=1)
    left = Measure.student_t(space, (0.0,), (1.0,), df=1.0)
    right = Measure.student_t(space, (2.0,), (1.0,), df=1.0)
    # Equal-scale Cauchy distributions two scales apart have KL of log2(1 + 2²/4).
    assert kl_divergence_bits(left, right, n=4096, seed=12) == pytest.approx(1.0, abs=0.08)
    gaussian = Measure.gaussian(space, (0.0,), (1.0,))
    assert math.isinf(kl_divergence_bits(left, gaussian))
    assert math.isfinite(kl_divergence_bits(gaussian, left))


def test_student_t_kl_is_invariant_to_common_rescaling() -> None:
    space = _space(dim=1)

    def divergence(scale: float) -> float:
        left = Measure.student_t(space, (0.0,), (scale,), df=1.0)
        right = Measure.student_t(space, (0.0,), (10.0 * scale,), df=1.0)
        return kl_divergence_bits(left, right, seed=9)

    assert divergence(1.0) > 0.0
    assert divergence(1e-14) == pytest.approx(divergence(1.0))


def test_divergence_to_gaussian_predictors_keeps_singular_and_infinite_variance_cases() -> None:
    from event_jepa_cube.measure_algebra import MeasureKind

    space = _space(dim=1)
    cauchy = Measure.student_t(space, (0.0,), (1.0,), df=1.0)
    point = Measure.uniform(space, (1.0,), (1.0,))
    for kind in (MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE):
        gaussian = Measure.gaussian(space, (0.0,), (1.0,), kind=kind)
        assert math.isinf(kl_divergence_bits(cauchy, gaussian))
        assert math.isinf(kl_divergence_bits(point, gaussian))


def test_student_t_kl_respects_actual_truncation_even_with_one_draw() -> None:
    space = _space(dim=1)
    law = Measure.student_t(space, (0.0,), (1.0,), df=4.0)
    wide = ConstraintMorphism("wide", space, low=(-10.0,), high=(10.0,)).apply(law)
    assert math.isinf(kl_divergence_bits(law, wide, n=1))
    bounded = ConstraintMorphism("cut", space, low=(-1.0,), high=(1.0,)).apply(law)
    assert kl_divergence_bits(bounded, law, n=1) == pytest.approx(-math.log2(7.0 / (5.0 * math.sqrt(5.0))))
    mixture = combine_measures(bounded, bounded)
    mapped = AffineMorphism("identity", space, space, ((1.0,),), (0.0,)).apply(mixture)
    assert kl_divergence_bits(mapped, mixture, n=1) == pytest.approx(0.0)


def test_mixture_kl_uses_conditional_density_normalization() -> None:
    space = _space(dim=1)
    gaussian = Measure.gaussian(space, (0.0,), (1.0,))
    student = Measure.student_t(space, (0.0,), (1.0,), df=4.0)
    tail_mass = 0.5 * (math.erfc(9.0 / math.sqrt(2.0)) - math.erfc(10.0 / math.sqrt(2.0)))
    for law, low, high, mass in [(gaussian, 9.0, 10.0, tail_mass), (student, -1.0, 1.0, 7.0 / (5.0 * math.sqrt(5.0)))]:
        bounded = ConstraintMorphism("bound", space, low=(low,), high=(high,)).apply(law)
        mixed = combine_measures(bounded, bounded)
        # On its support the conditioned density is the original density divided by its surviving mass.
        assert kl_divergence_bits(mixed, law) == pytest.approx(-math.log2(mass))
        assert math.isinf(kl_divergence_bits(law, mixed))


def test_high_dimensional_bounded_gaussian_entropy_matches_mixture() -> None:
    space = _space(dim=32)
    gaussian = Measure.gaussian(space, (0.0,) * 32, (1.0,) * 32)
    bounded = ConstraintMorphism("box32", space, low=(-1.0,) * 32, high=(1.0,) * 32).apply(gaussian)
    h_single = generalized_entropy_bits(bounded, seed=42)
    h_mixture = generalized_entropy_bits(combine_measures(bounded, bounded), seed=42)
    assert h_single > 20.0
    assert h_single == pytest.approx(h_mixture, rel=0.05)


def test_high_dimensional_bounded_student_t_sampling_and_entropy() -> None:
    space = _space(dim=10)
    student = Measure.student_t(space, (0.0,) * 10, (1.0,) * 10, df=4.0)
    bounded = ConstraintMorphism("box10", space, low=(1.0,) * 10, high=(2.0,) * 10).apply(student)
    draws = bounded.sample(256, seed=7)
    assert draws.shape == (256, 10)
    assert float(draws.min()) >= 1.0
    assert float(draws.max()) <= 2.0
    expected_mean = float(bounded.mean_vector()[0])
    assert 1.0 < expected_mean < 2.0
    assert float(draws.mean()) == pytest.approx(expected_mean, abs=0.05)
    assert math.isfinite(generalized_entropy_bits(bounded, seed=7))


def test_mixed_measure_entropy_includes_binary_mixing_entropy() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    mixed = combine_measures(Measure.dirac(space, (0.0,)), Measure.uniform(space, (0.0,), (1.0,)))
    # H(0.5 δ_0 + 0.5 U[0,1]) = H_2(0.5) + 0.5 * 0 + 0.5 * 0 = 1.0 bit.
    assert generalized_entropy_bits(mixed) == pytest.approx(1.0)


def test_rotated_anisotropic_gaussian_stays_continuous_with_finite_kl() -> None:
    space = _space(dim=2)
    theta = math.pi / 4.0
    rot = ((math.cos(theta), -math.sin(theta)), (math.sin(theta), math.cos(theta)))
    orth = OrthogonalMorphism("rot45", space, space, rot, (0.0, 0.0), (0.0, 0.0))
    aniso = Measure.gaussian(space, (0.0, 0.0), (1.0, 2.0), n_particles=64)
    rotated = aniso.transport(orth)
    ref = Measure.gaussian(space, (0.0, 0.0), (2.0, 2.0), n_particles=64)
    assert rotated.atom_weight == 0.0
    assert combine_measures(rotated, ref).atom_weight == 0.0
    assert math.isfinite(kl_divergence_bits(rotated, ref, bins=4, n=512))


def test_compose_morphism_inverse_and_log_det_jacobian() -> None:
    space = _space(dim=2)
    affine = AffineMorphism("scale", space, space, ((2.0, 0.0), (0.0, 3.0)), (1.0, -2.0))
    orth = OrthogonalMorphism("swap", space, space, ((0.0, 1.0), (1.0, 0.0)), (0.0, 0.0), (0.0, 0.0))
    composed = affine.then(orth)
    inv = composed.inverse()
    atom = Atom(space, (4.0, 5.0))
    roundtrip = inv.apply_atom(composed.apply_atom(atom))
    assert roundtrip.coordinates == pytest.approx(atom.coordinates)
    assert float(composed.log_det_jacobian()[0]) == pytest.approx(math.log(6.0))
    assert float(inv.log_det_jacobian()[0]) == pytest.approx(-math.log(6.0))


def test_degenerate_uniform_in_mixture_has_zero_self_kl() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    m_a = combine_measures(Measure.uniform(space, (5.0,), (5.0,)), Measure.uniform(space, (0.0,), (2.0,)))
    m_b = combine_measures(Measure.uniform(space, (5.0,), (5.0,)), Measure.uniform(space, (0.0,), (2.0,)))
    assert kl_divergence_bits(m_a, m_b) == pytest.approx(0.0)


def test_constant_affine_pushforward_is_atomic() -> None:
    from event_jepa_cube.measure_diagnostics import kl_divergence_bits

    space = Space("score", "1", 1, geometry="interval")
    gaussian = Measure.gaussian(space, (0.0,), (1.0,), n_particles=16)
    collapse = AffineMorphism("const", space, space, weight=((0.0,),), bias=(5.0,))
    pushed = collapse.apply(gaussian)
    assert pushed.kind.value == "dirac"
    assert pushed.atom_weight == pytest.approx(1.0)
    assert pushed.particles == ((5.0,),)
    target = Measure.dirac(space, (5.0,))
    assert kl_divergence_bits(pushed, target) == pytest.approx(0.0)
    assert kl_divergence_bits(target, pushed) == pytest.approx(0.0)


def test_rbf_mmd_preserves_distance_for_large_offset_coordinates() -> None:
    from event_jepa_cube.measure_diagnostics import _pairwise_sq_dists, rbf_mmd

    space = Space("score", "1", 1, geometry="interval")
    left = Measure.dirac(space, (1.0e9,))
    right = Measure.dirac(space, (1.0e9 + 1.0,))
    sq = _pairwise_sq_dists(np.asarray([[1.0e9]]), np.asarray([[1.0e9 + 1.0]]))
    assert sq[0, 0] == pytest.approx(1.0)
    mmd = rbf_mmd(left, right, gamma=1.0, n=2)
    assert mmd == pytest.approx(2.0 - 2.0 * math.exp(-1.0), rel=1e-6, abs=1e-6)


def test_rbf_mmd_and_sliced_wasserstein_guards() -> None:
    from event_jepa_cube.measure_diagnostics import rbf_mmd, sliced_wasserstein

    space = _space(dim=64)
    m = Measure.gaussian(space, (0.0,) * 64, (1.0,) * 64)
    with pytest.raises(ValueError, match="n >= 2"):
        rbf_mmd(m, m, n=1)
    with pytest.raises(ValueError, match="n_projections"):
        sliced_wasserstein(m, m, n_projections=0)
    assert math.isfinite(rbf_mmd(m, m, n=32))


def test_tailflow_derivation_and_measure_validation_guards() -> None:
    s2 = _space(dim=2)
    s1 = _space(dim=1)
    with pytest.raises(ValueError, match="unique"):
        TailFlowMorphism("dup", s2, s1, ("x", "x"))
    with pytest.raises(ValueError, match="finite"):
        TailFlowMorphism("nan", s2, s1, ("x", "y"), nu=float("nan"))
    with pytest.raises(ValueError, match="both be set"):
        Measure(
            space=s1,
            kind=Measure.dirac(s1, (0.0,)).kind,
            value_kind=ValueKind.OBSERVED,
            particles=((0.0,),),
            weights=(1.0,),
            low=(0.0,),
        )
    with pytest.raises(ValueError, match=">= low"):
        Measure(
            space=s1,
            kind=Measure.dirac(s1, (0.0,)).kind,
            value_kind=ValueKind.OBSERVED,
            particles=((0.0,),),
            weights=(1.0,),
            low=(2.0,),
            high=(1.0,),
        )
    with pytest.raises(ValueError, match="purely atomic"):
        Measure.mixture(s1, Measure.gaussian(s1, (0.0,), (1.0,)), Measure.gaussian(s1, (0.0,), (1.0,)), atom_weight=0.5)
    with pytest.raises(ValueError, match="purely continuous"):
        Measure.mixture(s1, Measure.dirac(s1, (0.0,)), Measure.dirac(s1, (1.0,)), atom_weight=0.5)
    with pytest.raises(ValueError, match="zero denominator"):
        DerivationMorphism("ratio", s2, s1, "ratio").apply_atom(Atom(s2, (1.0, 0.0)))
    tiny_neg = DerivationMorphism("ratio", s2, s1, "ratio").apply_atom(Atom(s2, (1.0, -1e-15)))
    assert tiny_neg.coordinates[0] < 0.0
    with pytest.raises(ValueError, match="positive height"):
        DerivationMorphism("bmi", s2, s1, "bmi").apply_atom(Atom(s2, (70.0, 0.0)))


def test_empty_arrow_interchange_schemas_match_nonempty() -> None:
    import pyarrow as pa

    from event_jepa_cube.measure_algebra import morphisms_to_arrow

    space = _space(dim=2)
    m = Measure.gaussian(space, (0.0, 0.0), (1.0, 1.0))
    empty_m = measures_to_arrow([])
    nonempty_m = measures_to_arrow([m])
    assert empty_m.column_names == nonempty_m.column_names
    assert pa.concat_tables([empty_m, nonempty_m], promote_options="default").num_rows == 1
    with pytest.raises(ValueError, match="ids length"):
        measures_to_arrow([m], ids=["a", "b"])

    empty_f = morphisms_to_arrow([])
    nonempty_f = morphisms_to_arrow([IdentityMorphism(space)])
    assert empty_f.column_names == nonempty_f.column_names
    assert pa.concat_tables([empty_f, nonempty_f]).num_rows == 1
