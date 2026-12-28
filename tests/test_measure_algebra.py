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


def test_continuous_combination_keeps_both_gaussian_components() -> None:
    space = Space("mix", "1", 1, geometry="interval")
    left = Measure.gaussian(space, (0.0,), (1.0,), n_particles=8)
    right = Measure.gaussian(space, (100.0,), (1.0,), n_particles=8)
    combined = combine_measures(left, right)
    assert combined.mean_vector()[0] == pytest.approx(50.0)
    assert combined.sample(512, seed=1).mean() == pytest.approx(50.0, abs=8.0)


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


def test_orthogonal_swap_transforms_anisotropic_scale_and_bounds() -> None:
    space = Space("rot", "1", 2)
    swap = OrthogonalMorphism("swap", space, space, ((0.0, 1.0), (1.0, 0.0)), (0.0, 0.0), (0.0, 0.0))
    gaussian = swap.apply(Measure.gaussian(space, (0.0, 0.0), (1.0, 10.0), n_particles=8))
    uniform = swap.apply(Measure.uniform(space, (0.0, 10.0), (1.0, 20.0)))
    assert gaussian.scale == pytest.approx((10.0, 1.0))
    assert uniform.low == pytest.approx((10.0, 0.0))
    assert uniform.high == pytest.approx((20.0, 1.0))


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
