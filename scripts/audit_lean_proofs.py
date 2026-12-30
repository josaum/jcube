#!/usr/bin/env python3
"""Audit Lean 4 formal proofs for zero sorry/admit/custom axioms (INV-001, TD-005).

Checks:
1. No `sorry`, `sorryAx`, `admit`, or `axiom` token outside Lean comments/strings across `lean/**/*.lean`.
2. Live `#print axioms` verification via `lake env lean --stdin` across all 13 `TailFlow` modules
   (125 headline theorems total: 86 standard-axiom + 39 zero-axiom), asserting only standard
   axioms (`propext`, `Classical.choice`, `Quot.sound`) appear and all 39 constructive theorems
   (including `end_to_end_causal_stream_zero_lookahead` and
   `jcube_end_to_end_constructive_contract_zero_axiom`) depend on zero axioms at all.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

STANDARD_THEOREMS: tuple[str, ...] = (
    "TailFlow.hasDeriv1_rpow",
    "TailFlow.MarginalPITSpec.marginal_inv_left",
    "TailFlow.MarginalPITSpec.marginal_inv_right",
    "TailFlow.marginal_likelihood_temp_invariant",
    "TailFlow.theorem2_tailflow_dominates_bilipschitz_gaussian",
    "TailFlow.theorem2_pareto_gaussian_kl_diverges",
    "TailFlow.theorem2_pareto_gaussian_chi2_explodes",
    "TailFlow.fastWeightState_closed_form",
    "TailFlow.fastWeightState_bibo_bounded",
    "TailFlow.nll_diff_eq_deltaNLL",
    "TailFlow.abs_deltaNLL_le_range",
    "TailFlow.argmax_preserved_of_range_lt_margin",
    "TailFlow.static_scalar_rms_cancel",
    "TailFlow.split16_branch_second_moment",
    "TailFlow.vocab_metric_pythagorean",
    "TailFlow.abs_deltaNLL_trust_region_le",
    "TailFlow.injective_rendering_world_reduction",
    "TailFlow.jepa_invariance_loss_orthogonal",
    "TailFlow.platonic_single_rotation_alignment",
    "TailFlow.jepa_spectral_decomposition",
    "TailFlow.orthogonal_preserves_isotropic_cov",
    "TailFlow.unit_procrustes_error_eq",
    "TailFlow.noise_matched_sigma_identity",
    "TailFlow.noise_matched_tikhonov_equivalence",
    "TailFlow.nuisance_pythagorean_energy",
    "TailFlow.cross_modal_irreducible_error_bound",
    "TailFlow.gw_objective_orthogonal_invariant",
    "TailFlow.distillation_improves_scene_fraction",
    "TailFlow.streaming_multiview_cross_gram_identity",
    "TailFlow.epps_pulley_angle_addition_recurrence",
    "TailFlow.subspace_truncation_energy_monotone",
    "TailFlow.gw_antipodal_reflection_blindness",
    "TailFlow.platonic_transitive_rotation_bound",
    "TailFlow.anisotropic_orthogonal_error_lower_bound",
    "TailFlow.sigreg_gw_paradox_sign_flip_group",
    "TailFlow.single_anchor_breaks_all_sign_flips",
    "TailFlow.capacity_inversion_iff",
    "TailFlow.affine_inverse_left",
    "TailFlow.affine_inverse_right",
    "TailFlow.compose_log_abs_det_add",
    "TailFlow.orthogonal_log_abs_det_zero",
    "TailFlow.affine_mean_linearity",
    "TailFlow.scaled_axis_bounds_width",
    "TailFlow.mixture_conditioning_weights_sum_one",
    "TailFlow.mixture_conditioning_log_shift_invariant",
    "TailFlow.box_conditioning_idempotent",
    "TailFlow.student_t_log_convex_envelope",
    "TailFlow.kl_bits_discrete_nonneg",
    "TailFlow.kl_bits_discrete_self_zero",
    "TailFlow.shannon_entropy_bits_nonneg",
    "TailFlow.shannon_entropy_bits_le_log2_card",
    "TailFlow.shannon_entropy_dirac_zero",
    "TailFlow.binary_entropy_bits_pos_and_le_one",
    "TailFlow.mixed_measure_entropy_strictly_gt_convex_comb",
    "TailFlow.mixed_measure_kl_nonneg",
    "TailFlow.uniform_entropy_translation_invariant",
    "TailFlow.uniform_kl_nonneg",
    "TailFlow.gaussian_kl_bits_nonneg",
    "TailFlow.gaussian_kl_bits_self_zero",
    "TailFlow.student_t_scale_reflection_invariant",
    "TailFlow.mutual_information_bits_nonneg",
    "TailFlow.rbf_mmd_sq_dist_identity",
    "TailFlow.protected_term_conflict_fails_closed",
    "TailFlow.protected_term_identical_redef_succeeds",
    "TailFlow.expandIri_prefix_compact_roundtrip",
    "TailFlow.expandIri_vocab_compact_roundtrip",
    "TailFlow.w3c_rc_all_absolute_iris",
    "TailFlow.w3c_rc_keys_pairwise_distinct",
    "TailFlow.decision_factorizes_iff_no_collision",
    "TailFlow.relation_basis_centered_unit",
    "TailFlow.relation_dual_inner_product",
    "TailFlow.relation_swap_difference_identity",
    "TailFlow.relation_swap_antisymmetric",
    "TailFlow.relation_swap_self_nonneg",
    "TailFlow.evt_tail_prob_inv_left_pos",
    "TailFlow.evt_tail_prob_inv_right_pos",
    "TailFlow.evt_tail_prob_inv_left_exp",
    "TailFlow.evt_tail_prob_inv_right_exp",
    "TailFlow.evt_tail_prob_antitone_pos",
    "TailFlow.evt_quantile_interp_bounds",
    "TailFlow.smith_boundary_pole_guard",
    "TailFlow.grimshaw_sigma_hat_pos",
    "TailFlow.rolling_evt_winsorize_le_cap",
    "TailFlow.edge_ratio_mem_unit_interval",
    "TailFlow.level_split_symmetric_swap",
    "TailFlow.jcube_end_to_end_probabilistic_contract",
)

ZERO_AXIOM_THEOREMS: tuple[str, ...] = (
    "TailFlow.causal_fold_zero_lookahead",
    "TailFlow.greedy_prefix_preserved",
    "TailFlow.measure_category_laws_zero_axiom",
    "TailFlow.causal_prefix_forecast_zero_lookahead",
    "TailFlow.context_reset_rejects_when_protected",
    "TailFlow.context_fold_append",
    "TailFlow.reverse_quad_involution",
    "TailFlow.expand_value_idempotent",
    "TailFlow.flatten_quads_append",
    "TailFlow.jsonld_api_laws_zero_axiom",
    "TailFlow.decision_witness_refutes_factorization",
    "TailFlow.decision_audit_partial_support_never_preserves",
    "TailFlow.decision_audit_collision_survives_partial_support",
    "TailFlow.decision_audit_witness_monotone_support",
    "TailFlow.decision_audit_composition_preserves_factorization",
    "TailFlow.owl_disjoint_sym_symmetric",
    "TailFlow.owl_disjoint_conflict_fails_closed",
    "TailFlow.relation_query_zero_training_leakage",
    "TailFlow.alignment_laws_zero_axiom",
    "TailFlow.rolling_evt_default_never_excludes",
    "TailFlow.burst_spot_single_spike_admitted",
    "TailFlow.burst_spot_cap_triggers_adaptation",
    "TailFlow.rolling_evt_winsorize_bypassed_in_adaptation",
    "TailFlow.rolling_evt_prefix_zero_lookahead",
    "TailFlow.rolling_evt_laws_zero_axiom",
    "TailFlow.level_split_exclusive_and_iff",
    "TailFlow.parent_index_duplicate_fails_closed",
    "TailFlow.parent_index_insert_lookup",
    "TailFlow.inherited_walk_self_loop_flagged",
    "TailFlow.truncate_graph_blocks_excluded_predicates",
    "TailFlow.truncate_graph_respects_all_cutoffs",
    "TailFlow.truncate_graph_idempotent",
    "TailFlow.truncate_graph_future_edge_invariance",
    "TailFlow.chronological_split_strictly_ordered",
    "TailFlow.node_id_gather_missing_fails_closed",
    "TailFlow.node_id_gather_permutation_invariant",
    "TailFlow.graph_discovery_laws_zero_axiom",
    "TailFlow.end_to_end_causal_stream_zero_lookahead",
    "TailFlow.jcube_end_to_end_constructive_contract_zero_axiom",
)

_FORBIDDEN_RE = re.compile(r"\b(?:sorry|sorryAx|admit|axiom)\b")
_CHAR_LIT_RE = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|[^'\\\n])'")
_DEPENDS_RE = re.compile(r"^'([^']+)' depends on axioms: \[([^\]]*)\]\s*$")
_NO_AXIOMS_RE = re.compile(r"^'([^']+)' does not depend on any axioms\s*$")


def _strip_lean_comments_and_strings(source: str) -> str:
    """Strip Lean comments, char literals, and strings while preserving line numbers and token boundaries."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_string:
            if ch == "\\" and i + 1 < n:
                if source[i + 1] == "\n":
                    out.append("\n")
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            elif ch == '"':
                in_string = False
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                if block_depth == 0:
                    out.append(" ")
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if ch == "-" and nxt == "-":
            out.append(" ")
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "'" and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] in "_'?!")):
            char_match = _CHAR_LIT_RE.match(source, i)
            if char_match is not None:
                out.append(" ")
                i = char_match.end()
                continue
        if ch == '"':
            in_string = True
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def audit_source_tokens(lean_dir: Path) -> list[str]:
    """Return list of forbidden token violations across `lean/**/*.lean`."""
    errors: list[str] = []
    lean_files = sorted(p for p in lean_dir.rglob("*.lean") if ".lake" not in p.parts)
    if not lean_files:
        return [f"No .lean files found under {lean_dir}"]

    for path in lean_files:
        stripped = _strip_lean_comments_and_strings(path.read_text(encoding="utf-8"))
        for match in _FORBIDDEN_RE.finditer(stripped):
            line_no = stripped.count("\n", 0, match.start()) + 1
            errors.append(f"{path.relative_to(lean_dir)}:{line_no}: forbidden token {match.group(0).strip()!r}")
    return errors


def parse_axiom_output(output: str, expected_theorems: tuple[str, ...] | None = None) -> list[str]:
    """Validate `#print axioms` stdout/stderr against `ALLOWED_AXIOMS` and `ZERO_AXIOM_THEOREMS`."""
    all_theorems = expected_theorems if expected_theorems is not None else (STANDARD_THEOREMS + ZERO_AXIOM_THEOREMS)
    observed: dict[str, set[str]] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        m_dep = _DEPENDS_RE.match(line)
        if m_dep:
            thm = m_dep.group(1)
            axioms = {a.strip() for a in m_dep.group(2).split(",") if a.strip()}
            observed[thm] = axioms
            continue
        m_zero = _NO_AXIOMS_RE.match(line)
        if m_zero:
            observed[m_zero.group(1)] = set()

    errors: list[str] = []
    for thm in all_theorems:
        if thm not in observed:
            errors.append(f"Missing #print axioms output for {thm}")
            continue
        axioms = observed[thm]
        if thm in ZERO_AXIOM_THEOREMS:
            if axioms:
                errors.append(f"{thm} expected 0 axioms, got {sorted(axioms)}")
        else:
            extra = sorted(axioms - ALLOWED_AXIOMS)
            if extra:
                errors.append(f"{thm} depends on non-standard axiom(s): {extra}")
    return errors


def audit_axioms(lean_dir: Path) -> list[str]:
    """Run live `lake env lean --stdin` `#print axioms` check on headline theorems across all 13 TailFlow modules."""
    all_theorems = STANDARD_THEOREMS + ZERO_AXIOM_THEOREMS
    probe_src = "\n".join(["import TailFlow", "", *(f"#print axioms {thm}" for thm in all_theorems)]) + "\n"

    try:
        proc = subprocess.run(
            ["lake", "env", "lean", "--stdin"],
            cwd=lean_dir,
            input=probe_src,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return ["`lake` executable not found on PATH; install elan / Lean v4.36.0 to run axiom audit."]

    if proc.returncode != 0:
        return [f"lake env lean --stdin axiom probe failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"]

    return parse_axiom_output(proc.stdout + "\n" + proc.stderr, expected_theorems=all_theorems)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit JCube Lean 4 proofs for INV-001 compliance.")
    parser.add_argument(
        "--lean-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "lean",
        help="Path to the lean/ Lake workspace.",
    )
    parser.add_argument(
        "--tokens-only",
        action="store_true",
        help="Only check source files for sorry/sorryAx/admit/axiom tokens without invoking `lake env lean`.",
    )
    args = parser.parse_args(argv)

    errors = audit_source_tokens(args.lean_dir)
    if not args.tokens_only:
        errors.extend(audit_axioms(args.lean_dir))

    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1

    checked = len(STANDARD_THEOREMS) + len(ZERO_AXIOM_THEOREMS)
    zero_count = len(ZERO_AXIOM_THEOREMS)
    mode = (
        "tokens-only"
        if args.tokens_only
        else f"tokens + {checked} live #print axioms theorems ({zero_count} zero-axiom)"
    )
    print(f"[OK] Lean 4 INV-001 audit passed ({mode}; 0 sorry, 0 admit, standard axioms only).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
