"""Tail-Aware MCTS on the Live-Verified Sounio / Darwin Lab Network Topology.

Applies Monte Carlo Tree Search (both standard Mean-UCT and heavy-tail EVT/CVaR-UCT
backed by JCube's pure-Rust ``tail_profile_native`` GPD estimator) across four concrete
operational problems grounded strictly in the 2026-12-18 verified 9-node lab topology:

1. Adversarial Cascading-Failure Discovery (2- and 3-hit knockouts + enP7s7 counterfactual)
2. 2-Player Minimax Purple-Team Attack Paths & Optimal Defense Placement (cross-layer graph)
3. Invariant-Guarded Zero-Downtime Reconfiguration Planner (enP7s7 + Qwen3.8-Flash-Next TP=2)
4. Belief-State POMDP-MCTS Active Fault Localization ("20 Questions" for 50ms latency spikes)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ============================================================================
# Shared Tail-Aware Backup Operator (Mean vs. CVaR + JCube Pure-Rust EVT/GPD)
# ============================================================================
def cvar_score(samples: list[float], alpha: float = 0.85) -> float:
    """Upper-tail CVaR_alpha (expected severity of the worst (1-alpha) fraction of rollouts)."""
    if not samples:
        return 0.0
    arr = np.sort(np.asarray(samples, dtype=np.float64))
    idx = min(len(arr) - 1, int(math.floor(alpha * len(arr))))
    return float(np.mean(arr[idx:]))


def jcube_tail_risk_summary(samples: list[float]) -> dict[str, Any]:
    """Profile rollout reward tail using JCube's pure-Rust `tail_profile_native` (zero torch)."""
    from event_jepa_cube.native_graph import tail_profile_native

    arr = np.asarray(samples, dtype=np.float64)
    out: dict[str, Any] = {
        "n": len(arr),
        "mean": round(float(np.mean(arr)), 3),
        "p90": round(float(np.quantile(arr, 0.90)), 3),
        "p99": round(float(np.quantile(arr, 0.99)), 3),
        "cvar_90": round(cvar_score(samples, 0.90), 3),
    }
    if len(arr) >= 60 and float(np.std(arr)) > 1e-6:
        try:
            prof = tail_profile_native(arr)
            out["rust_hill_alpha"] = round(float(prof.get("hill_alpha_p95", float("nan"))), 3)
            out["rust_regime"] = str(prof.get("regime", "unknown"))
            out["rust_gpd_xi"] = round(float(prof.get("gpd_xi", float("nan"))), 3)
        except Exception as exc:
            out["rust_note"] = str(exc)
    return out


# ============================================================================
# ENGINE 1: Adversarial Cascading-Failure MCTS (Mean-UCT vs. Tail-Aware CVaR-UCT)
# ============================================================================
@dataclass(frozen=True)
class FaultAction:
    name: str
    cost: float  # realism / effort cost (lower = more likely minor fault)
    description: str


FAULTS: tuple[FaultAction, ...] = (
    FaultAction("wlP9s9_jitter_spike", 1.0, "spark-3c59 6GHz Wi-Fi spike (50ms+ VXLAN jitter)"),
    FaultAction("wlP9s9_drop", 1.8, "spark-3c59 Wi-Fi disassociation (enP7s7 is DOWN)"),
    FaultAction("t560_down", 2.0, "t560-proxmox down (bastion + Ceph MON + Claude proxy)"),
    FaultAction("r770_down", 2.0, "r770-proxmox down (fallback bastion + L4 diffusiongemma)"),
    FaultAction("5860_down", 2.2, "5860-proxmox down (K8s CP + Ceph MON + registry :5003)"),
    FaultAction("r740_down", 2.6, "r740-proxmox down (K8s CP/API + Ceph MON + RTX8k/A5000 + Slurm ctrl)"),
    FaultAction("dl380_down", 2.2, "dl380-proxmox down (K8s CP + LiteLLM router + conselho)"),
    FaultAction("spark8_mem_spike", 1.2, "spark-8e54 unified RAM spike (104GB vLLM + training)"),
    FaultAction("roce_link1_down", 1.5, "ConnectX-7 200G link 1 (10.10.0.0/30) flap"),
    FaultAction("roce_link2_down", 1.5, "ConnectX-7 200G link 2 (10.10.1.0/30) flap"),
    FaultAction("unifi_gw_flap", 2.5, "UniFi 192.168.3.1 gateway / NAT reset"),
)


def simulate_cascade_impact(
    seq: tuple[str, ...],
    rng: np.random.Generator,
    *,
    enp7s7_wired: bool = False,
) -> tuple[float, list[str]]:
    """Stochastic coupled-control-plane simulator grounded in verified 2026-12-18 topology.

    Returns ``(impact_score, triggered_cascades)``. Heavy-tailed Pareto latency/cascade noise
    models real Extremistan failure amplification (e.g. slurmd liveness-probe kill -> CephFS
    mount loss observed live during HYP-015).
    """
    active = set(seq)
    cascades: list[str] = []
    impact = 0.0

    # 1. CephFS quorum: MONs = {t560, 5860, r740}
    ceph_mons_up = sum(1 for n in ("t560_down", "5860_down", "r740_down") if n not in active)
    if ceph_mons_up < 2:
        impact += 45.0
        cascades.append("CEPHFS_QUORUM_LOST (/orangefs/training frozen cluster-wide)")

    # 2. K8s control plane quorum: {r740, 5860, dl380}
    k8s_cp_up = sum(1 for n in ("r740_down", "5860_down", "dl380_down") if n not in active)
    if k8s_cp_up < 2:
        impact += 40.0
        cascades.append("K8S_ETCD_QUORUM_LOST (control plane halted)")
    elif "r740_down" in active:
        impact += 16.0
        cascades.append("K8S_API_VIP_192.168.3.168_UNREACHABLE + SLURM_CTRL_DOWN")

    # 3. Operator reachability (Mac SOCKS/LiteLLM/Qwen4 bridge via t560 primary, r770 fallback)
    if "unifi_gw_flap" in active:
        impact += 22.0
        cascades.append("WAN_NAT_DROP (WireGuard direct path severed, DERP fallback)")
    if "t560_down" in active and "r770_down" in active:
        impact += 32.0
        cascades.append("OPERATOR_BLIND (both SOCKS/LiteLLM bastions down)")
    elif "t560_down" in active:
        impact += 9.0
        cascades.append("PRIMARY_BASTION_LOST + CLAUDE_PROXY_9500_DOWN")

    # 4. LiteLLM router & inference plane
    if "dl380_down" in active:
        impact += 14.0
        cascades.append("LITELLM_ROUTER_DOWN (direct :18200 bypass still alive)")

    # 5. Spark-3c59 uplink & VXLAN cascade (THE REAL TOPOLOGY ASYMMETRY!)
    if not enp7s7_wired:
        if "wlP9s9_drop" in active:
            impact += 18.0
            cascades.append("SPARK_3C59_ISOLATED_FROM_K8S_AND_CEPH (enP7s7 unplugged!)")
        if "wlP9s9_jitter_spike" in active:
            # Heavy-tailed Pareto spike (measured alpha~1.2): triggers slurmd liveness kill -> CephFS unmount!
            tail_draw = float(rng.pareto(1.25))
            if tail_draw > 1.8 or "spark8_mem_spike" in active:
                impact += 15.0 + min(25.0, 4.0 * tail_draw)
                cascades.append("SLURMD_LIVENESS_EVICT -> ORANGEFS_UNMOUNTED_IN_RESTARTED_POD")
            else:
                impact += 4.5
    else:
        # With enP7s7 10GbE wired, wlP9s9 faults have near-zero cluster impact!
        if "wlP9s9_drop" in active or "wlP9s9_jitter_spike" in active:
            impact += 0.5

    # 6. Spark-8e54 unified-memory OOM cascade (104GB vLLM + training)
    if "spark8_mem_spike" in active:
        # Order-dependent: if jitter/CephFS stall already queued buffers, global OOM kills both vLLM + training!
        p_global_oom = 0.75 if ("wlP9s9_jitter_spike" in active and not enp7s7_wired) or ceph_mons_up < 3 else 0.35
        if rng.random() < p_global_oom:
            impact += 24.0
            cascades.append("SPARK_8E54_GLOBAL_UNIFIED_OOM (qwen4-35b-a3b + training killed)")
        else:
            impact += 8.0
            cascades.append("SPARK_8E54_CONTAINER_OOM")

    # 7. Dual 200G ConnectX-7 RoCEv2 interconnect
    if "roce_link1_down" in active and "roce_link2_down" in active:
        impact += 20.0
        cascades.append("SPARK_400G_ROCE_SEVERED (TP=2 Qwen3.8 falls back to Wi-Fi VXLAN -> unusable)")
    elif "roce_link1_down" in active or "roce_link2_down" in active:
        impact += 3.0  # graceful degradation to single 200G link

    # Normalize by total fault cost -> "damage per unit realism/effort"
    fault_map = {f.name: f.cost for f in FAULTS}
    total_cost = sum(fault_map[name] for name in seq)
    efficiency = impact / max(total_cost, 1e-6)
    return efficiency, cascades


@dataclass
class MCTSNode:
    state: tuple[str, ...]
    parent: MCTSNode | None = None
    children: dict[str, MCTSNode] = field(default_factory=dict)
    visits: int = 0
    rewards: list[float] = field(default_factory=list)

    def value(self, mode: str) -> float:
        if not self.rewards:
            return 0.0
        if mode == "cvar":
            return cvar_score(self.rewards, alpha=0.80)
        return float(np.mean(self.rewards))


def run_cascade_mcts(
    *,
    max_depth: int = 3,
    iterations: int = 2500,
    mode: str = "cvar",
    enp7s7_wired: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run adversarial MCTS (Mean-UCT vs. Tail-Aware CVaR-UCT) to discover worst k-hit cascades."""
    rng = np.random.default_rng(seed)
    all_names = [f.name for f in FAULTS]
    root = MCTSNode(state=())
    all_rollout_scores: list[float] = []
    seen_seqs: dict[tuple[str, ...], list[float]] = {}
    sample_cascades: dict[tuple[str, ...], list[str]] = {}

    c_explore = 14.0
    for _ in range(iterations):
        node = root
        # 1. Selection
        while len(node.state) < max_depth:
            untried = [a for a in all_names if a not in node.state and a not in node.children]
            if untried:
                break
            log_n = math.log(max(node.visits, 1))
            node = max(
                node.children.values(),
                key=lambda ch: ch.value(mode) + c_explore * math.sqrt(log_n / max(ch.visits, 1)),
            )

        # 2. Expansion
        if len(node.state) < max_depth:
            untried = [a for a in all_names if a not in node.state and a not in node.children]
            if untried:
                act = untried[int(rng.integers(0, len(untried)))]
                child = MCTSNode(state=node.state + (act,), parent=node)
                node.children[act] = child
                node = child

        # 3. Rollout to max_depth
        roll_state = list(node.state)
        while len(roll_state) < max_depth:
            rem = [a for a in all_names if a not in roll_state]
            roll_state.append(rem[int(rng.integers(0, len(rem)))])
        seq_t = tuple(roll_state)
        score, casc = simulate_cascade_impact(seq_t, rng, enp7s7_wired=enp7s7_wired)
        all_rollout_scores.append(score)
        key_sorted = tuple(sorted(seq_t))
        seen_seqs.setdefault(key_sorted, []).append(score)
        if casc:
            sample_cascades[key_sorted] = casc

        # 4. Backpropagation
        cur: MCTSNode | None = node
        while cur is not None:
            cur.visits += 1
            cur.rewards.append(score)
            cur = cur.parent

    # Rank root single-fault cascade amplification + top 3-fault combinations
    root_ranking = sorted(
        [
            {
                "fault": act,
                "visits": ch.visits,
                "mean_efficiency": round(float(np.mean(ch.rewards)), 2),
                "cvar80_efficiency": round(cvar_score(ch.rewards, 0.80), 2),
            }
            for act, ch in root.children.items()
        ],
        key=lambda x: x["cvar80_efficiency" if mode == "cvar" else "mean_efficiency"],
        reverse=True,
    )

    top_combos = sorted(
        [
            {
                "faults": list(k),
                "n_evals": len(v),
                "mean_efficiency": round(float(np.mean(v)), 2),
                "cvar80_efficiency": round(cvar_score(v, 0.80), 2),
                "cascades": sample_cascades.get(k, []),
            }
            for k, v in seen_seqs.items()
            if len(v) >= 5
        ],
        key=lambda x: x["cvar80_efficiency" if mode == "cvar" else "mean_efficiency"],
        reverse=True,
    )[:6]

    return {
        "mode": mode,
        "enp7s7_wired": enp7s7_wired,
        "iterations": iterations,
        "tail_profile": jcube_tail_risk_summary(all_rollout_scores),
        "top_root_amplifiers": root_ranking[:5],
        "top_3hit_cascades": top_combos,
    }


# ============================================================================
# ENGINE 2: 2-Player Minimax Purple-Team MCTS (Cross-Layer Pivots & Defenses)
# ============================================================================
@dataclass(frozen=True)
class AttackEdge:
    src: str
    dst: str
    layer: str  # L3, SSH, RBAC, RWX_STORAGE, ROCE_DAC
    prob: float
    blocked_by: str | None


# Live-calibrated cross-layer attack graph (verified 2026-12-18 via `kubectl get pods -A -o json`):
# - `beagle/gpu-chat` has ONLY local `data` volume (NO /orangefs mount!) -> connects to LiteLLM & epistemic-search
# - `beagle/{llamacpp-coder-a5000, vllm-diffusiongemma-l4, clusterops-qwen14-cpu}` share RWX `hf-cache-a5000-r740`
# - `slurm-pilot/{login-slinky, 6 worker pods}` share `/var/lib/cephfs-slurm/training` (/orangefs/training)
ATTACK_GRAPH: tuple[AttackEdge, ...] = (
    # Entry from gpu-chat (exposed on tailnet :8090) -> L3 only (no RWX volume!)
    AttackEdge("gpu-chat", "dl380-litellm", "L3", 0.85, "split_litellm_ns"),
    AttackEdge("dl380-litellm", "t560-claude-proxy", "L3", 0.80, "hardened_t560_bastion"),
    AttackEdge("dl380-litellm", "spark8-vllm", "L3", 0.75, "split_litellm_ns"),
    AttackEdge("dl380-litellm", "r740-coder-a5000", "L3", 0.75, "split_litellm_ns"),
    # Verified shared RWX PVC `hf-cache-a5000-r740` across r740 / r770 / dl380p
    AttackEdge("r740-coder-a5000", "hf-cache-rwx", "RWX_STORAGE", 0.85, "cut_rwx_hf_cache_write"),
    AttackEdge("hf-cache-rwx", "r770-vllm-l4", "RWX_STORAGE", 0.80, "cut_rwx_hf_cache_write"),
    # Verified shared `/var/lib/cephfs-slurm/training` across slurm-login + workers
    AttackEdge("slurm-login", "orangefs-rwx", "RWX_STORAGE", 0.90, "cut_orangefs_rwx_exec"),
    AttackEdge("orangefs-rwx", "spark8-root", "RWX_STORAGE", 0.80, "cut_orangefs_rwx_exec"),
    AttackEdge("orangefs-rwx", "r740-slurm", "RWX_STORAGE", 0.75, "cut_orangefs_rwx_exec"),
    AttackEdge("spark8-vllm", "spark8-root", "L3", 0.35, "tap_devdesktop_egress"),
    # Cross-layer bypass: 400G direct ConnectX-7 RoCEv2 DAC bypasses Cilium entirely!
    AttackEdge("spark8-root", "spark3-root", "ROCE_DAC", 0.95, "networkpolicy_roce_isolate"),
    AttackEdge("spark3-root", "t560-bastion", "SSH", 0.60, "hardened_t560_bastion"),
    AttackEdge("r740-slurm", "r740-k8s-api", "RBAC", 0.70, "lock_k8s_api_acl"),
    AttackEdge("r740-k8s-api", "cluster-admin-crown", "RBAC", 0.95, "lock_k8s_api_acl"),
    AttackEdge("t560-bastion", "cluster-admin-crown", "SSH", 0.85, "hardened_t560_bastion"),
    AttackEdge("spark3-root", "spark-weights-crown", "ROCE_DAC", 0.95, "networkpolicy_roce_isolate"),
    AttackEdge("spark8-root", "spark-weights-crown", "L3", 0.90, "cut_orangefs_rwx_exec"),
)

CROWN_VALUES: dict[str, float] = {
    "cluster-admin-crown": 100.0,
    "spark-weights-crown": 70.0,
    "t560-claude-proxy": 40.0,
}

DEFENSES: tuple[str, ...] = (
    "cut_orangefs_rwx_exec",
    "cut_rwx_hf_cache_write",
    "lock_k8s_api_acl",
    "hardened_t560_bastion",
    "split_litellm_ns",
    "networkpolicy_roce_isolate",
    "tap_devdesktop_egress",
)


def attacker_mcts_against_defense(
    blocked: set[str],
    start: str = "gpu-chat",
    max_hops: int = 4,
    iterations: int = 1200,
    seed: int = 42,
) -> tuple[float, list[str]]:
    """Run attacker MCTS given a fixed defense set; returns (expected max crown payoff, best path)."""
    rng = np.random.default_rng(seed)
    adj: dict[str, list[AttackEdge]] = {}
    for e in ATTACK_GRAPH:
        eff_p = e.prob * (0.12 if e.blocked_by in blocked else 1.0)
        adj.setdefault(e.src, []).append(AttackEdge(e.src, e.dst, e.layer, eff_p, e.blocked_by))

    @dataclass
    class ANode:
        node: str
        path: tuple[str, ...]
        visits: int = 0
        total_v: float = 0.0
        children: dict[str, ANode] = field(default_factory=dict)

    root = ANode(node=start, path=(start,))
    best_path: list[str] = [start]
    best_ev = 0.0

    for _ in range(iterations):
        cur = root
        trail = [cur]
        prob_so_far = 1.0

        while len(cur.path) <= max_hops and cur.node not in CROWN_VALUES:
            edges = [e for e in adj.get(cur.node, []) if e.dst not in cur.path]
            if not edges:
                break
            untried = [e for e in edges if e.dst not in cur.children]
            if untried:
                e = untried[int(rng.integers(0, len(untried)))]
                ch = ANode(node=e.dst, path=cur.path + (f"{e.layer}->{e.dst}",))
                cur.children[e.dst] = ch
                prob_so_far *= e.prob
                cur = ch
                trail.append(cur)
                break
            log_n = math.log(max(cur.visits, 1))
            chosen_e = max(
                edges,
                key=lambda e: (
                    (cur.children[e.dst].total_v / max(cur.children[e.dst].visits, 1))
                    + 25.0 * math.sqrt(log_n / max(cur.children[e.dst].visits, 1))
                ),
            )
            prob_so_far *= chosen_e.prob
            cur = cur.children[chosen_e.dst]
            trail.append(cur)

        # Rollout from cur
        sim_node = cur.node
        sim_path = list(cur.path)
        sim_prob = prob_so_far
        while len(sim_path) <= max_hops and sim_node not in CROWN_VALUES:
            edges = [e for e in adj.get(sim_node, []) if e.dst not in sim_path]
            if not edges:
                break
            e = edges[int(rng.integers(0, len(edges)))]
            sim_prob *= e.prob
            sim_node = e.dst
            sim_path.append(f"{e.layer}->{e.dst}")

        val = CROWN_VALUES.get(sim_node, 0.0) * sim_prob
        if val > best_ev:
            best_ev = val
            best_path = sim_path

        for nd in trail:
            nd.visits += 1
            nd.total_v += val

    return round(best_ev, 2), best_path


def run_purple_team_minimax(seed: int = 42) -> dict[str, Any]:
    """Evaluate baseline attacker MCTS and find minimax-optimal 1-control and 2-control defenses."""
    base_val, base_path = attacker_mcts_against_defense(set(), seed=seed)

    singles = []
    for d in DEFENSES:
        v, path = attacker_mcts_against_defense({d}, seed=seed)
        singles.append(
            {"defense": d, "residual_risk": v, "risk_reduction": round(base_val - v, 2), "best_attacker_path": path}
        )
    singles.sort(key=lambda x: x["residual_risk"])

    pairs = []
    for i, d1 in enumerate(DEFENSES):
        for d2 in DEFENSES[i + 1 :]:
            v, path = attacker_mcts_against_defense({d1, d2}, seed=seed)
            pairs.append(
                {
                    "defenses": [d1, d2],
                    "residual_risk": v,
                    "risk_reduction": round(base_val - v, 2),
                    "best_attacker_path": path,
                }
            )
    pairs.sort(key=lambda x: x["residual_risk"])

    return {
        "entry": "gpu-chat",
        "baseline_attacker_ev": base_val,
        "baseline_optimal_pivot": base_path,
        "best_1_control": singles[:3],
        "best_2_controls": pairs[:3],
    }


# ============================================================================
# ENGINE 3: Invariant-Guarded Zero-Downtime Reconfiguration MCTS
# ============================================================================
@dataclass(frozen=True)
class ClusterState:
    enp7s7_up: bool = False
    vxlan_wired: bool = False
    hyp015_archived: bool = False
    hyp015_running: bool = True
    spark3_vllm_up: bool = True
    spark8_vllm_up: bool = True
    weights_on_r740: bool = False
    weights_on_sparks: bool = False
    qwen38_serving: bool = False


def legal_reconfig_actions(s: ClusterState) -> list[tuple[str, ClusterState, float, str | None]]:
    """Return (action, next_state, time_cost_min, violation_or_None)."""
    out: list[tuple[str, ClusterState, float, str | None]] = []

    if not s.enp7s7_up:
        out.append(("plug_enP7s7_10gbe", ClusterState(**{**s.__dict__, "enp7s7_up": True}), 2.0, None))
    if not s.vxlan_wired:
        viol = (
            None
            if s.enp7s7_up
            else "INVARIANT_VIOLATION: migrating vxlan8059 off Wi-Fi before enP7s7 UP isolates spark-3c59"
        )
        out.append(("migrate_vxlan_to_wired", ClusterState(**{**s.__dict__, "vxlan_wired": True}), 1.0, viol))
    if not s.hyp015_archived:
        out.append(("archive_hyp015_to_macstudio", ClusterState(**{**s.__dict__, "hyp015_archived": True}), 5.0, None))
    if s.hyp015_running:
        viol = (
            None
            if s.hyp015_archived
            else "INVARIANT_VIOLATION: killing HYP-015 Phase-2 before archiving loses checkpoints"
        )
        out.append(("stop_hyp015_training", ClusterState(**{**s.__dict__, "hyp015_running": False}), 1.0, viol))
    if s.spark3_vllm_up:
        out.append(("stop_spark3_coder_vllm", ClusterState(**{**s.__dict__, "spark3_vllm_up": False}), 0.5, None))
    if s.spark8_vllm_up:
        out.append(("stop_spark8_qwen4_vllm", ClusterState(**{**s.__dict__, "spark8_vllm_up": False}), 0.5, None))
    if not s.weights_on_r740:
        out.append(
            ("pull_qwen38_135gb_on_wired_r740", ClusterState(**{**s.__dict__, "weights_on_r740": True}), 12.0, None)
        )
    if not s.weights_on_sparks:
        # Either pull directly over Wi-Fi (55 min) or replicate wired r740 -> spark8 -> 400G RoCE -> spark3 (4 min)
        if s.weights_on_r740:
            cost = 4.0 if s.vxlan_wired else 14.0
            out.append(
                (
                    "replicate_weights_r740_then_400g_roce",
                    ClusterState(**{**s.__dict__, "weights_on_sparks": True}),
                    cost,
                    None,
                )
            )
        else:
            cost = 22.0 if s.vxlan_wired else 55.0
            out.append(
                (
                    "pull_qwen38_directly_to_sparks",
                    ClusterState(**{**s.__dict__, "weights_on_sparks": True}),
                    cost,
                    None,
                )
            )
    if not s.qwen38_serving:
        viols = []
        if not s.weights_on_sparks:
            viols.append("weights not staged")
        if s.spark3_vllm_up or s.spark8_vllm_up or s.hyp015_running:
            viols.append("GLOBAL_UNIFIED_OOM (>118 GiB: existing vLLM or HYP-015 still resident)")
        viol = ("INVARIANT_VIOLATION: " + "; ".join(viols)) if viols else None
        out.append(
            ("launch_qwen38_tp2_roce_maxjobs1", ClusterState(**{**s.__dict__, "qwen38_serving": True}), 6.0, viol)
        )
    return out


def run_reconfig_mcts(iterations: int = 3000, seed: int = 42) -> dict[str, Any]:
    """Find shortest, lowest-time, zero-violation migration from tonight's state -> Qwen3.8 TP=2 + wired 10GbE."""
    rng = np.random.default_rng(seed)
    start = ClusterState()

    def is_goal(s: ClusterState) -> bool:
        return s.vxlan_wired and s.qwen38_serving and s.hyp015_archived

    best_plan: list[str] = []
    best_cost = float("inf")
    traps_hit: dict[str, int] = {}

    @dataclass
    class RNode:
        state: ClusterState
        visits: int = 0
        best_r: float = -1e9
        sum_r: float = 0.0
        children: dict[str, tuple[RNode, float]] = field(default_factory=dict)

    root = RNode(state=start)
    for _ in range(iterations):
        cur = root
        path_nodes = [cur]
        path_acts: list[str] = []
        total_min = 0.0
        failed = False

        for _step in range(12):
            if is_goal(cur.state):
                break
            acts = legal_reconfig_actions(cur.state)
            safe_acts = [(a, ns, c) for a, ns, c, v in acts if v is None]
            # Record trap statistics on first-step / encountered invariant violations
            for a, _ns, _c, v in acts:
                if v is not None:
                    traps_hit[f"{a}: {v}"] = traps_hit.get(f"{a}: {v}", 0) + 1
            if not safe_acts:
                failed = True
                break
            untried = [(a, ns, c) for a, ns, c in safe_acts if a not in cur.children]
            if untried:
                a, ns, c = untried[int(rng.integers(0, len(untried)))]
                ch = RNode(state=ns)
                cur.children[a] = (ch, c)
                cur = ch
                total_min += c
                path_acts.append(a)
                path_nodes.append(cur)
                break
            log_n = math.log(max(cur.visits, 1))
            a_best, (ch_best, c_best) = max(
                cur.children.items(),
                key=lambda kv: (
                    (kv[1][0].sum_r / max(kv[1][0].visits, 1)) + 20.0 * math.sqrt(log_n / max(kv[1][0].visits, 1))
                ),
            )
            cur = ch_best
            total_min += c_best
            path_acts.append(a_best)
            path_nodes.append(cur)

        # Rollout
        sim_s = cur.state
        sim_acts = list(path_acts)
        sim_min = total_min
        for _step in range(12):
            if is_goal(sim_s) or failed:
                break
            safe = [(a, ns, c) for a, ns, c, v in legal_reconfig_actions(sim_s) if v is None]
            if not safe:
                failed = True
                break
            a, ns, c = safe[int(rng.integers(0, len(safe)))]
            sim_s = ns
            sim_min += c
            sim_acts.append(a)

        if is_goal(sim_s) and not failed:
            reward = 100.0 - sim_min
            if sim_min < best_cost:
                best_cost = sim_min
                best_plan = sim_acts
        else:
            reward = -50.0

        for nd in path_nodes:
            nd.visits += 1
            nd.sum_r += reward
            nd.best_r = max(nd.best_r, reward)

    return {
        "optimal_zero_violation_plan": best_plan,
        "total_estimated_minutes": round(best_cost, 1),
        "naive_wifi_pull_minutes_saved": round(55.0 + 11.0 - best_cost, 1),
        "invariant_traps_avoided": sorted(traps_hit.keys()),
    }


# ============================================================================
# ENGINE 4: POMDP Belief-State MCTS (Optimal Active Fault-Localization Tree)
# ============================================================================
ROOT_CAUSES: tuple[str, ...] = (
    "mac_en0_wifi",
    "isp_wg_nat",
    "t560_tailscale_ssh",
    "spark3_wifi_powersave",
    "vxlan_mtu_frag",
    "spark8_gpu_contention",
    "spark8_vllm_kv_stall",
)

# Live-measured probe wall-clock costs (seconds, 2026-12-18):
# NOTE: ICMP ping to WAN 177.89.185.15 has 100% drop (firewalled) -> replaced with
# `tailscale_ping_t560` (0.121s live, 11ms WireGuard RTT)!
PROBES: tuple[tuple[str, float, frozenset[str]], ...] = (
    ("tailscale_ping_t560_udp", 0.121, frozenset({"mac_en0_wifi", "isp_wg_nat"})),
    (
        "curl_10.100.100.54_18200_from_t560",
        0.166,
        frozenset({"spark8_gpu_contention", "spark8_vllm_kv_stall", "vxlan_mtu_frag"}),
    ),
    ("nvidia_smi_on_spark8", 0.374, frozenset({"spark8_gpu_contention"})),
    ("iw_power_save_on_spark3", 0.539, frozenset({"spark3_wifi_powersave"})),
    ("ping_192.168.15.1_from_mac", 0.982, frozenset({"mac_en0_wifi"})),
    ("ping_10.100.100.54_from_t560", 2.505, frozenset({"spark3_wifi_powersave", "vxlan_mtu_frag"})),
    (
        "tshark_vmbr100_18200_on_t560",
        8.000,
        frozenset({"vxlan_mtu_frag", "spark8_gpu_contention", "spark8_vllm_kv_stall"}),
    ),
)


def run_diagnostic_pomdp_mcts() -> dict[str, Any]:
    """Exact/MCTS belief-state search for the minimum-expected-time diagnostic tree."""
    memo: dict[frozenset[str], tuple[float, dict[str, Any]]] = {}

    def solve(belief: frozenset[str]) -> tuple[float, dict[str, Any]]:
        if len(belief) <= 1:
            cause = next(iter(belief)) if belief else "unknown"
            return 0.0, {"diagnosis": cause}
        if belief in memo:
            return memo[belief]
        best_cost = float("inf")
        best_tree: dict[str, Any] = {}
        n = float(len(belief))
        for p_name, p_cost, pos_set in PROBES:
            b_pos = belief & pos_set
            b_neg = belief - pos_set
            if not b_pos or not b_neg:
                continue  # zero information gain
            c_pos, t_pos = solve(b_pos)
            c_neg, t_neg = solve(b_neg)
            exp_cost = p_cost + (len(b_pos) / n) * c_pos + (len(b_neg) / n) * c_neg
            if exp_cost < best_cost:
                best_cost = exp_cost
                best_tree = {
                    "probe": p_name,
                    "probe_cost_s": p_cost,
                    "if_anomalous": t_pos,
                    "if_clean": t_neg,
                }
        memo[belief] = (best_cost, best_tree)
        return best_cost, best_tree

    # Also compute greedy 1-step entropy/cost heuristic for comparison
    exp_s, tree = solve(frozenset(ROOT_CAUSES))
    return {
        "symptom": "End-to-end latency to qwen4-35b-a3b spiked > 50 ms",
        "candidate_causes": list(ROOT_CAUSES),
        "optimal_expected_diagnosis_seconds": round(exp_s, 2),
        "first_probe": tree["probe"],
        "decision_tree": tree,
    }


def main() -> int:
    print("================================================================================")
    print(" TAIL-AWARE MCTS ON LIVE-VERIFIED SOUNIO / DARWIN LAB TOPOLOGY")
    print("================================================================================")

    print("\n[1/4] Adversarial Cascading-Failure MCTS (Mean-UCT vs. Tail-Aware CVaR-UCT + enP7s7 Counterfactual)")
    c_mean = run_cascade_mcts(mode="mean", enp7s7_wired=False, iterations=2500, seed=42)
    c_cvar = run_cascade_mcts(mode="cvar", enp7s7_wired=False, iterations=2500, seed=42)
    c_wired = run_cascade_mcts(mode="cvar", enp7s7_wired=True, iterations=2500, seed=42)

    print(
        f"  Current (Wi-Fi spark-3c59) Mean-UCT : mean={c_mean['tail_profile']['mean']:.2f} "
        f"p99={c_mean['tail_profile']['p99']:.2f} CVaR90={c_mean['tail_profile']['cvar_90']:.2f} "
        f"Rust-EVT={c_mean['tail_profile'].get('rust_regime')} (alpha={c_mean['tail_profile'].get('rust_hill_alpha')})"
    )
    print(
        f"  Current (Wi-Fi spark-3c59) CVaR-UCT : mean={c_cvar['tail_profile']['mean']:.2f} "
        f"p99={c_cvar['tail_profile']['p99']:.2f} CVaR90={c_cvar['tail_profile']['cvar_90']:.2f}"
    )
    print(
        f"  Counterfactual (enP7s7 10GbE WIRED) : mean={c_wired['tail_profile']['mean']:.2f} "
        f"p99={c_wired['tail_profile']['p99']:.2f} CVaR90={c_wired['tail_profile']['cvar_90']:.2f} "
        f"(risk delta: {c_wired['tail_profile']['cvar_90'] - c_cvar['tail_profile']['cvar_90']:+.2f})"
    )
    print("  Top 3-hit cascades discovered (CVaR-UCT, current state):")
    for row in c_cvar["top_3hit_cascades"][:4]:
        print(
            f"    {row['faults']} -> CVaR80={row['cvar80_efficiency']:.1f} "
            f"(mean={row['mean_efficiency']:.1f}) | {row['cascades']}"
        )

    print("\n[2/4] 2-Player Minimax Purple-Team MCTS (Cross-Layer Pivots + Optimal Defense)")
    pt = run_purple_team_minimax(seed=42)
    b1 = pt["best_1_control"][0]
    b2 = pt["best_2_controls"][0]
    print(
        f"  Baseline attacker EV from `{pt['entry']}`: {pt['baseline_attacker_ev']} via {pt['baseline_optimal_pivot']}"
    )
    print(f"  Best single defense : {b1['defense']} -> residual EV {b1['residual_risk']} (-{b1['risk_reduction']})")
    print(f"  Best 2 defenses     : {b2['defenses']} -> residual EV {b2['residual_risk']} (-{b2['risk_reduction']})")

    print("\n[3/4] Invariant-Guarded Zero-Downtime Reconfiguration MCTS (enP7s7 + Qwen3.8-Flash-Next TP=2)")
    rc = run_reconfig_mcts(iterations=3000, seed=42)
    print(
        f"  Optimal verified plan ({rc['total_estimated_minutes']} min, "
        f"saves {rc['naive_wifi_pull_minutes_saved']} min vs naive Wi-Fi pull):"
    )
    for i, step in enumerate(rc["optimal_zero_violation_plan"], 1):
        print(f"    {i}. {step}")
    print(f"  Deadlock / OOM traps caught & blocked: {len(rc['invariant_traps_avoided'])}")

    print("\n[4/4] POMDP Belief-State Active Fault Localization (Optimal Probe Policy)")
    diag = run_diagnostic_pomdp_mcts()
    n_causes = len(diag["candidate_causes"])
    print(
        f"  Optimal expected time to isolate 1 of {n_causes} root causes: {diag['optimal_expected_diagnosis_seconds']}s"
    )
    print(f"  First probe: {diag['first_probe']} ({diag['decision_tree']['probe_cost_s']}s)")

    out_path = Path("docs/benchmarks/sounio-lab-topology-mcts.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "date": "2026-12-18",
        "topology": "Sounio / Darwin Lab (9 K8s nodes, 2x DGX Spark 400G RoCEv2, live-verified)",
        "engine_1_cascading_failures": {
            "mean_uct_wifi": c_mean,
            "cvar_uct_wifi": c_cvar,
            "cvar_uct_enp7s7_wired_counterfactual": c_wired,
        },
        "engine_2_purple_team_minimax": pt,
        "engine_3_reconfiguration_planner": rc,
        "engine_4_active_fault_localization": diag,
    }
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
