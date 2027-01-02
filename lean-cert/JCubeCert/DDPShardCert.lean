import JCubeCert.NatC

/-!
  # JCubeCert.DDPShardCert — Zero-Axiom Certification of `V6Trainer` DDP Node Sharding

  Zero-Mathlib, **zero-axiom** (`0 propext`, `0 Classical.choice`, `0 Quot.sound`,
  `0 Lean.ofReduceBool`, `0 sorry`) Lean 4.37.1 proofs certifying:
  1. `jcube`'s exact `V6Trainer` multi-GPU DDP node sharding (`scale_pipeline_v6.py:1918-1922`):
       `per_rank = total // world_size`
       `start = rank * per_rank`
       `end = start + per_rank if rank < world_size - 1 else total`
  2. Balanced CSR worker sharding (`ZeroAxiom.NatC.csr_partition_*`) as an alternative schedule.
  3. 128D `INT4_G64` projection/embedding INT32 overflow freedom (`128 * 8 * 127 = 130,048 < INT32_MAX`).
-/

namespace JCubeCert.DDP
open ZeroAxiom.NatC

-- ===========================================================================
-- 1. V6Trainer Exact Tail-Remainder DDP Sharding (5 Zero-Axiom Roots)
-- ===========================================================================

theorem v6_ddp_shard_bounds (total worldSize rank : Nat)
    (hw : 0 < worldSize) (hr : rank < worldSize) :
    ddpStart total worldSize rank ≤ ddpEnd total worldSize rank ∧
    ddpEnd total worldSize rank ≤ total :=
  ddp_partition_bounds total worldSize rank hw hr

theorem v6_ddp_shard_disjoint (total worldSize r1 r2 : Nat)
    (hlt : r1 < r2) (hr2 : r2 < worldSize) :
    ddpEnd total worldSize r1 ≤ ddpStart total worldSize r2 :=
  ddp_partition_disjoint total worldSize r1 r2 hlt hr2

theorem v6_ddp_shard_complete (total worldSize idx : Nat)
    (hw : 0 < worldSize) (hidx : idx < total) :
    ∃ r, r < worldSize ∧ ddpStart total worldSize r ≤ idx ∧ idx < ddpEnd total worldSize r :=
  ddp_partition_complete total worldSize idx hw hidx

theorem v6_ddp_shard_unique (total worldSize idx r1 r2 : Nat)
    (hw : 0 < worldSize) (hr1 : r1 < worldSize) (hr2 : r2 < worldSize)
    (h1 : ddpStart total worldSize r1 ≤ idx ∧ idx < ddpEnd total worldSize r1)
    (h2 : ddpStart total worldSize r2 ≤ idx ∧ idx < ddpEnd total worldSize r2) :
    r1 = r2 :=
  ddp_partition_unique total worldSize idx r1 r2 hw hr1 hr2 h1 h2

theorem v6_ddp_small_total_tail (total worldSize rank : Nat)
    (hw : 0 < worldSize) (hlt : total < worldSize) (hr : rank < worldSize) :
    ddpStart total worldSize rank = 0 ∧
    (if rank + 1 < worldSize then ddpEnd total worldSize rank = 0
     else ddpEnd total worldSize rank = total) :=
  ddp_small_total_tail total worldSize rank hw hlt hr

-- ===========================================================================
-- 2. Balanced CSR Worker Sharding (4 Zero-Axiom Roots)
-- ===========================================================================

theorem v6_balanced_shard_bounds (total worldSize rank : Nat)
    (hw : 0 < worldSize) (hr : rank < worldSize) :
    workerStart total worldSize rank ≤ workerEnd total worldSize rank ∧
    workerEnd total worldSize rank ≤ total :=
  csr_partition_bounds total worldSize rank hw hr

theorem v6_balanced_shard_disjoint (total worldSize r1 r2 : Nat)
    (hw : 0 < worldSize) (hlt : r1 < r2) :
    workerEnd total worldSize r1 ≤ workerStart total worldSize r2 :=
  csr_partition_disjoint total worldSize r1 r2 hw hlt

theorem v6_balanced_shard_complete (total worldSize idx : Nat)
    (hw : 0 < worldSize) (hidx : idx < total) :
    ∃ r, r < worldSize ∧ workerStart total worldSize r ≤ idx ∧ idx < workerEnd total worldSize r :=
  csr_partition_complete total worldSize idx hw hidx

theorem v6_balanced_shard_unique (total worldSize idx r1 r2 : Nat)
    (hw : 0 < worldSize)
    (h1 : workerStart total worldSize r1 ≤ idx ∧ idx < workerEnd total worldSize r1)
    (h2 : workerStart total worldSize r2 ≤ idx ∧ idx < workerEnd total worldSize r2) :
    r1 = r2 :=
  csr_partition_unique total worldSize idx r1 r2 hw h1 h2

-- ===========================================================================
-- 3. 128D INT4_G64 Projection/Embedding INT32 Overflow Freedom (1 Root)
-- ===========================================================================

theorem v6_int4_emb128_no_int32_overflow (terms : List Nat)
    (hlen : terms.length ≤ 128)
    (hmag : ∀ t ∈ terms, t ≤ 8 * 127) :
    sumNat terms ≤ 130048 ∧ 130048 < 2147483647 := by
  constructor
  · exact Nat.le_trans (sumNat_bound terms (8 * 127) hmag)
      (Nat.le_trans (Nat.mul_le_mul_right (8 * 127) hlen) (by decide))
  · decide

end JCubeCert.DDP
