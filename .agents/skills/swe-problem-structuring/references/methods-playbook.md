# Problem Structuring Methods Playbook (JCube)

Practical worksheets and JCube-grounded examples for Cynefin 5C, SCQA, MECE Issue Trees, First Principles decomposition, and Root-Cause Analysis (5 Whys, Ishikawa Fishbone, Fault Tree Analysis).

---

## 1. Cynefin 5C Decision Matrix (JCube Examples)

| Domain | Signal / Diagnostic Question | Action Pattern | Concrete JCube Example |
| :--- | :--- | :--- | :--- |
| **Clear** | "Is there a single documented, repeatable procedure?" | Sense → Categorize → Respond | Running `ruff check .`, bumping `CHANGELOG.md` format, or adding a missing docstring. |
| **Complicated** | "Can domain analysis predict the right design before coding?" | Sense → Analyze → Respond | Designing Arrow IPC keyed embedding alignment (`embedding_artifact.py` + `rust/src/bin/jcube-fit.rs`) or adding a new DuckDB/ADBC connector fallback tier. |
| **Complex** | "Will emergent data/model behavior surprise us regardless of upfront theory?" | Probe → Sense → Respond | Testing whether a new SOTA JEPA regularizer improves Glosa AUC on a 20k-node hospital TKG (must run a seeded spike `HYP-NNN` first, as in `docs/v7-design.md`). |
| **Chaotic** | "Is damage actively compounding right now?" | Act → Sense → Respond | A Modal A100 training run burning compute with NaN loss or broken probe metrics (kill the run immediately, capture logs, then diagnose). |
| **Confused / Aporetic** | "Are we arguing about solutions because sub-problems belong to different domains?" | Decompose → Re-classify | "Make JCube training faster and more accurate": split into *Clear* (enable Rust `--release`), *Complicated* (Arrow C Data zero-copy marshaling), and *Complex* (loss objective ablation). |

---

## 2. SCQA Worked Example (JCube)

```markdown
- **Situation**: `event-jepa-cube` ships pure-Rust Arrow kernels (`libjcube_arrow_ipc`) alongside Python fallbacks, and CI enforces `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short`.
- **Complication**: Adding a new graph-training feature in Python without matching C ABI parity in `rust/src/learning.rs` risks silent behavioral drift between `jcube-fit` and `train_graph`, or breaking torchless wheels across 5 platforms.
- **Question**: How should we expose and test deterministic graph embedding training so Python and standalone `jcube-fit` produce identical Arrow IPC artifacts without PyO3 or PyTorch dependencies?
- **Answer**: Implement the core trainer in `rust/src/learning.rs`, expose it over `#[no_mangle] pub extern "C"` Arrow IPC buffers with `catch_unwind`, invoke the same kernel from `event_jepa_cube/native_learning.py` and `rust/src/bin/jcube-fit.rs`, and gate parity in `tests/` under `JCUBE_REQUIRE_NATIVE=1`.
```

---

## 3. MECE Issue Trees

### Construction Rules
1. **State the root question** at the top (Diagnostic: *"Why did metric X drop?"* or Solution: *"How do we cut latency by 50%?"*).
2. **Partition by a single clean axis at each level** (e.g., pipeline stage, algebraic factor, architectural layer, or time phase).
3. **Run the Overlap Test (ME)**: Can any leaf cause/action belong to two sibling branches? If yes, re-partition the axis.
4. **Run the Gap Test (CE)**: Could the root problem occur without any branch firing? If yes, add the missing branch — never hide gaps in a lazy `"Other"` bucket.
5. **Prune early**: Prioritize branches with highest likelihood × impact before deep-diving low-probability leaves.

### Example JCube Diagnostic MECE Tree ("Why did a downstream temporal probe AUC drop?")
```text
Root: Downstream probe AUC regressed vs baseline
├── 1. Data & Temporal Split Integrity
│   ├── 1a. Post-label lookahead removed (baseline was leaked)
│   ├── 1b. Node-ID misalignment (`node_vocab` mismatch in `embedding_artifact.py`)
│   └── 1c. Feature scaling / missing-value schema drift
├── 2. Representation Learning Dynamics
│   ├── 2a. Objective conflict (e.g., auxiliary loss fighting primary JEPA objective, cf. V5)
│   ├── 2b. Dimensional collapse (low `effective_rank` / SIGReg miscalibration)
│   └── 2c. Non-finite gradients / numerical overflow in heavy-tailed targets
└── 3. Execution & Environment Parity
    ├── 3a. RNG seed / nondeterministic GPU kernel variance
    └── 3b. Native Rust kernel vs Python fallback divergence
```

---

## 4. First Principles 4-Step Protocol

1. **List Current Assumptions**: Write down every implicit constraint ("we need PyTorch for flows", "we need PyO3 to call Rust from Python", "we need a 10-epoch A100 run to test a sampler").
2. **Interrogate Each Against Hard Axioms**: Ask *"Is this a law of mathematics/hardware/OS, or merely a convention?"*
   - *Convention*: "Python calls Rust via PyO3."
   - *Hard Axiom*: "Apache Arrow defines a language-agnostic C Data Interface (`FFI_ArrowArray`) and IPC format; `ctypes` + `cdylib` transfers buffers with zero CPython/NumPy ABI coupling."
3. **Extract Minimal Irreducible Requirements**: Keep only mathematical invariants (e.g., invertible monotone bijections, causal folds, `catch_unwind` at FFI) and user contracts.
4. **Rebuild From Scratch**: Design the smallest system that satisfies those axioms directly, then compare against the status quo.

---

## 5. Root-Cause Analysis (RCA) Worksheets

### 5.1 5 Whys (Strictly Linear Causal Chains ONLY)

> **Scope Guard**: If ANY "Why?" step reveals **two or more independent necessary causes**, STOP using 5 Whys immediately and switch to Ishikawa Fishbone (§5.2) or Fault Tree Analysis (§5.3).

```markdown
- **Symptom**: <Single observable failure>
1. **Why?** <Direct proximate cause>
2. **Why?** <Underlying mechanism>
3. **Why?** <Missing check / design assumption>
4. **Why?** <Process / tooling / architecture gap>
5. **Why?** <Systemic root cause>
- **Single-Chain Check**: Are there other independent contributing factors? [ ] No (valid 5 Whys) | [ ] Yes (STOP → switch to Fishbone/FTA)
- **Systemic Fix (Guardrail Locus)**: <Rule / Test / Hook / Code Assertion>
```

### 5.2 Ishikawa (Fishbone) Diagram (Multi-Factor Failures)

Enumerate contributing causes across all 6 engineering categories before ranking interventions:

```markdown
**Failure Effect**: <e.g., V5 18-hour A100 run (~$78) degraded epoch-2 downstream probe metrics (`docs/V5_POSTMORTEM.md`)>

- **Code / Math Logic**: <e.g., Auxiliary contrastive/reconstruction losses conflicted with primary temporal objective>
- **Data / Arrow Schema**: <e.g., Non-stationary entity distribution, truncation boundary skew>
- **Compute / Infrastructure**: <e.g., Paid A100 launched without cheap L4 `--action smoke` gate>
- **CI / Tooling / Preflight**: <e.g., Missing mandatory 4-step pre-flight checklist (`docs/V63_PREFLIGHT.md`)>
- **Tests / Observability**: <e.g., No early epoch-1 downstream probe abort gate (`verify_v62_epoch1.py`)>
- **External Dependencies**: <e.g., `pyg-lib` / sampler version mismatch>
```

### 5.3 Fault Tree Analysis (FTA — Deductive `AND` / `OR` Gates)

Use FTA when modeling how multiple defenses failed simultaneously, and extract **minimal cut sets** (smallest sets of basic events sufficient to trigger the top failure):

```text
TOP EVENT: Silent Broken Native Artifact Shipped to Users
  └── [OR]
       ├── Gate A: Uncaught Rust Panic Crashes Host Python Process
       │    └── [AND]
       │         ├── Basic 1: Panic path reachable inside `rust/src/*.rs`
       │         └── Basic 2: Missing `std::panic::catch_unwind` at `extern "C"` boundary
       └── Gate B: Broken `cdylib` Silently Masked by Python Fallback
            └── [AND]
                 ├── Basic 3: Shared library symbol mismatch or missing platform binary
                 └── Basic 4: Test suite executed without `JCUBE_REQUIRE_NATIVE=1`

Minimal Cut Sets:
  1. {Basic 1, Basic 2} → Eliminate via mandatory `catch_unwind` wrapper + Rust FFI panic test.
  2. {Basic 3, Basic 4} → Eliminate via mandatory `JCUBE_REQUIRE_NATIVE=1` in CI and local matrix.
```
