# Adversarial Self-Critic, Pre-Mortem & Cognitive Bias Rubric (JCube)

Scoring rubric, Gary Klein 7-step Pre-Mortem worksheet, Cognitive Bias audit questions, and JCube-specific red-team failure probes.

---

## 1. 5-Point Adversarial Self-Critic Scoring Rubric

| # | Dimension | `PASS` | `WARN` (Proceed with Note) | `BLOCK` (Must Fix Before Completion) |
|---:|---|---|---|---|
| 1 | **Pre-Mortem (Top 3 Failure Causes)** | 3 concrete, file/symbol-specific failure modes analyzed and mitigated or explicitly bounded. | Minor residual risk documented with clear monitoring/revisit trigger. | High-likelihood / high-blast-radius failure mode unmitigated (e.g., silent fallback, data leakage, FFI panic). |
| 2 | **Steelmanning Rejected Alternative** | Strongest honest case for top alternative articulated; objective criterion explains why chosen approach wins. | Alternative noted briefly without revisit trigger. | Alternative ignored or strawmanned; design relies on unexamined preference. |
| 3 | **Edge Cases & Failure Modes** | Empty/null/NaN, small-sample/negative-$\xi$, scale, malformed Arrow, concurrency, and rollback explicitly handled & tested. | Non-critical corner case deferred with explicit `TD-NNN`. | Untested boundary can corrupt outputs, crash FFI, or leak post-label data. |
| 4 | **Invariants, Evidence & Debt** | Fresh post-edit verification outputs cited; zero `INV-NNN` regressions; all shortcuts registered as `TD-NNN` + `TODO(TD-NNN)`. | Non-blocking doc sync follow-up tracked. | Stale/missing command evidence, `INV-NNN` broken, bare `TODO`, or `Deliberate / Reckless` shortcut. |
| 5 | **Cognitive Bias Audit** | Evidence explicitly counters Confirmation, Sunk Cost, Anchoring, and Premature Optimization biases. | Minor scope creep trimmed before merge. | Solution defends prior sunk code despite simpler fix or over-engineers beyond requirements. |

---

## 2. Gary Klein 7-Step Pre-Mortem Worksheet

```markdown
### Pre-Mortem: <Milestone / RFC / Release Name> (`YYYY-MM-DD`)

1. **Plan Brief**: <2–3 sentence summary of target change, scope, and timeline.>
2. **Prospective Hindsight Premise**: *"It is 6 months from now (or post-release), and this plan has failed completely. Below is why it happened."*
3. **Independent Failure Causes Listed** (unfiltered):
   - <Cause 1>
   - <Cause 2>
   - <Cause 3>
   - <Cause 4>
4. **Deduplicated & Clustered Themes**: <e.g., Runtime/FFI, Math/EVT, Evaluation Leakage, Operational/Cost>
5. **Ranked Risk Table (Likelihood × Blast Radius)**:
   | Rank | Failure Cause | Likelihood | Blast Radius | Detection Signal |
   |---:|---|---|---|---|
   | 1 | <Top concrete failure> | High/Med/Low | High/Med/Low | <Exact metric/test/log> |
   | 2 | <Second failure> | High/Med/Low | High/Med/Low | <Exact metric/test/log> |
   | 3 | <Third failure> | High/Med/Low | High/Med/Low | <Exact metric/test/log> |
6. **Risk-to-Guardrail Conversion**:
   | Rank | Concrete Preventive Guardrail (Test / Rule / Hook / Pre-Flight Gate / Invariant) | DRI | Target Milestone |
   |---:|---|---|---|
   | 1 | <Executable guardrail — never "be more careful"> | `<DRI>` | `<Milestone>` |
   | 2 | <Executable guardrail> | `<DRI>` | `<Milestone>` |
   | 3 | <Executable guardrail> | `<DRI>` | `<Milestone>` |
7. **Midpoint Revisit Checkpoint**: `<Date or Milestone Checkpoint — what early warning signs we will inspect>`
```

---

## 3. Cognitive Bias Audit Questions

Ask all 5 before signing off:

1. **Confirmation Bias**: *"What experiment or input did I actively try to **break** my own implementation, not just confirm it?"*
2. **Sunk Cost Fallacy**: *"If I were starting fresh today with zero code written, would I keep this design or pick a cleaner alternative?"*
3. **Anchoring Bias**: *"Am I copying a threshold, schema, or hyperparameter from an earlier experiment/paper without verifying it on current data?"*
4. **Premature Optimization / Over-Engineering**: *"Does every abstraction, extra dependency, or optimization solve a measured bottleneck or hard invariant today?"*
5. **Optimism Bias**: *"Did I verify the unhappy paths (missing Rust `.so`, small sample `<20`, negative $\xi$, unquoted identifiers, disk error) as thoroughly as the happy path?"*

---

## 4. JCube Domain Red-Team Failure Probes

Run this domain checklist on every non-trivial diff in `josaum/jcube`:

- **Zero-`torch` Leak**: Does `import event_jepa_cube` or any non-reference module eagerly import `torch`? Remember `hyper_tail_flow.py` is zero-`torch` native while `reference_hyper_tail_flow.py` and `tail_flow.py` MUST stay PEP 562 lazy.
- **Rust C ABI Safety**: Does every `#[no_mangle] pub extern "C"` entry point in `rust/src/` wrap execution in `std::panic::catch_unwind`, avoid PyO3/NumPy ABI coupling, and pair `IpcBuffer` allocations with `jcube_ipc_free_buffer`?
- **Native Silent Fallback**: Were Python tests executed with `JCUBE_REQUIRE_NATIVE=1` so broken native loading cannot hide behind a fallback?
- **EVT Monotonicity & Negative-$\xi$**: Does `tail_analytics.py` / `rust/src/tail_analytics.rs` avoid lowering the GPD threshold when `raw_exceedances < min_tail_exceedances` (default `20`), and forbid classifying `xi < 0.0` as Extremistan infinite variance/mean?
- **Safe Artifacts & Alignment**: Are embeddings written exclusively via Arrow IPC (`"xb"` / `create_new`) with strict `node_vocab` alignment (`embedding_artifact.py`), and are `.pt` files strictly bytecode-disassembled (`legacy_checkpoint.py`), NEVER unpickled?
- **Causal & GPU Integrity**: Do temporal probes sort chronologically and truncate strictly at `label_time` (`evaluation.py`), and did any paid GPU run clear the 4-step `docs/V63_PREFLIGHT.md` gate?
- **Lean 4 Proofs**: If math equations changed, does `cd lean && lake build` pass with `0 sorry`, `0 admit`, and standard axioms only?

---

## 5. Fresh Post-Edit Evidence Log Table

```markdown
| Claim / Gate | Exact Command Run (Post-Final-Edit) | Exit Code | Key Observed Output |
| :--- | :--- |---:| :--- |
| Lint & Format | `ruff check . && ruff format --check .` | `0` | `<exact summary>` |
| Typecheck | `mypy event_jepa_cube/ --ignore-missing-imports` | `0` | `<exact summary>` |
| Rust Suite | `cargo test --manifest-path rust/Cargo.toml --locked` | `0` | `<e.g., 22 passed>` |
| Native Pytest | `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short` | `0` | `<exact count>` |
```
