# RFC / Google Design Doc Template (JCube)

Use this template for any Cynefin *Complicated* architectural proposal, cross-layer Python/Rust/Arrow/Lean interface change, or significant refactor in `josaum/jcube`.

## Normative Language Legend (IETF RFC 2119)

The key words `MUST`, `MUST NOT`, `REQUIRED`, `SHALL`, `SHALL NOT`, `SHOULD`, `SHOULD NOT`, `RECOMMENDED`, `MAY`, and `OPTIONAL` in this document are to be interpreted as described in IETF RFC 2119:

- `MUST` / `MUST NOT`: Absolute requirement or prohibition; violation fails review/CI.
- `SHOULD` / `SHOULD NOT`: Strong default; deviations require documented justification and explicit trade-off sign-off.
- `MAY`: Truly optional behavior; implementations MUST interoperate regardless of choice.

---

## Copy-Paste RFC Template

```markdown
# RFC-NNNN: <Concise, Actionable Title>

- **Author / DRI**: <Name / Handle>
- **Date**: YYYY-MM-DD
- **Status**: Draft | In Review | Approved | Implemented | Superseded
- **Cynefin Domain**: Complicated (or Mixed — list sub-problem domains)
- **Related Records**: `INV-NNN`, `TD-NNN`, `HYP-NNN`, `ADR-NNNN` (list or `None`)

---

## 1. Context & Scope (SCQA)

- **Situation**: <Uncontested baseline facts grounded in current repo files, benchmarks, or invariants.>
- **Complication**: <Exact gap, bottleneck, bug class, or constraint forcing a change now.>
- **Question**: <One sharp engineering question this RFC answers.>
- **Answer (Summary)**: <2–4 sentence executive summary of the proposed design.>

## 2. Goals

1. The design `MUST` <verifiable functional or mathematical goal>.
2. The design `MUST` <verifiable performance, memory, or operational goal>.
3. The design `SHOULD` <secondary quality attribute>.

## 3. Explicit Non-Goals (Mandatory)

State explicitly what this RFC will **NOT** solve so scope stays bounded:

1. This RFC does **NOT** <out-of-scope feature, backend, or refactor>.
2. This RFC does **NOT** <untouched module or deferred optimization>.
3. This RFC does **NOT** relax any invariant in `docs/engineering/INVARIANTS.md` unless paired with an ADR.

## 4. Proposed Design

### 4.1 Architecture & Dataflow
<Concise textual or ASCII diagram showing boundaries across Python (`event_jepa_cube/`), Rust C ABI (`rust/src/`), Arrow IPC/C Data, DuckDB/Mycelia, or Lean 4 (`lean/TailFlow/`).>

### 4.2 Public Interfaces & Schemas
- **Python API / Exports**: <Exact signatures, types (`mypy` strict), eager vs PEP 562 lazy export in `event_jepa_cube/__init__.py`.>
- **Arrow Schema / Wire Format**: <Exact column names, types, nullability, version tags (e.g., `external-sha256-v1`).>
- **Rust C ABI (`jcube-arrow-ipc`)**: <Any `#[no_mangle] pub extern "C"` symbols, `catch_unwind` error contract, memory ownership / free function.>
- **Lean 4 Proofs (if mathematical)**: <Affected theorems in `lean/TailFlow/*.lean`; `0 sorry`, `0 admit`, standard axioms only.>

### 4.3 Edge Cases & Failure Handling
- Empty / null / NaN / infinite inputs: <Exact error type or guard behavior.>
- Small-sample / negative-xi EVT or degenerate graph inputs: <Explicit guard matching `tail_analytics.py` / `ontology.py`.>
- Missing native library (`JCUBE_REQUIRE_NATIVE=1` vs fallback): <Fail-loud vs explicit fallback semantics.>

## 5. Alternatives Considered (Mandatory Steelman Analysis)

| Option | Steelman Case (Strongest Argument For) | Key Downsides / Risks | Why Rejected / Deferred | Revisit Trigger |
| :--- | :--- | :--- | :--- | :--- |
| **Option A (Status Quo)** | Zero code churn, zero migration risk, known behavior. | <Concrete cost of doing nothing.> | Fails Complication in §1. | If Complication disappears. |
| **Option B (<Alt 1>)** | <Honest best case for competing architecture.> | <Concrete technical/invariant cost.> | <Factual reason rejected.> | <Specific condition to reconsider.> |
| **Option C (<Alt 2>)** | <Honest best case for second alternative.> | <Concrete technical/invariant cost.> | <Factual reason rejected.> | <Specific condition to reconsider.> |

## 6. Cross-Cutting Concerns

- **Invariant Audit (`docs/engineering/INVARIANTS.md`)**:
  - Zero-`torch` default runtime & PEP 562 lazy exports: `<Unaffected | Verified by ...>`
  - Pure-Rust C ABI (zero PyO3/NumPy ABI coupling): `<Unaffected | Verified by ...>`
  - Lean 4 formal proof parity (`cd lean && lake build`): `<Unaffected | Required updates>`
  - Artifact safety (Arrow IPC, exclusive write, zero `.pt` unpickling): `<Unaffected | Verified by ...>`
  - Causal zero-lookahead / EVT bounds / Flight-first Mycelia: `<Unaffected | Verified by ...>`
- **Performance & Resource Budget**: <Expected latency, memory, wheel size, or GPU cost; note `docs/V63_PREFLIGHT.md` gate if GPU involved.>
- **Security & Trust Boundaries**: <Input validation, SQL/UC identifier quoting, serialization safety.>
- **Technical Debt Impact (`docs/engineering/TECH_DEBT.md`)**: <New `TD-NNN` items created or existing `TD-NNN` retired.>
- **Testing & Verification Plan**: <Exact unit, PBT (`hypothesis`/`proptest`), Rust, native (`JCUBE_REQUIRE_NATIVE=1`), and Lean commands.>
- **Migration, Deprecation & Rollback Plan**: <Expand-and-Contract steps if breaking; concrete rollback procedure if deployment/release regresses.>

## 7. Open Questions

| # | Question | Blocking? | Resolution Strategy / Owner |
| :--- | :--- | :--- | :--- |
| 1 | <Unresolved technical question> | Yes / No | <Timeboxed spike `HYP-NNN` or review input> |

## 8. Pre-Approval Sign-Off Checklist

- [ ] Gary Klein 7-step Pre-Mortem completed (via `/self-critic-and-debt` or `.agents/agents/self-critic.md`).
- [ ] All `MUST` / `MUST NOT` constraints map to concrete automated checks or tests.
- [ ] If accepted and hard-to-reverse, immutable MADR 4.0.0 ADR drafted under `docs/adr/NNNN-<slug>.md`.
```

---

## JCube-Specific Review Triggers

Before marking an RFC `Approved`, double-check these frequent JCube traps:

1. **Lazy vs. Eager Export Split**: Remember `event_jepa_cube/hyper_tail_flow.py` is the zero-`torch` native runtime (eager), whereas `event_jepa_cube/reference_hyper_tail_flow.py` and `tail_flow.py` are PyTorch reference modules (strictly lazy via PEP 562 `__getattr__`).
2. **Completion vs. Forecasting**: Follow `docs/v7-design.md` — if an algorithm inspects non-causal context, explicitly declare it as masked completion in §2 and list causal forecasting under §3 Explicit Non-Goals.
3. **GPU Cost Gate**: Any RFC touching Modal/GPU pipelines `MUST` include the 4-step pre-flight sequence from `docs/V63_PREFLIGHT.md` in §6 Testing & Verification Plan.
