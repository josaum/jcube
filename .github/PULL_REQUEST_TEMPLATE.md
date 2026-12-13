## 1. Summary & Why

<!-- Briefly describe what changed, why it is needed, and any key tradeoffs or explicit non-goals. -->

- **Linked Issue / Milestone / ADR**: <!-- e.g. #42, v0.6.0, docs/adr/0001-..., or N/A -->
- **Change Type**:
  - [ ] `feat` (new capability)
  - [ ] `fix` (bug fix — includes regression test)
  - [ ] `refactor` / `perf` (internal structure or performance)
  - [ ] `docs` / `test` (documentation or test coverage)
  - [ ] `build` / `ci` / `chore` (packaging, CI, tooling)
  - [ ] `BREAKING CHANGE` (document migration path below and in `CHANGELOG.md`)

## 2. Verification Evidence

<!-- Record only commands actually executed AFTER the final edit, with observed outcomes. -->

| Gate | Command | Outcome |
|---|---|---|
| Python lint & format | `ruff check . && ruff format --check .` | <!-- pass / N/A --> |
| Static typing (`.[test]`) | `mypy event_jepa_cube/ --ignore-missing-imports` | <!-- pass / N/A --> |
| Rust format | `cargo fmt --manifest-path rust/Cargo.toml -- --check` | <!-- pass / N/A --> |
| Rust lint | `cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings` | <!-- pass / N/A --> |
| Rust unit tests | `cargo test --manifest-path rust/Cargo.toml --locked` | <!-- pass / N/A --> |
| Native Python tests | `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short` | <!-- pass / N/A --> |
| Lean 4 formal proofs | `cd lean && lake build` *(if `lean/` touched; `0 sorry`)* | <!-- pass / N/A --> |
| Antigravity validator | `python3 .agents/scripts/validate_customizations.py --strict` *(if `.agents/` or `docs/` touched)* | <!-- pass / N/A --> |

## 3. Invariants & Technical Debt

- [ ] All affected invariants (`INV-NNN` in `docs/engineering/INVARIANTS.md` — zero-`torch` default runtime & PEP 562 lazy imports, pure-Rust C ABI without PyO3, Lean `0 sorry`, monotonic EVT tail guard, strict node-ID alignment) are preserved, or explicitly updated via an accepted ADR.
- [ ] Any consciously chosen shortcut is logged in `docs/engineering/TECH_DEBT.md` (`TD-NNN`) with a repayment trigger, repaid debts are closed, and zero bare `TODO`/`FIXME`/`HACK` comments lack `(TD-NNN)` or `(#issue)`.

## 4. Changelog (`[Unreleased]`)

- [ ] Updated `CHANGELOG.md` under `## [Unreleased]` following Keep a Changelog 2.0.0 (`Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, `Security`; prefix breaking changes with `**Breaking:**`), **OR** `N/A` reason: <!-- explain why non-user-facing -->

## 5. Self-Critic Checklist (5-Point Pre-Merge Audit)

- [ ] **Pre-Mortem**: Identified the top concrete failure modes next month and documented mitigations / rollback plan.
- [ ] **Steelman Alternative**: Evaluated the strongest rejected alternative and confirmed the chosen tradeoffs.
- [ ] **Edge & Failure Modes**: Checked empty/null/NaN inputs, Arrow/Rust dtype & schema mismatches, torchless optional-dependency paths, memory/scale bounds, and partial failures.
- [ ] **Invariant & Debt Check**: Confirmed no invariant (`INV-NNN`) was silently weakened and no untracked tech debt (`TD-NNN`) was introduced.
- [ ] **Cognitive Bias Audit**: Checked against confirmation bias (added adversarial tests), sunk cost, anchoring, and over-engineering; all verification commands above were run *after* the final edit.
