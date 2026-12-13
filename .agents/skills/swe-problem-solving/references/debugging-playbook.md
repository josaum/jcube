# Scientific Debugging, Bisect & Execution Playbook (JCube)

Copy-paste worksheets, `git bisect` recipes, Delta Debugging (`ddmin`) steps, and Inversion / Steelmanning / Walking Skeleton checklists tailored to `josaum/jcube`.

---

## 1. Scientific Debugging Worksheet

```markdown
### Bug Isolation Log: <Short Bug Title>

- **Observed Symptom**: <Exact traceback, wrong numerical output, or invariant failure>
- **Commit / Env**: `<git rev-parse --short HEAD>`, Python `<ver>`, Rust `1.98.1`, `JCUBE_REQUIRE_NATIVE=1`
- **Minimal Reproducible Example (MRE)**:
  - Command: `<exact single-line command with pinned seed>`
  - Baseline Result: `<exact failing exit code / assertion error>`

| # | Falsifiable Hypothesis | Predicted Signal if True | Single-Variable Probe | Observed Output | Verdict |
|---:|---|---|---|---|---|
| 1 | <e.g., Native Rust `tail_profile_native` diverges from Python fallback on `xi < 0`> | Running with `JCUBE_NO_RUST=1` (pure-Python fallback) passes while `JCUBE_REQUIRE_NATIVE=1` (native Rust) fails | Compare `JCUBE_NO_RUST=1` against `JCUBE_REQUIRE_NATIVE=1` on identical input | <actual output> | Confirmed / Falsified |
| 2 | <Next narrowed hypothesis> | <Expected signal> | <Single probe> | <actual output> | Confirmed / Falsified |

- **Confirmed Root Cause**: `<exact file:line and causal mechanism>`
- **Minimal Fix Summary**: `<what changed and why it eliminates the root cause>`
- **Permanent Regression Test**: `<tests/test_<mod>.py::test_<name> or rust/src/<mod>.rs>`
```

---

## 2. Automated `git bisect` Runbook (JCube Python & Rust)

Use `git bisect` to isolate regression commits in $O(\log N)$ steps instead of reading diffs linearly.

### 2.1 Python Test Bisect (With Native Rust Guard)
```bash
git bisect start
git bisect bad HEAD
git bisect good <known-good-tag-or-sha>

# Automated bisect script (exits 125 if intermediate commit fails to build Rust)
git bisect run bash -c '
  cargo build --release --manifest-path rust/Cargo.toml --locked || exit 125
  JCUBE_REQUIRE_NATIVE=1 pytest tests/test_<module>.py -k "<test_name>" -q
'

# Mandatory cleanup once culprit commit is printed:
git bisect reset
```

### 2.2 Pure-Rust Kernel Bisect
```bash
git bisect start HEAD <known-good-sha>
git bisect run bash -c '
  cargo test --manifest-path rust/Cargo.toml --locked <test_name> -- --exact || {
    rc=$?
    cargo check --manifest-path rust/Cargo.toml --tests --locked >/dev/null 2>&1 || exit 125
    exit $rc
  }
'
git bisect reset
```

### 2.3 Bisect Hygiene Rules
- **Exit `125`** tells `git bisect` to skip an unbuildable commit without falsely marking it `bad`.
- Always confirm your test script returns **non-zero on `bad`** and **zero on `good`** before launching `git bisect run`.
- Never leave a repository in detached-HEAD bisect state: always finish with `git bisect reset`.

---

## 3. Delta Debugging (`ddmin`) for Input Minimization

When a large Arrow table, edge list, DuckDB query, or ontology TBox triggers a crash or wrong metric, shrink the input systematically:

1. **Wrap the failure predicate** `test(subset) -> bool` returning `True` iff the exact target failure reproduces (same exception/invariant violation, not an unrelated error).
2. **Start with granularity $n = 2$**: split the failing input $X$ into $n$ roughly equal chunks $\Delta_1, \dots, \Delta_n$.
3. **Test chunks first**: If any single chunk $\Delta_i$ reproduces the failure, set $X \leftarrow \Delta_i$, reset $n = 2$, and repeat.
4. **Test complements next**: If any complement $X \setminus \Delta_i$ reproduces the failure, set $X \leftarrow X \setminus \Delta_i$, set $n \leftarrow \max(n - 1, 2)$, and repeat.
5. **Increase granularity**: If neither shrinks $X$ and $n < |X|$, double $n \leftarrow \min(2n, |X|)$ and repeat; otherwise stop — $X$ is 1-minimal.
6. **Promote the 1-minimal input** directly into a deterministic unit test fixture (or Hypothesis `@example(...)`).

### JCube-Specific Bisection Boundaries
- **Native vs. Python**: Compare `JCUBE_REQUIRE_NATIVE=1` (fail-loud native Rust guard) against `JCUBE_NO_RUST=1` (disables `libjcube_arrow_ipc` to select the pure-Python fallback) on identical Arrow IPC bytes.
- **Serialization vs. Compute**: Dump the Arrow IPC buffer before FFI, inspect schema/nulls with `pyarrow`, and run `jcube-fit` directly on the `.arrow` file to decouple Python marshaling from Rust math.
- **Synthetic Fixture vs. Scale**: If small fixtures pass but production graphs fail (as in `docs/v7-design.md` Attempt 1: 10-node `0.8314` vs 20,550-node `0.0204`), bisect graph size ($N \in \{10, 100, 1000, 10000\}$) and degree/temporal skew separately.

---

## 4. Inversion & Steelmanning Quick Prompts

### Inversion (Ask Before Coding)
1. *"What input shape (empty table, all nulls, 4 exceedances, `xi < 0`, duplicate parent keys) will silently produce wrong numbers instead of raising an error?"*
2. *"Could this change accidentally trigger `import torch` at package import time (`event_jepa_cube/__init__.py`)?"*
3. *"Could a panic inside `rust/src/` unwind across an `extern "C"` boundary or leak an `IpcBuffer`?"*
4. *"Could a post-outcome timestamp leak into a temporal probe feature (`evaluation.py`)?"*
5. *"How would a regression here hide from our current test suite?"*

### Steelmanning (Ask Before Locking a Fix or Design)
1. Write the strongest 3-sentence argument **for** the best alternative approach (without caricature).
2. Identify the single concrete criterion on which your chosen approach beats the steelmanned alternative.
3. State what new evidence would make you switch to the alternative.

---

## 5. Walking Skeleton / Tracer Bullet Checklist (JCube)

Before expanding a new cross-layer feature across multiple files, verify your first vertical slice satisfies all 6 gates:

- [ ] **Real Interfaces**: Uses final Arrow schema, public Python type annotations (`mypy`-clean), and `extern "C"` + `catch_unwind` Rust boundary (no fake stubs).
- [ ] **Zero-`torch` Clean**: Imports cleanly in a torchless `.[test]` environment.
- [ ] **Builds End-to-End**: `cargo build --release --manifest-path rust/Cargo.toml --locked` succeeds with zero warnings.
- [ ] **Single Green Vertical Test**: One deterministic test runs end-to-end under `JCUBE_REQUIRE_NATIVE=1 pytest`.
- [ ] **Production Code Quality**: Passes `ruff check .`, `ruff format --check .`, and `cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings`.
- [ ] **Clearly Distinguished from Throwaway Spike**: If the slice is purely exploratory and skips these gates, move it out of production modules and track it under `/hypothesis-and-discovery`.
