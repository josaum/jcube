---
status: accepted
date: 2026-12-16
deciders:
  - Dionisio Chiuratto Agourakis (@josaum)
consulted: []
informed: []
---

# ADR-0002: Always Target Stable Rust (`channel = "stable"`) as a Hard Invariant

## Context and Problem Statement

`jcube-arrow-ipc` previously pinned an explicit point-release Rust toolchain (`channel = "1.98.1"`) in `rust-toolchain.toml`, `.github/workflows/ci.yml`, and `.github/workflows/wheels.yml`. In practice, hardcoding a single point version caused two recurring failures:

1. **Runner Friction & Missing Components:** GitHub Actions runners (`ubuntu-24.04-arm`, `ubuntu-latest`, `macos-15`, `windows-latest`) preinstall the current `stable` Rust toolchain; forcing a legacy point pin triggered extra downloads and broke `ubuntu-24.04-arm` when `rustup target add` pulled `1.98.1-aarch64-unknown-linux-gnu` without `cargo`.
2. **Stale Compiler Drift:** Hardcoded point versions silently fall behind current stable Rust security fixes, optimizer improvements, and updated `clippy`/`rustfmt` diagnostics while adding maintenance churn on every Rust 6-week release cycle.

Meanwhile, `jcube-arrow-ipc` must **never** depend on `nightly` or `beta` compiler features so downstream consumers (`atlas-brain`, PyPI/GitHub source builds, and Databricks hosts) always compile cleanly on standard stable Rust with `--locked`.

## Decision Drivers

- **Always stable Rust (Zero nightly / zero beta / zero stale pins):** Every developer machine and CI runner builds with official `stable` Rust.
- **Reproducible dependency graph:** Continue pinning all crates via `rust/Cargo.lock` (`--locked`) and lockstep Apache Arrow crates (`=58.3.0`).
- **Mechanical enforcement (`INV-010`):** Prevent accidental regressions to `nightly`, `beta`, or hardcoded point-version strings via `.agents/scripts/validate_customizations.py --strict` and Tier-5 E2E tests.
- **Nygard immutability:** Record the evolution of `INV-010` via this new MADR 4.0.0 ADR without rewriting accepted [`ADR-0001`](0001-ecosystem-integration-jcube-atlas-leio-leanbc.md).

## Considered Options

1. **Option 1 — Keep a hardcoded point version (`1.98.1`) and bump manually every 6 weeks:** Prevents sudden clippy drift but repeatedly breaks runners, causes download overhead, and creates stale-pin drift across workflows and docs.
2. **Option 2 — Allow `nightly` or `beta` channels for SIMD/experimental features:** Violates downstream build portability and stability guarantees.
3. **Option 3 — Always track `channel = "stable"` as a hard invariant (`INV-010`), paired with `--locked` dependency pinning (Chosen).**

## Decision Outcome

Chosen option: **Option 3 — Always track `channel = "stable"` as a hard invariant (`INV-010`)**.

- [`rust-toolchain.toml`](../../rust-toolchain.toml) MUST declare `channel = "stable"` with `components = ["rustfmt", "clippy"]`.
- Every GitHub Actions workflow ([`.github/workflows/ci.yml`](../../.github/workflows/ci.yml), [`.github/workflows/wheels.yml`](../../.github/workflows/wheels.yml)) MUST install/target `stable` (never `nightly`, `beta`, or a hardcoded numeric Rust version).
- Dependency reproducibility remains strictly enforced via `rust/Cargo.lock` (`--locked`).

### Consequences

- **Good:** Eliminates runner toolchain mismatches (including `ubuntu-24.04-arm`), keeps `jcube-arrow-ipc` continuously verified against current stable Rust and `clippy -D warnings`, and guarantees zero reliance on unstable/nightly features.
- **Bad:** New stable Rust releases (every 6 weeks) may introduce new `clippy` lints that require small mechanical cleanups to keep `-D warnings` green.
- **Neutral:** Historical benchmark receipts (`docs/benchmarks/*.json`) retain the exact `rustc` point version observed when those runs executed.

### Confirmation

- Enforced mechanically at **Tier 4** by `.agents/scripts/validate_customizations.py --strict` (`validate_rust_stable_invariant`: asserts `rust-toolchain.toml` `channel == "stable"` and rejects non-`stable` `rustup toolchain install` invocations in `.github/workflows/*.yml`) and at **Tier 3** by `tests/e2e_antigravity/test_tier5_adversarial.py`.

## Pros and Cons of the Options

- **Option 1 (Point version pin):** Deterministic `clippy` lint set, but fails on preinstalled `stable` runners, adds CI download overhead, and drifts stale across docs/workflows.
- **Option 2 (`nightly`/`beta`):** Unacceptable breakage risk for downstream Rust/Python consumers.
- **Option 3 (`channel = "stable"` + `--locked`):** Portable, always up to date, zero unstable features, mechanically enforced.

## More Information

- Updates [`INV-010`](../engineering/INVARIANTS.md) and supersedes the pinned-`1.98.1` Rust toolchain guidance noted in [`ADR-0001`](0001-ecosystem-integration-jcube-atlas-leio-leanbc.md) (which remains immutable per Nygard's rule).
