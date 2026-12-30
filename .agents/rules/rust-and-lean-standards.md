---
trigger: glob
globs: "**/rust/**/*.rs, **/rust/Cargo.toml, **/lean/**/*.lean, **/lean/lakefile.toml"
description: "Enforce JCube pure-Rust C ABI and Arrow FFI safety, clippy zero-warning discipline, jcube-fit CLI parity, and Lean 4 zero-sorry formal proof verification."
---

# Rust C ABI & Lean 4 Formal Proof Standards (`rust/`, `lean/`)

This rule activates automatically whenever editing Rust crate sources/manifests or Lean 4 formal verification sources/manifests.

## 1. Rust Toolchain, Crate & Packaging Contract (`rust/Cargo.toml`)

- **Always `stable` Rust Toolchain & Quality Gate (`INV-010`, `ADR-0002`):** Always target Rust `stable` (`channel = "stable"` in `rust-toolchain.toml` — NEVER `nightly`, `beta`, or hardcoded point-version pins) with `rustfmt`, lockfile-reproducible tests (`--locked`), and zero-warning release `clippy`.
- **Crate Layout:** `jcube-arrow-ipc` (`libjcube_arrow_ipc`, `crate-type = ["cdylib", "rlib"]`, `edition = "2021"`, MIT) plus standalone CLI binary `rust/src/bin/jcube-fit.rs`.
- **Pure C ABI Only (`INV-003`):** NEVER add `pyo3`, `numpy`, or CUDA crates to `rust/Cargo.toml`. Keep Apache Arrow crates (`arrow-array` with `ffi`, `arrow-buffer`, `arrow-ipc` with `lz4`/`zstd`, `arrow-schema`) lockstep-pinned (`=60.1.0`), and always build, clippy, and test with `--locked`.
- **Intentional Visibility:** Keep internal modules private unless needed (e.g., `mod graph; mod learning;` with curated `pub use` re-exports in `rust/src/lib.rs`).

## 2. C-ABI & Arrow FFI Safety Rules (`rust/src/*.rs`)

Every `extern "C"` function across `lib.rs`, `c_data.rs`, `graph.rs`, `edges.rs`, `learning.rs`, `ontology.rs`, `tail_analytics.rs`, and `tail_flow.rs` MUST obey all six safety invariants:

1. **Explicit `# Safety` Documentation:** Every `pub unsafe extern "C"` function MUST include a `# Safety` doc section specifying pointer validity, alignment, ownership, and lifetime preconditions.
2. **Pointer & Length Validation:** Reject null pointers and slice lengths exceeding `isize::MAX as usize` before constructing slices via `std::slice::from_raw_parts` or `from_raw_parts_mut`.
3. **Strict Panic Containment:** Unwinding across an `extern "C"` boundary is Undefined Behavior. Wrap FFI execution in `std::panic::catch_unwind(AssertUnwindSafe(...))` (using `graph::ffi_result` or explicit error return such as `IpcBuffer::err` / `-1`).
4. **Deterministic Memory Ownership:** Return Rust-allocated byte buffers strictly via `#[repr(C)] IpcBuffer`, freed solely by `jcube_ipc_free_buffer`, or write into caller-owned buffers with explicit capacity validation.
5. **Zero-Copy Arrow C Data Interface (`c_data.rs`):** Transfer `FFI_ArrowArray` ownership safely via `std::ptr::replace(array_ptr, FFI_ArrowArray::empty())`, check `ffi_array.is_released()`, and borrow `&FFI_ArrowSchema` without double-freeing.
6. **Numerical, Memory & Identity Guards (`INV-013`, `INV-014`):** Explicitly reject non-finite floats (`NaN`/`Inf`), null/empty/duplicate external node keys, malformed Arrow schemas, or batch element counts exceeding `32_000_000` (`learning.rs`) instead of propagating corrupt outputs.

Any breaking change to `#[repr(C)]` layouts or exported `extern "C"` signatures MUST bump `jcube_graph_abi_version()` (currently `1`), update Python `ctypes` bindings (`arrow_ipc.py`, `native_graph.py`, `native_learning.py`) in lockstep, and record a MADR 4.0.0 ADR in `docs/adr/`.

## 3. Standalone `jcube-fit` CLI Contract (`rust/src/bin/jcube-fit.rs`)

- Keep `jcube-fit` 100% zero-Python (`jcube-fit EDGES.arrow EMBEDDINGS.arrow [DIM [EPOCHS [SEED]]]`), deterministic for identical `(edges, dim, epochs, seed)`, and output-equivalent to Python `jc.train_graph(...)` (verified by `tests/test_native_learning.py`).
- Enforce `.arrow`, `.ipc`, or `.feather` output suffixes, open outputs with `OpenOptions::new().create_new(true)` (never silently overwriting an existing file), call `sync_all()`, and emit the structured `jcube.training` JSON receipt to stdout.

## 4. Mandatory Rust Verification Commands

Run all four checks after any Rust modification and report exact exit codes:

```bash
cargo fmt --manifest-path rust/Cargo.toml -- --check
cargo test --manifest-path rust/Cargo.toml --locked
cargo build --release --manifest-path rust/Cargo.toml --locked
cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings
```

Then verify Python/Rust FFI parity via `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short`.

## 5. Lean 4 Formal Verification Standards (`lean/`)

- **Pinned Toolchain:** `leanprover/lean4:v4.36.0` (`lean/lean-toolchain`) with Mathlib `rev = "v4.36.0"` (`lean/lakefile.toml`, package `tailflow-proofs`, default target `TailFlow`).
- **Zero-Sorry & Axiom Purity (`INV-001`):**
  - Strictly **zero `sorry`**, **zero `admit`**, and **zero custom axioms** across all files under `lean/`.
  - Only standard Lean axioms `[propext, Classical.choice, Quot.sound]` are allowed.
  - All `39` constructive zero-axiom theorems (`ZERO_AXIOM_THEOREMS` in `scripts/audit_lean_proofs.py`, including `causal_fold_zero_lookahead`, `greedy_prefix_preserved`, `measure_category_laws_zero_axiom`, `jsonld_api_laws_zero_axiom`, `alignment_laws_zero_axiom`, `rolling_evt_laws_zero_axiom`, `graph_discovery_laws_zero_axiom`, `end_to_end_causal_stream_zero_lookahead`, and `jcube_end_to_end_constructive_contract_zero_axiom`) MUST remain constructive with **zero axioms**.
- **Theorem-to-Code Synchronization:** Keep `lean/TailFlow/Theorems.lean` re-exporting all 13 verified modules (`Calculus`, `MarginalPIT`, `Bijections`, `RegularVariation`, `TemporalMemory`, `LatentDistillation`, `Platonic`, `MeasureAlgebra`, `JsonLd`, `Alignment`, `RollingEVT`, `GraphDiscovery`, `EndToEnd`) and update `docs/formal-verification.md` + `scripts/audit_lean_proofs.py` whenever theorem names or corresponding Python/Rust math changes.
- **Verification Discipline:** Run `cd lean && lake build && cd .. && python3 scripts/audit_lean_proofs.py` locally whenever mathematical definitions or proofs change (must exit `0` with zero `sorry`/`admit`). GitHub CI runs the same build + live `#print axioms` audit automatically via `.github/workflows/lean.yml` whenever `lean/` changes (`TD-005`); if `lean`/`lake` is not installed locally, explicitly report that Lean verification was not executed locally.
- Coordinate breaking ABI or theorem-contract changes via `/adr-and-evolution` (`docs/adr/`) and `docs/engineering/INVARIANTS.md`.
