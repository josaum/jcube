# Rust training setup kernels

Implemented 2026-11-14 after the identity/cache/pilot baseline commit `19e0309`.
This is a performance change, not a change to the learning objective or a new
claim of hospital-model quality.

## Profile before implementation

A CPU profile on the first one million rows of the hospital export, filtered
for GHO-BRADESCO, constructed a 65,536 × 64 codebook and graph partitions.
It retained 999,397 edges and 587,435 nodes. Four Torch threads were used.
With feature encoding excluded, profiled setup took 11.70 seconds and recorded
35.55 million Python calls. The deterministic `lcg_normal` loop accounted for
7.96 profiled seconds; stable external-ID hashing accounted for 0.83 seconds.
The profiler's overhead means these numbers identify targets, not speedups.

## Implemented native boundary

`rust/src/graph.rs` extends the existing `jcube-arrow-ipc` crate's C ABI:

- `jcube_graph_lcg_samples`: the same wrapping-u32 LCG, Box-Muller transform,
  float32 rounding, and signed-dyadic uniform stream as the Python reference.
  Rayon operates on disjoint fixed chunks. Affine LCG jump-ahead computes each
  chunk's exact starting stream position, so worker scheduling cannot reorder
  random draws. No Torch RNG is consumed.
- `jcube_graph_identity_keys`: the existing `external-sha256-v1` digest in input
  row order, with native duplicate/collision validation. Both Arrow UTF-8 and
  large UTF-8 columns, sliced arrays and multiple batches are supported.
- Additive graph ABI version 1 leaves the IPC storage ABI intact. Panics are
  contained at the new ABI entrypoints; validation errors cross as owned error
  buffers. Input pointer/length guards and explicit empty-buffer handling follow
  Rust's slice safety requirements. See
  https://doc.rust-lang.org/std/slice/fn.from_raw_parts.html .

The Python bridge uses private immutable Arrow IPC inputs, keeps them alive for
synchronous calls, copies native output into Python-owned bytes, and frees the
Rust allocation. Torch receives a writable owned array copy. This is not a
zero-copy end-to-end claim: the benchmark includes packing, copies, output
conversion and duplicate validation. There is no PyO3 or NumPy C ABI dependency.

No generic parser implementation was forked. These are JCUBE numerical/setup
kernels; generic ingestion continues to use the existing parser providers.
CSR construction, node sampling and all forward/backward computations remain
unchanged. Rayon provides safe non-overlapping mutable chunks:
https://docs.rs/rayon/latest/rayon/slice/trait.ParallelSliceMut.html .

## Build and select

Use the repository's pinned stable **Rust 1.98.1** and checked-in Cargo lockfile:

```bash
cargo test --manifest-path rust/Cargo.toml --locked
cargo build --release --manifest-path rust/Cargo.toml --locked
```

The existing library loader discovers `rust/target/release/libjcube_arrow_ipc.*`.
For a staged Linux library, set `JCUBE_RUST_LIB_PATH` to its absolute path.
A pre-kernel IPC library or missing library keeps the Python reference path.
`JCUBE_NO_RUST=1` explicitly selects that reference path. No build is started
on import unless the existing explicit `JCUBE_AUTO_BUILD_RUST` opt-in is set.

Set `"require_native_graph": true` in a V7 config to refuse silent fallback.
`native_graph.backend_info()` records engine, graph ABI and the actual shared
library SHA256. Benchmark receipts pin this identity and the binding source;
changing native build/backend invalidates a resume contract. Keep historical
run artifacts and their native library, or start a new experiment.

Set `RAYON_NUM_THREADS` before the library's first call to bound CPU use. CI
installs the pinned toolchain and uses locked builds in both core and Torch
jobs, requiring the native tests to execute. Torch-dependent tests skip cleanly
when only the core dependencies are installed.

The LAN launcher accepts a prebuilt **Linux** library with `--native-lib FILE`.
It stages the file under `native/<SHA256>/libjcube_arrow_ipc.so`, verifies that
the loaded graph backend reports that exact binary, sets four Rayon workers
unless explicitly overridden, and enables `require_native_graph` for V7.
The content-addressed path keeps a different build from replacing an active
run's library. A macOS dylib is rejected before submission. This option does
not install a compiler on the lab host or build anything during training.

```bash
./scripts/send_lan_gpu_job.sh --target r770 --stage smoke \
  --native-lib /absolute/path/to/linux/libjcube_arrow_ipc.so \
  --config '{"pipeline":"v7","benchmark":true,"epochs":2}'
```

Use `--dry-run` to inspect the manifest and expected binary hash. The normal
queue and GPU preflights still apply; this flag does not change admission.

## Differential verification

Tests compare raw float32 bits, not just approximate distributions, across
empty/odd lengths, chunk boundaries, wrapped/negative seeds and the full
4,194,304-value hospital codebook. External identity tests include Unicode,
embedded NULs, chunking, offsets, duplicates and invalid types. Ownership tests
keep returned arrays alive through subsequent native allocations.

The actual CPU V7 initialization, Torch RNG state, identity tensors, training
result and model parameters are compared against the forced Python reference.
A lab CUDA comparison allows the existing GPU floating-point tolerance while
requiring identical initial parameter bytes. The standalone benchmark verifies
output hashes for every timed pair.

## Mac benchmark

Three alternating-order trials, four Torch/Rayon threads, release build,
macOS ARM64. Setup imports/library startup were warmed; feature encoding was
excluded. Setup uses the first one million rows of the hospital export.
This is a CPU setup measurement, not total GPU training time.

| Operation | Python median | Rust median | Speedup |
| --- | ---: | ---: | ---: |
| Normal initialization, 4,194,304 values | 1.87326 s | 0.01596 s | 117.37× |
| Uniform initialization, 4,194,304 values | 1.24224 s | 0.00477 s | 260.31× |
| Stable IDs, 500,000 values | 0.37378 s | 0.05861 s | 6.38× |
| Warm benchmark setup, one-million-row slice | 4.02519 s | 1.56797 s | 2.57× |

All paired output SHA256s matched. These medians include the native boundary's
Arrow conversions. No speedup is inferred for model forward/backward, feature
encoding or a full hospital training run.

Reproduce with:

```bash
PYTHONPATH=. .venv/bin/python scripts/benchmark_native_graph.py \
  --hospital-parquet data/jcube_graph_v6_gho_bradesco.parquet \
  --threads 4 --repeats 3 --output /tmp/jcube-native-benchmark.json
```

## Linux / L4 lab verification

Built and tested on `r770-proxmox` using pinned Rust 1.98.1 and the locked
crate graph. The existing PyTorch image lacked a C compiler and pytest, so
the first build attempt and first verification attempt stopped before the
tests. Build tools were installed only in a disposable init container; pytest
was pinned in the isolated run directory. Neither the host toolchain nor the
shared training dependency directory was changed.

The completed CUDA validation job was
`jcube-rust-verify-20261114-032418-r3`. All **64** native differential checks
passed, including the full float32 codebook comparison against Python/libm.
On an actual NVIDIA L4 with Torch **2.7.1+cu128**, the 64-node/128-edge fixture
completed two epochs with **identical initialization and final parameters**.
Maximum parameter difference was `0.0`; both final losses were
`2.248251438140869`. This fixture establishes execution parity, not hospital
quality or training throughput.

The final three-repeat benchmark ran as the CPU-only job
`jcube-rust-verify-20261114-032418-bench` on the same L4 host, capped at four
CPUs. It used the same 4,194,304 samples, 500,000 IDs and first one-million-row
hospital slice as the Mac measurements. All six output hashes for each
operation were identical. The GPU was not used for these setup measurements.

| Operation | Python median | Rust median | Speedup |
| --- | ---: | ---: | ---: |
| Normal initialization, 4,194,304 values | 2.65017 s | 0.06122 s | 43.29× |
| Uniform initialization, 4,194,304 values | 1.03604 s | 0.03972 s | 26.08× |
| Stable IDs, 500,000 values | 0.30325 s | 0.05385 s | 5.63× |
| Warm benchmark setup, one-million-row slice | 3.65625 s | 1.26600 s | 2.89× |

The tested Linux library SHA256 is
`bcfc578834fd8f37990306b2a65dc1a88a922adbf83edf35684b2a7f3d4461b8`.
Both successful jobs exited zero. These bounded direct Kubernetes validation
jobs did not change the unavailable Kueue controller or its configuration.

Local verification also passed **552 Python tests**, all **8 Rust tests**,
Clippy with warnings denied, repository-wide Ruff/format checks and Mypy for
all 36 included source files. An import-blocked Torch check exercised
the core-only test path: 72 passed and 7 skipped. This was an import-isolation
check in the existing environment, not a clean installation test.

Portable raw samples, binary identities, CUDA parity and source hashes are in
[benchmarks/rust-setup-2026-11-14.json](benchmarks/rust-setup-2026-11-14.json).
Full job manifests, logs, the Linux binary and baseline profile are retained
under `/Users/josaum/Documents/Codex/2026-11-13/assess-the-project-and-make-sure/rust-efficiency/`.
