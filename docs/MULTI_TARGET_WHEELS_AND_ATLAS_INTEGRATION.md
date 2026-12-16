# Multi-Target Wheels, Tail Regime Guards & Atlas Integration (`v0.4.1`–`v0.7.2`)

> **Navigation:** [Docs Hub](README.md) · [Ontology & Rust Kernels](ontology-and-rust-kernels.md) · [Database Connectors](database-connectors.md) · [Databricks Integration](databricks.md)

## 1. Multi-Target Python Wheels

`event-jepa-cube` ships precompiled `py3-none-<platform>` wheels carrying all **63 Python modules**, all **13 optional-dependency extras** (with `[all]` covering every optional group), and the compiled Rust C ABI shared library (`libjcube_arrow_ipc.{so,dylib}` / `jcube_arrow_ipc.dll`, ABI v1, `rust-graph-v1`).

| Target | Wheel Tag | Bundled Native Library |
| --- | --- | --- |
| macOS Apple Silicon | `py3-none-macosx_11_0_arm64` | `libjcube_arrow_ipc.dylib` (Mach-O arm64) |
| macOS Intel | `py3-none-macosx_10_12_x86_64` | `libjcube_arrow_ipc.dylib` (Mach-O x86_64) |
| Linux x86_64 | `py3-none-manylinux_2_17_x86_64` | `libjcube_arrow_ipc.so` (ELF x86_64, glibc 2.17) |
| Linux ARM64 | `py3-none-manylinux_2_17_aarch64` | `libjcube_arrow_ipc.so` (ELF aarch64, glibc 2.17) |
| Windows x64 | `py3-none-win_amd64` | `jcube_arrow_ipc.dll` (PE32+ x86_64) |
| Pure-Python fallback | `py3-none-any` | None (pure PyArrow fallback) |

### Building Locally & in CI
- **Local multi-target build** (requires `rustup` targets + `cargo-zigbuild` and `zig` or `pip install ziglang` for glibc-2.17 Linux / Windows cross-compilation):
  ```bash
  python3 scripts/build_wheels.py                         # all 5 native targets + py3-none-any + sdist
  python3 scripts/build_wheels.py --targets host          # host platform only (uses zigbuild on Linux)
  python3 scripts/build_wheels.py --verify-only dist/*    # pure-Python ELF/Mach-O/PE ABI & INV-011 audit
  ```
- **CI workflow**: [`.github/workflows/wheels.yml`](../.github/workflows/wheels.yml) builds all 5 native targets (`macos-15` for `arm64`/`x86_64`, `ubuntu-latest` + `ubuntu-24.04-arm` via `cargo-zigbuild` glibc 2.17, `windows-latest`), verifies Linux wheels inside CentOS 7 (`quay.io/pypa/manylinux2014_{x86_64,aarch64}`) containers via `ctypes.CDLL`, runs zero-`torch` runtime smoke tests (`--smoke-wheel`), generates `SHA256SUMS.txt`, and publishes GitHub Releases automatically on `v*` tag pushes.

---

## 2. Tail Regime Classification Guards (`event_jepa_cube/tail_analytics.py`)

`tail_profile()` enforces two statistical guards before emitting a tail regime label:

1. **Minimum tail-sample guard** (`min_tail_exceedances: int = 20`): If fewer than `min_tail_exceedances` positive observations exceed the GPD threshold (e.g., 5 points above p95 on `n = 86` rows), `tail_profile()` returns `regime = "insufficient_tail_sample"` rather than fitting an unreliable tail regime.
2. **Hill / GPD shape reconciliation**:
   - `gpd_fit.xi < 0.0` (bounded upper tail, finite variance) never emits `"extremistan_infinite_variance"` or `"extremistan_infinite_mean"`; it returns `"bounded_concentrated_tail"` or `"mediocristan_thin_tail"`.
   - `"extremistan_infinite_mean"` requires `hill_95.alpha <= 1.0` **and** `gpd_fit.xi >= 1.0`.
   - `"extremistan_infinite_variance"` requires `hill_95.alpha <= 2.0` **and** `gpd_fit.xi >= 0.5`.

---

## 3. Zero-Torch Native `HyperTailFlow` & Preserved PyTorch Reference

Since `v0.6.0`, `event_jepa_cube.hyper_tail_flow.HyperTailFlow` is an eager zero-`torch` CPU wrapper backed by pure-Rust Student-$t$ scoring (`CalibratedTailFlow`) and pickle-free native checkpoints (`INV-002`). The historical PyTorch Perceiver LoRA hypernetwork (`meta_fit()` / `compile_table(..., adapt_steps=0)` / `predict_arrow()`) is preserved byte-for-byte behind lazy PEP 562 imports in `event_jepa_cube.reference_hyper_tail_flow`.

---

## 4. Atlas Evaluation Harness (`scripts/eval_atlas_amazon_benchmark.py`)

Scores live or saved Atlas responses against the 7 Amazon 1P vs 3P benchmark cases (Oct/Nov/Dec 1–7 totals + 4 traps: uneven freshness, non-additive 1P+3P bases, exact account names, empty ≠ zero, and unmatched `product_sk = -1` / undated 1P-only items):

```bash
python3 scripts/eval_atlas_amazon_benchmark.py --emit-prompts
python3 scripts/eval_atlas_amazon_benchmark.py --responses atlas_answers.json --json-out scorecard.json
python3 scripts/eval_atlas_amazon_benchmark.py --atlas-url http://localhost:8000/ask
```
