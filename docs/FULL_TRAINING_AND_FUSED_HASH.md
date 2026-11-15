# Completed full L4 training and fused hash lookup

Results collected 2026-11-15. The full training job completed **2026-11-14
05:01:29 America/Sao_Paulo**, successfully, with Rust graph kernels enabled.
Its immutable source snapshot is commit `b84906e`; the historical checkpoints
and source were left intact. This report records the completed model and a
subsequent, separate performance optimization.

## Final model quality

The run stopped after **14 complete passes**, following five validation checks
without improving on the checkpoint selected at **pass 9**. Each pass used
6,648,897 training edges and 12,987 optimizer updates. Actual training totaled
**181,818 updates and 93,084,558 edge exposures**. Repeated exposures are not
distinct-edge coverage. The training/validation/test pair partition was retained.

| Metric | Selected checkpoint |
| --- | ---: |
| Best validation MRR | 0.6421495951 |
| Test MRR | **0.6369868363** |
| Test Hits@1 | 0.5339366516 |
| Test Hits@3 | 0.7013574661 |
| Test Hits@10 | 0.8280542986 |
| Paired train-popularity test MRR | 0.1931038460 |

Test scored 442 queries and dropped 70 of the 512 offered queries. Mean
negative count was 86.97, against 100 requested. These are sampled ranks on
the evaluable subset of the curated hospital completion task, not a forecasting
or public SOTA benchmark. The same-seed capped pilot scored 0.4316282035 MRR
under the same evaluation protocol. This full run is one training seed; the
pilot's five-seed standard deviation is not a full-run confidence interval.

## Measured end-to-end speed

| Scope | Measured time |
| --- | ---: |
| Entire Kubernetes job, including preflight/startup | **43 min 00 s** |
| Main full-training pipeline | **42 min 24.44 s** |
| Forward/backward/optimizer steps | 41 min 31.24 s |
| Trainer initialization and partition activation | 14.95 s |
| Initial, per-pass validation and final test evaluation | 29.20 s |
| Checkpoint writes | 5.03 s |

Training steps account for **97.91%** of main pipeline time. Throughput was
**36,584 edge exposures/s end to end**, or **37,365/s within training steps**.
Peak PyTorch CUDA allocation was 2.051 GiB. Nested graph-loading and ontology
projection times are included in initialization and must not be added twice.
Whole-job time is measured from the successful Job's start/completion times.
There was no matched full Python run, so the earlier pilot speed ratios are
not presented as measured full-run speedups.

## Next bottleneck: signed multi-hash embedding

A warmed CUDA operator profile of the actual hospital graph, batch size 512,
16 training negatives and four hashes showed that lookup constructed
`[17408, 8, 4, 64]` embedding tensors. Each such float32 intermediate is
136 MiB, before its signed copy and reduction. Over eight profiled steps,
the associated ATen sign multiplication took 15.45 ms, reduction 6.52 ms,
and gather 5.84 ms. These operator measurements identify the target; profiled
trials are excluded from the speed comparisons. Kernel/annotation rows must
not be added to their parent ATen rows.

`TemporalLinkEncoder.hash_embed` now uses native
[`torch.nn.functional.embedding_bag`](https://docs.pytorch.org/docs/2.7/generated/torch.nn.functional.embedding_bag.html)
with `mode="sum"` and the existing signs as `per_sample_weights`. It avoids
the four-hash embedding intermediate. The same codebook parameter, hash mix,
signs, normalization, dense gradients, frozen ontology handling, objective and
optimizer are retained. No trainable node table or new parameter was added.
Rust remains responsible for the existing deterministic setup kernels; the
new lookup reduction runs through PyTorch's native CUDA implementation.

Selection is automatic on CUDA, with the CPU reference preserved:

- `fused_hash_embedding: null` (default): weighted bag on CUDA, reference on CPU.
- `fused_hash_embedding: false`: explicitly use the reference gather/sign/sum.
- `fused_hash_embedding: true`: explicitly use the weighted bag operation.

Benchmark reports and resume contracts record the resolved
`hash_embedding_backend`, alongside source/config/native-library identities.
Tensor checkpoint keys and parameter counts are unchanged. Resume still requires
matching source and experiment contracts; original snapshots remain available.

## Performance and numerical verification

Three alternating-order trials restored identical CPU-owned checkpoint state
before each variant. Optimizer state is deep-copied to prevent mutable CPU
step counters from advancing a subsequent trial. Every trial starts at step
181,818, asserts the original checkpoint remains unchanged, and records an
identical final optimizer-state hash. Warmup and profiling were excluded. Both variants used
the full hospital graph and identical shuffled minibatches.

| Scope | Reference | Fused |
| --- | ---: | ---: |
| 256 training updates, median | 3.4569 s | 2.5738 s |
| One complete training pass, 12,987 updates | **176.6750 s** | **130.1905 s** |

The complete-pass training loop is **26.31% shorter**, a **1.357×** speedup.
Both variants processed all 6,648,897 training edges from the same pass-14
model/optimizer state. After that additional pass, model state bytes, loss
statistics and validation metrics were **identical**, with maximum parameter
difference **0.0**. This additional pass is a numerical/performance comparison;
it does not replace the historical validation-selected checkpoint.

The selected pass-9 model was also evaluated with each lookup implementation:
every reported test metric, query count and candidate count was identical.
The original checkpoints were mounted read-only for all follow-up jobs.

These follow-up timers measure training-step loops, including scalar
synchronization. Shuffled indexes were preloaded on GPU equally for both
variants; initialization, evaluation and checkpoint I/O are outside the loop
timers. This also adds about 51 MiB of index storage to the comparison's memory
footprint. **The entire 14-pass run was not repeated with the fused lookup.**
The 42-minute full-run time is the original measurement, not a projection of
the optimization's gain. The one-pass check was one ordered pair; the shorter
trials counterbalanced order. Timings are descriptive on one shared lab L4.

All local checks passed: **571 tests**, with one CUDA-only test skipped;
repository Ruff/format; Mypy across 36 source files. The L4 image passed all
**92** native, protocol and fused lookup tests, including the CUDA gradient
and automatic-backend checks. CPU differential cases cover 1/2/4/8 hashes,
collisions, extreme identity keys, scalar/empty/neighbor shapes, noncontiguous
inputs and frozen ontology rows. Byte equality is an observation for the tested
float32/four-hash L4 runs, not a universal floating-point guarantee.

## Reproduction and retained evidence

[Machine-readable full results, profiles and comparisons](benchmarks/full-training-fused-2026-11-15.json)
retain the original run, selected checkpoint identity, phase timings and
follow-up numerical checks. See also [the earlier pilot comparison](HOSPITAL_RUST_E2E.md).

Run `scripts/benchmark_hash_embedding.py --help` for the reproduced comparison.
It expects a full-run workspace containing `full-config.json`, input Parquets,
the feature cache and `artifacts/full-seed42-GHO-BRADESCO/benchmark_{best,latest}.pt`.
Set `JCUBE_RUST_LIB_PATH` to the tested Linux library and use the pinned lab
image/dependencies. `--full-pass` selects the complete-pass comparison.

Original full-run artifacts:
`/orangefs/beagle-memory-lab/jcube-runs/jcube-hospital-full-rust-20261114-071715`.
Follow-up artifacts:
`/orangefs/beagle-memory-lab/jcube-runs/jcube-full-profile-20261115-034851`.
Full logs, immutable job manifests, original/reproduction driver sources,
operator tables and timing receipts are retained locally under
`/Users/josaum/Documents/Codex/2026-11-13/assess-the-project-and-make-sure/full-training-optimization/`.
