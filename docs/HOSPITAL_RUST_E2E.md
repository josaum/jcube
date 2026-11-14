# Hospital training: Rust comparison and graph setup optimization

Measured 2026-11-14 on the lab's physical NVIDIA L4, Torch 2.7.1+cu128.
Baseline source commit: `dddd42e`. The pinned Rust release library remained
`bcfc578834fd8f37990306b2a65dc1a88a922adbf83edf35684b2a7f3d4461b8`.
The optimization changes graph preparation; the native numerical kernels,
learning objective, initialization and evaluation protocol are unchanged.

## Protocol

Twenty scored pilots ran serially on one L4. Seeds 42–46 were used in each
condition. Python and Rust alternated order by seed. A second job repeated
Rust before/after the graph optimization, again alternating order. Those
five additional Rust reference replays control for timing changes between
the two experiment blocks. Two warmups and two profiles were excluded from
every timing aggregate.

The input is the same immutable curated hospital snapshot described in
[DATA_IDENTITY_AND_HOSPITAL_PILOTS.md](DATA_IDENTITY_AND_HOSPITAL_PILOTS.md).
Filtering retains 9,498,969 edges; pair-disjoint training retains about
6.65 million. Every pilot completed five capped passes, each 256 batches of
512 edges: 1,280 updates and 655,360 edge exposures per seed. These are not
full-data epochs. The feature cache was warm for every scored pilot, with
BGE-M3 revision `5617a9f61b028005a4858fdac845db406aefb181` and 1,496 matched rows.
Validation selects the checkpoint; test is scored afterward on up to 256
held-out edges in both directions with 100 requested negatives per query.

Four Torch/Rayon threads, 4 requested / 8 maximum CPUs, 24 GiB requested /
64 GiB maximum RAM, one GPU resource, and the same immutable PyTorch image
were used throughout. Kueue's old controller was terminating and its
replacement pending; these two jobs used bounded direct Kubernetes scheduling.
No cluster controller or shared dependencies were changed.

## End-to-end timing

Means over the five seeds, in seconds:

| Python versus Rust block | Python | Rust |
| --- | ---: | ---: |
| Complete benchmark | 57.100 | 52.399 |
| Whole child process | 59.208 | 54.598 |
| Graph/model setup and partitioning | 24.267 | 19.974 |
| Training steps: forward/backward/update | 17.542 | 17.515 |
| All ranking evaluations | 12.427 | 12.227 |

Rust reduced benchmark time **8.23%**, a **1.090×** speedup. Whole-process
speedup was **1.084×**. Its setup kernels improve the setup portion; the
training-step time is effectively unchanged. The earlier kernel/microbenchmark
speedups must not be described as full-training speedups.

## Profiled bottleneck and implementation

The warm Rust profile built six complete graph adjacencies. Two belonged to
the legacy row holdout and were discarded when the benchmark installed its
pair-disjoint train/validation/test partition. The profile recorded 14
`torch.argsort` calls and 8.34 cumulative seconds in adjacency construction.
Profile timings include instrumentation overhead and are not the speed gate.

`V7Trainer` now accepts the benchmark's completion splitter before it builds
edge-subset adjacencies. The benchmark prepares the required full/train/
validation/test graphs once and reuses them in `configure_benchmark`.
Legacy callers retain their original constructor behavior. The new path
reduces six adjacency builds to four and 14 sorts to nine. It also avoids
the discarded holdout ranking and unnecessary transfers. The training-only
negative filter and the held-out scoring boundary remain intact.

The dedicated regression compares every edge, identity, CSR, relation and
time tensor, initial parameters, Torch RNG state, step statistics and final
parameters against the previous path. It also rejects use of the legacy
splitter in the optimized path and checks that configuring it twice performs
no additional graph builds.

| Counterbalanced Rust replay block | Before | Optimized |
| --- | ---: | ---: |
| Complete benchmark | 51.833 | 48.378 |
| Whole child process | 53.933 | 50.482 |
| Graph/model setup and partitioning | 19.035 | 16.186 |
| Training steps: forward/backward/update | 17.479 | 17.447 |
| All ranking evaluations | 12.130 | 12.086 |
| Peak PyTorch allocated GPU memory | 2.428 GiB | 2.051 GiB |

The graph optimization reduced benchmark time another **6.67%** (**1.071×**)
in its paired replay block. Setup time fell **14.97%** and peak allocated GPU
memory fell **15.50%**. Whole-process speedup was **1.068×**. Measurements are
descriptive on a shared lab host; individual timings varied. In particular,
loading the graph was slower in the final optimized seed. The unchanged
Rust replay block differed from the first Rust block by 1.08% in mean time.
The two experiment blocks are reported separately rather than pooled.

Benchmark wall time includes input hashing, setup, warm feature-cache reads,
all training/evaluation/checkpoint I/O and report writing. Whole-process time
also includes interpreter/import startup and the final parameter-audit hash.
Nested load/projection timings are part of setup and must not be added again.
CUDA is synchronized at the outer measurement boundary. Training-step times
include the existing scalar synchronization; they are not isolated GPU-kernel
event measurements. See the [PyTorch timing guidance](https://docs.pytorch.org/docs/stable/notes/cuda.html).

## Quality and verification

Every one of the 20 scored runs preserved its corresponding seed's exact
initial and selected model bytes, training loss/validation history, selected
pass, candidate counts and test ranking metrics. This includes each Rust
reference replay. All selected pass 5 and reached the fixed pilot budget.

| Seed | Test MRR in all four conditions |
| --- | ---: |
| 42 | 0.4316282035 |
| 43 | 0.4603063585 |
| 44 | 0.4490421250 |
| 45 | 0.4032966443 |
| 46 | 0.4520215379 |

Mean test MRR is **0.4392589738**, sample standard deviation **0.02265559**;
mean paired train-popularity MRR is **0.195585**. Each condition scored 2,204
queries and dropped 356 of the 2,560 offered queries. These are sampled
completion results, with the curated snapshot's existing identity assumptions;
they establish no clinical, forecasting or public SOTA result.

Local final-source checks: **553 Python tests**, repository Ruff/format and
Mypy across 36 source files passed. The L4 image additionally passed all **73**
native/protocol checks before the optimized replay matrix. Both matrix jobs
completed successfully and released the L4. Source, input and library hashes
were reconciled with the executed snapshots.

## Receipts and reproduction

- [Portable samples and exact comparisons](benchmarks/hospital-rust-e2e-2026-11-14.json)
- [Native-kernel build and earlier setup measurements](RUST_TRAINING_EFFICIENCY.md)
- `scripts/hospital_rust_pilots.py --help`: run one fresh-process timed trial;
  the caller chooses an isolated source snapshot and artifact directory.

Lab run root:
`/orangefs/beagle-memory-lab/jcube-runs/jcube-hospital-rust-e2e-20261114-064920`.
The jobs were `jcube-hospital-rust-e2e-20261114-064920` and its `-optimized`
counterpart. Inputs, source snapshots, checkpoints, feature cache and logs are
retained there. Full manifests, profiles, source/input hashes, per-run reports,
GPU telemetry and job receipts are also retained under
`/Users/josaum/Documents/Codex/2026-11-13/assess-the-project-and-make-sure/hospital-rust-e2e/`.
