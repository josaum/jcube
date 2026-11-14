# JCUBE: assessment and lab training protocol

Update 2026-11-14: identity/caching corrections and completed five-seed hospital
pilots are recorded in [DATA_IDENTITY_AND_HOSPITAL_PILOTS.md](DATA_IDENTITY_AND_HOSPITAL_PILOTS.md).
The assessment below preserves the findings at its original date.

Assessment date: 2026-11-13 (America/Sao_Paulo). This is a development assessment,
not a claim of state-of-the-art model quality. Prior uncommitted work was present
before this assessment; it was preserved.

## Decision

JCUBE has a useful, tested graph/Arrow ingestion stack and an executable V7
completion encoder. It is not yet a validated forecasting model or a SOTA
representation learner. Develop on one physical L4 first. Prove learning with
independent validation/test data and downstream probes before spending hours on
larger hospital/full-graph runs or introducing distributed training.

V7's current objective is **typed, time-conditioned masked-edge completion**.
Its context deliberately includes edges later than a scored interaction. This
is legitimate for completion, but cannot substantiate future prediction.
The earlier view-alignment/SIGReg results were withdrawn by `v7-design.md`.
Those artifacts and historical fixture constants are not acceptance criteria.

## Findings from source inspection

| Finding | Consequence | Disposition |
| --- | --- | --- |
| Legacy V7 partitions edge rows into train and one holdout | Duplicate and reciprocal endpoint pairs can cross splits; repeated tuning on the same holdout contaminates assessment | New benchmark groups unordered pairs into train/validation/test |
| Legacy `link_loss` filters negatives using `observed`, including held-out edges | Held-out positive labels influence gradients through the negative mask | New benchmark exposes training edges only to this filter |
| Training uses relation/time diagonal scores; existing quality reports use cosine | Two different tasks can disagree; cosine is a representation diagnostic | New benchmark ranks using the training score, both directions |
| Legacy stopping uses a fixture-derived training-loss threshold | Training loss is not a reliable model-selection criterion | New benchmark selects best validation MRR and applies patience |
| `save_encoder` saves weights without optimizer, epoch, configuration or dataset identity | This is an inference weight artifact, not a training resume checkpoint | New benchmark has atomic best/latest checkpoints and exact input hashes |
| Trainable parameter bytes are fixed in N, but edge tensors/CSRs are not | Flat parameter counts do not prove full-graph memory feasibility | Profile resident RAM/VRAM on hospital data before scaling |
| Time normalization uses the full input range; context is not causal | Completion metrics cannot be labeled forecasting | A chronological history-only forecasting path is still required |
| IDs are sorted into integer positions before hashing | Adding IDs can change existing integer/hash identities | Stable external-ID hashing/versioned identity mapping remains required for incremental serving |
| Generic materializer deliberately merges equal bare values across tables | Equal local primary keys can become one entity | Audit schema/key identity before training; do not assume generic export preserves entity boundaries |
| Ontology BGE cache checks matched-row count, not complete text/model identity | A same-size ontology change can silently reuse stale features | Use a fresh per-run artifact directory; content-keyed cache remains follow-up work |
| Positive diagonal scorer is symmetric for fixed relation/time | Directed/asymmetric relations may be underfit even with directional context | Ablate an asymmetric scorer against the current scorer with the same protocol |

## Implemented experiment path

`python -m event_jepa_cube.v7_benchmark` is separate from the legacy experiment.
It reuses the existing V7 encoder and link-loss implementation.

- Seeded 70/15/15 split over **unordered endpoint pairs**. Repeated interactions,
  multiple predicates on the same pair and reciprocal edges stay together.
  Percentages apply to groups, so edge fractions can differ.
- The training CSR and training negative filter contain only training edges.
- Validation selects checkpoints. Test is evaluated only after restoring the
  selected checkpoint in a completed invocation; do not use reported test
  results to tune subsequent experiments.
- Both subject and object prediction use the relation/time-weighted score.
- Fixed evaluation seed; unique negatives from empirical **training relation-role
  pools**. These are not independently verified ontology types.
- Evaluation-only filtering removes other known positives for that relation.
  This is a closed-world completion protocol, not causal evaluation.
- Report MRR, Hits@1/3/10, requested and actual candidate counts, dropped queries,
  and a training-only endpoint-popularity MRR on exactly the same candidates.
  Small pools can make Hits@10 trivial. Reject broad quality claims when pools
  are exhausted or candidate counts differ between comparisons.
- Atomic best/latest epoch-boundary checkpoints include optimizer, epoch, step,
  hyperparameters, protocol, PyTorch version, history, and SHA256 of both input
  files. Resume rejects data/configuration/protocol/version mismatch. Epoch
  shuffles and V7 draws derive from epoch/step. CPU resume equivalence is tested;
  bitwise equivalence across CUDA devices/library versions is not promised.
- Existing benchmark artifacts require explicit `--resume`. Use a separate run
  directory per seed/configuration. Repeated tests of a resumed experiment are
  operational verification, not additional independent test samples.
- Reject `WORLD_SIZE > 1`: V7 has no gradient synchronization. DDP/FSDP is not
  enabled by requesting multiple GPUs or invoking `torchrun`.

For local CLI verification, explicitly use `--device cpu`. The lab default is
CUDA and refuses to silently fall back to CPU. No mixed-precision/compile speedup
is claimed by this path; retain float32 until numerical parity is measured.

## Lab observations (live, 2026-11-13)

Access was verified over the existing LAN/feth110 route. Tailscale was left on
its existing profile. The LAN Kubernetes API at `192.168.3.168:6443` responded,
all listed nodes were Ready, and `beagle/hpc-training` and `beagle/hpc-batch`
pointed to `sounio-hpc` with no pending/admitted work at observation time.

| Host | Physical `nvidia-smi` evidence | Scheduling implication |
| --- | --- | --- |
| r770 | One NVIDIA L4, 23,034 MiB, no compute process / 0 MiB used | First smoke target; request one GPU |
| r740 | RTX A5000 24,564 MiB (20,537 MiB used); RTX 8000 46,080 MiB (37,207 MiB used) | Busy at inspection; do not interrupt or treat total VRAM as available |

Kubernetes advertised GPU units: r770=4, r740=4, 5860=2, each Spark=1.
These are schedulable units, **not proof of distinct physical cards**. The
observed r770 mismatch proves aggregate resource counts cannot size a DDP run.
OrangeFS workspace filesystem reported 234 GiB available (295 GiB total).
This is filesystem headroom, not a Ceph health certification.

## Lab submission

The existing LAN launcher now selects the benchmark entrypoint when the V7
configuration includes `"benchmark": true`, and appends the unique job name to
its artifact directory. Preserve LAN/Tailscale isolation, image checks, Kueue
admission, busy-GPU checks, and disk guards.

Render a hospital smoke for review:

```bash
./scripts/send_lan_gpu_job.sh --target r770 --stage smoke \
  --config '{"pipeline":"v7","benchmark":true,"hospital_filter":"GHO-BRADESCO","epochs":2,"batch_size":512,"eval_negatives":100,"eval_max_edges":256,"patience":2}' \
  --dry-run
```

Removing `--dry-run` stages and submits a real hospital job. A two-epoch run is
an execution smoke, not a model-quality claim. Do not immediately extend it to
12 hours because the job completed. The new standalone CLI also accepts
`--resume` for an existing run's artifact directory; the launcher creates new
run directories and does not implicitly resume another job.

## Research and acceptance ladder

1. **Protocol/GPU smoke:** finite forward/backward on the lab GPU, checkpoint
   written, optimizer resume reaches the next epoch, non-empty ranking queries,
   source hashes and resolved image recorded. This tests execution only.
2. **Hospital pilot:** fixed input snapshot, five predefined seeds (42–46), same
   split/candidates per seed across all methods. Compare current encoder,
   initialization, endpoint popularity, and V6 embeddings using compatible
   downstream evaluation. Record rank/collapse diagnostics and memory/time.
   Hyperparameters/checkpoints are selected by validation only.
3. **Product probes:** frozen-encoder Glosa classification (AUROC and AUPRC), LOS
   regression (MAE/RMSE), calibration where probabilities are served. Enforce
   entity/hospital and prediction-time cutoffs; encoder training must also be
   restricted to admissible data. Compare paired seed outcomes and confidence
   intervals, with missing labels and dataset versions documented. Historical
   Glosa AUC 0.690 / LOS MAE 6.86 are repo-reported context, not verified bars on
   the new snapshot.
4. **Forecasting lane:** chronological train/validation/test with timestamp ties
   kept together, train-fitted time transforms, strictly past-only neighborhood
   sampling, negative sampling constrained to admissible entity/type history,
   and memory updates only after prediction. Keep this task separate from
   completion. No forecasting claim from current V7.
5. **Public benchmark:** adapt to the official TGB/TGB 2.0 dataset version,
   evaluator and fixed negatives. Compare against current published baselines
   under the same protocol. Custom sampled hospital MRR is not comparable to a
   TGB leaderboard. Reproduce a public baseline before attempting a SOTA claim.
6. **Scale/performance:** profile loading and CSR duplication on 10k/100k/full
   hospital sizes. Measure examples/sec, peak VRAM/RSS, data-loader stalls and
   checkpoint latency. Add AMP only after float32 parity checks. Add DDP only
   after gradient synchronization, partitioned samplers, rank-zero checkpointing
   and resume equivalence are implemented; sharding/streaming is needed when
   per-device graph state exceeds memory. Multiple cards do not pool VRAM.

A release candidate must improve the declared primary downstream metric against
predeclared baselines under an independent held-out protocol, with no material
regression in the other product metrics and with measured lab resource costs.
Passing unit tests or flattening the embedding spectrum is not that result.

Primary references checked during this assessment:

- LeJEPA (Balestriero and LeCun): https://arxiv.org/abs/2511.08544 . The proposed
  objective combines prediction/invariance with SIGReg; a link-only model with
  optional SIGReg is a different objective.
- TGB 2.0: https://arxiv.org/abs/2406.09639 . Relation information, reproducible
  evaluation and competitive heuristic baselines matter at temporal-graph scale.
- Official TGB task/evaluator documentation:
  https://tgb.complexdatalab.com/docs/linkprop/ . Future-link tasks use MRR;
  follow the benchmark's exact dataset versions/evaluation negatives.
- PyTorch AMP recipe:
  https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html . AMP is a
  measured performance option after correctness, not proof of model quality.

## Verification completed in this assessment

- Full local suite: **477 passed**, 13 dependency/deprecation warnings, 39.65 s.
- Ruff passes for the benchmark and its seven protocol regression tests.
- Focused mypy check passes for `v7_benchmark.py` (imports skipped); this is not
  a whole-repository typing claim. Launcher passes `bash -n`; rendered benchmark
  YAML parses and selects the correct entrypoint and unique artifact directory.
- Kueue admitted `beagle/jcube-protocol-smoke-20261113-221252` on r770. Job is
  **Complete**, succeeded=1, container exit=0. Start 2026-11-13 22:14:38 and Job
  completion 22:16:16 America/Sao_Paulo; container ran 22:15:38–22:15:57.
- Image gate reported CUDA available, one L4, torch `2.7.1+cu128`, PyG 2.8.1,
  pyg-lib available. Resolved image:
  `192.168.3.207:5003/sounio/pytorch-rdma@sha256:fe6c29c786f984eb46189487d536f17846a3efa27ad927c3d8848d01a62c4954`.
- The synthetic graph had 64 nodes and 128 edges (90 training, 19 validation,
  19 test). The job trained one epoch, loaded the optimizer/model checkpoint,
  then completed epoch two. Final state tensors were finite. Evaluation scored
  24 queries, eight negatives each, zero dropped queries. Test MRR 0.314864 vs
  popularity 0.132379 is a tiny synthetic execution result, not a hospital or
  public-benchmark result; Hits@10 is trivial with nine total candidates.
- PyTorch peak allocated CUDA memory was 17,715,200 bytes on this small fixture.
  This excludes broader CUDA/runtime and filesystem overhead and cannot size a
  hospital training run.
- Isolated source/artifacts are under
  `/orangefs/beagle-memory-lab/jcube-runs/jcube-protocol-smoke-20261113-221252`.
  Shared source/data was not overwritten; shared dependencies were mounted
  read-only. Source hashes match the current benchmark/trainer files.
- Local manifest, source hashes, job/pod status, logs, report and checkpoints:
  `/Users/josaum/Documents/Codex/2026-11-13/assess-the-project-and-make-sure/lab-smoke/`.

No new hospital training, 12-hour experiment, full 35.2M-node training,
forecasting validation, public TGB reproduction or downstream clinical/product
probe was completed in this assessment. Those remain the acceptance ladder.
