# Running jcube V6/V6.3 training on a local GPU cluster

The V6 pipeline (`scale_pipeline_v6.py`) is Modal-decorated end to end. This
document covers the Modal-free path: `event_jepa_cube/train_local.py`, which
runs the same `V6Trainer` on local hardware (Kubernetes/Kueue, Slurm, or a
bare box) and is submittable as a normal GPU Job.

Install the training dependencies with `pip install -e ".[train]"`. Before
committing GPU time, run the image check and the gated smoke/A-B sequence below;
use [V63_PREFLIGHT.md](V63_PREFLIGHT.md) for the corresponding Modal gate.

## Why a separate entrypoint

`scale_pipeline_v6.py` decorates its functions with `@scale_app.function(gpu=...)`,
mounts `modal.Volume`s at `/data` and `/cache`, and its `__main__` refuses with
"requires Modal". A pod running `modal run` would try to provision *Modal*
containers, not use the GPU it was scheduled on. `train_local.py` reuses the
trainer directly against local paths.

It also installs a stub for `import modal` when the SDK is absent, so the
training image does **not** need a cloud vendor's SDK. (If the real SDK is
installed, the stub steps aside.)

## Preflight — what it refuses to do

Training is expensive and shared clusters are shared. The runner fails fast on:

| Check | Why |
|-------|-----|
| No CUDA device | The job landed on a CPU-only node. It would never train; better to exit than to look busy. |
| Free space `< --min-free-gb` at `--artifact-dir` | A full-graph epoch writes a ~27GB checkpoint **plus** an ~18GB embedding tensor. Filling a shared volume mid-epoch is worse than not starting. |
| Estimated VRAM > device VRAM | Warns before the run rather than OOM-ing an hour in. |
| `bf16` on pre-Ampere GPUs | Turing (sm_75, e.g. RTX 8000) has no bfloat16. The default `amp_dtype="bfloat16"` stops the run. Set `amp_dtype` to `float16` to train on that card. |

## Order of operations

**1. Image check first — cheap, one GPU, no data.**

```bash
python -m event_jepa_cube.train_local --check-image
```

Must report `cuda_available: True` and `with_pyg_lib: True`. Without pyg-lib
and without torch-sparse, a graph over 4,096 nodes or 100,000 edges refuses
to start. The old failure was a silent Python sampler, about 10x slower on
V5, and each batch copied the whole graph. Exits non-zero if either fails, so
it works directly as a gating Job.

**2. Single-hospital smoke.**

```bash
python -m event_jepa_cube.train_local \
    --parquet-path /data/jcube_graph_v6.parquet \
    --ontology-path /data/ontology_nodes.parquet \
    --artifact-dir /artifacts/tkg-v6.2-smoke \
    --config '{"hospital_filter":"GHO-BRADESCO","epochs":2}'
```

Watch the `[DIAG]` lines in the first steps: `emb_grad_norm` must be nonzero
(embeddings are learning) and `sparse_rows` should be a few thousand.

**3. The lookahead A/B** — repeat step 2 with
`"lookahead_mode":"same_entity"` and compare probes. See
[V63_PREFLIGHT.md](V63_PREFLIGHT.md) for the full gate.

**4. Multi-GPU**, only once single-GPU is proven:

```bash
torchrun --nproc_per_node=2 -m event_jepa_cube.train_local ...
```

`torchrun` supplies `RANK`/`WORLD_SIZE`/`LOCAL_RANK`; the runner initializes
NCCL with `env://`. Set `NCCL_SOCKET_IFNAME` to the GPU-fabric interface —
without it NCCL may bind the management NIC and collapse throughput.

## Kubernetes / Kueue

`deploy/k8s-gpu-job.yaml` renders two Jobs: the image check and the training
run. Substitute the `${...}` placeholders.

The `nvidia.com/gpu` request is what keeps the job off CPU-only nodes — a node
advertising zero GPU units can never satisfy it. Don't pin training to a
storage/CPU node; it will sit `Pending` indefinitely.

`suspend: true` lets Kueue admit the job rather than racing the scheduler, and
`backoffLimit: 0` avoids silently restarting a half-written epoch.

## Sizing

Static VRAM (embedding table + TGN memory, before activations) is roughly:

```
num_nodes x (latent_dim + tgn_dim) x 4 bytes x 1.35 headroom
```

At the V6.2 production dims (`latent_dim=128`, `tgn_dim=64`), the full
35.2M-node graph needs **~27GB before activations** — it does not fit a single
24GB-class card. On heterogeneous or modest GPUs, use `hospital_filter` to
train a subgraph, or lower `latent_dim`. Aggregate VRAM across different cards
is not a single pool; DDP replicates the model per device rather than sharding
it.

## Artifacts and storage health

The trainer writes one `checkpoint_epoch_*.pt` per epoch, then removes the
older `checkpoint_epoch_*.pt` files. Peak space during that swap is two
checkpoints. `node_embeddings.pt` is written once at the end of the run.
`checkpoint_latest.json` is the resume pointer. Point `--artifact-dir` at a
volume with real headroom and a healthy backing pool — not a root filesystem
near capacity, and not a storage cluster in a degraded/backfill-full state.
`--min-free-gb` (default 64) is the guard; raise it for full-graph runs.

## Darwin Lab LAN Submission (`192.168.3.0/24` / `feth110`)

To train on the Darwin Proxmox/Kueue lab directly over the `192.168.3.0/24`
LAN (`feth110`) while keeping Tailscale strictly isolated to
`dionisio.ca@gmail.com`:

1. Materialize a V6 hospital subgraph and ontology dictionary from the local
   DuckDB warehouse (avoids uploading the multi-GB DB and ensures V6
   `numeric_value` + `source_db/` columns exist):

```bash
python -m event_jepa_cube.train_local \
    --materialize \
    --catalog-path data/ai_friendly_catalog.json \
    --db-path data/aggregated_fixed_union.db \
    --parquet-path data/jcube_graph_v6_gho_bradesco.parquet \
    --ontology-path data/ontology_nodes.parquet \
    --hospital-filter GHO-BRADESCO
```

2. Stage to OrangeFS (`/orangefs/beagle-memory-lab/jcube`) and submit to
   `r770-proxmox` (NVIDIA L4 24GB, Kueue queue `beagle/hpc-training`) using
   `scripts/send_lan_gpu_job.sh` (which also enforces Tailscale isolation,
   verifies `nvidia-smi` is clear, bootstraps `.pydeps-cu128`, and gates on
   `--check-image`):

```bash
./scripts/send_lan_gpu_job.sh --target r770 --stage smoke
```

**macOS Sequoia Local Network Privacy note:** GUI apps (such as IDE hosts)
need **System Settings -> Privacy & Security -> Local Network** enabled to open
sockets to `192.168.3.x`; otherwise macOS returns `errno 65` (`No route to host`).
Running `./scripts/send_lan_gpu_job.sh` from a permitted Terminal session works
directly without modifying Tailscale or firewall rules.

## V7 validation-selected lab experiments

See [LAB_SOTA_TRAINING.md](LAB_SOTA_TRAINING.md) for the current assessment,
verified lab capacity, completion-versus-forecasting boundary, and acceptance
ladder. Use `"pipeline":"v7","benchmark":true` in the LAN launcher config to
select the pair-disjoint train/validation/test benchmark with ranking metrics
and resumable checkpoints. Each benchmark job gets a unique artifact directory.

Identity/caching corrections and the bounded five-seed hospital pilot protocol
are documented in [DATA_IDENTITY_AND_HOSPITAL_PILOTS.md](DATA_IDENTITY_AND_HOSPITAL_PILOTS.md).

For optional native setup acceleration, build the existing Rust crate and see
[RUST_TRAINING_EFFICIENCY.md](RUST_TRAINING_EFFICIENCY.md). Use
`"require_native_graph":true` to fail if a lab job did not load the native kernels.
The LAN launcher can stage a tested Linux build with `--native-lib FILE`; it
checks the loaded binary hash and enables that requirement automatically for V7.

The completed five-seed end-to-end comparison and the subsequent graph-setup
optimization are documented in [HOSPITAL_RUST_E2E.md](HOSPITAL_RUST_E2E.md).

The completed full run, selected test results, and subsequent CUDA hash-lookup
optimization are documented in [FULL_TRAINING_AND_FUSED_HASH.md](FULL_TRAINING_AND_FUSED_HASH.md).
