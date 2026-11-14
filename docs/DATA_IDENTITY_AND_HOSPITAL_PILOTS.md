# Data identity, ontology caching and bounded hospital pilots

Date: 2026-11-14, America/Sao_Paulo. This follows the assessment in
[LAB_SOTA_TRAINING.md](LAB_SOTA_TRAINING.md). Existing unrelated work and
historical artifacts are preserved.

## Stable identity contract

V7 now uses `external-sha256-v1`: SHA256 of the versioned external node ID,
reduced to a nonnegative 63-bit key. Dense graph positions still index CSRs,
but are no longer the input to the learned instance hash codebook. Inserting,
removing or reordering unrelated IDs therefore does not change an existing
node's identity vector. Neighborhood sampling also derives its draws from the
stable key. A regression compares full encoder outputs after an unrelated
vocabulary insertion and index reorder.

Each hash-table draw mixes the full identity key with its hash-function salt.
The sign comes from the high sign bit, independently of the bucket's low bits.
The former linear modular function aliased all IDs differing by codebook size;
the new regression explicitly rejects that behavior. Deliberate codebook bucket
collisions remain compression, not entity equivalence. Duplicate external IDs
or collisions in the 63-bit identity key fail graph construction.

The stable-key map is O(N) graph metadata, a nonpersistent model buffer, not a
trainable embedding table. Trainable parameter storage remains flat in N.
Encoder artifacts identify the identity version. Benchmark protocol v2 and its
resume contract pin the input hashes, identity configuration, PyTorch version
and hashes of the identity/trainer/benchmark source. Old index-hashed weights
are not a valid warm start for this new identity contract; these pilots start
from initialization.

The previous single-seed toy fixture's AUC no longer improves at seed 42 after
changing the identity mapping. Its actual init/trained measurements are retained.
The learning regression now additionally tests the mean over the already
predeclared seeds 42–46, with every point written to
`fixture_quality_by_seed.json`. On the doubled fixture the observed means were
0.422222 initial and 0.511111 trained. This is a fixture check, not hospital
quality evidence. The single-seed tie has not been relabeled as an improvement.

## Generic materializer identity contract

`materialize_generic(..., source_namespace=...)` emits `source-table-key-v1`
IDs. Scope contains the explicit source namespace, schema, table and ordered
key columns. Values are JSON arrays rather than separator-joined strings.
Two distinct composite keys containing the former separator cannot alias.

- Full declared primary keys define subjects, including composite keys.
- Declared foreign keys resolve to the referenced primary entity scope,
  including a foreign key to an alternate UNIQUE key. Equal bare keys in two
  unrelated tables remain different entities.
- Inferred co-occurrence endpoints are scoped by table and column; no semantic
  equivalence across columns/tables is invented.
- Primary/foreign key roles take precedence over average text-length heuristics.
- Ontology rows are grouped deterministically by ID with sorted distinct text.
  The V7 loader rejects conflicting duplicate ontology payloads rather than
  choosing an arbitrary BGE row.
- `identity_manifest.json` records the source namespace and contract version.
- If no namespace is supplied, the absolute source file URI is used. Supply a
  stable tenant/source namespace to retain identity across copying or renaming
  a database. The `scale_pipeline_v7 --db` CLI exposes `--source-namespace`.

This proves declared relationships, not inferred database semantics. A database
without declared keys still has heuristic identifier selection. Explicit
source namespaces are not a substitute for tenant-aware primary keys in a
multi-tenant table. Schema/identity governance remains necessary for such inputs.

## Content-addressed BGE cache

The cache key includes ordered ontology text hashes, row count, model ID,
immutable model revision, maximum token length and pooling recipe. Floating
Hugging Face references are resolved before lookup; the pilots pin a concrete
commit. Model and tokenizer are both loaded at that revision.

Each cache entry is one atomically replaced file containing the recipe,
float32 embeddings and their SHA256. A hit verifies the recipe, row shape,
finiteness and tensor checksum. A truncated/invalid entry is rebuilt. Temp-file
write, flush, fsync and rename preserve a previous good entry if replacement
fails. A shared cache directory permits reuse across seeds without sharing
checkpoints. Logs record hit/miss, recipe key, row count and pinned revision;
raw ontology text is not logged.

Legacy count-only cache files are left intact but never reused by V7. The
synthetic fixture writes the old format solely for the unchanged V6 test path.
Tests cover same-count content changes, row reorder, model/revision/tokenization
changes, corrupted cache files, invalid encoder rows and interrupted replacement.

## Hospital snapshot and pilot protocol

The hospital experiment uses the existing curated V6-format edge export, not a
new generic interpretation of the source warehouse. The source warehouse has
**no declared database constraints**. Rebuilding cross-table entity equivalence
from those missing constraints would require additional mapping decisions;
this task does not invent them or silently rewrite historical node IDs.

The retained hospital export already has domain-prefixed IDs and per-source
prefixes for the curated instance types. Its global/domain IDs are a legacy
identity assumption, not a newly proven ontology. The model hashing fix applies
to all these exact external IDs. Input SHA256s and an isolated snapshot make the
experiment auditable. A future migration of this graph to a governed identity
mapping requires a separate provenance-backed rematerialization and comparison.

Input export has 10,075,406 rows. Filtering for GHO-BRADESCO retains 9,498,969
edges. The ontology input has 6,801 rows. Raw entity values are not included in
this report.

Pilot configuration was fixed before observing the pilot results:

- Serial seeds **42, 43, 44, 45, 46**, one physical r770 L4 / one GPU resource.
- A separate seed-0 two-batch operational preflight, excluded from aggregation.
- Up to five **bounded passes**, each at most 256 batches of 512 training edges;
  patience 2 on validation MRR. These are not full-data epochs. At most 655,360
  edge exposures per seed; report actual exposure counts and graph size.
- 64 latent dimensions; codebook 65,536; four hashes; eight neighbors; sixteen
  training negatives; AdamW learning rate 0.001; SIGReg weight zero.
- Up to 256 held-out edges per evaluation, both directions, 100 requested
  negatives/query. Report actual counts and dropped queries.
- Compare validation against initialization and test against train-only
  popularity on identical candidates. Do not tune on test outcomes.
- BGE-M3 revision `5617a9f61b028005a4858fdac845db406aefb181`, offline model files,
  fresh content-addressed feature cache shared only across this run's seeds.
- Completion task; not chronological forecasting, downstream Glosa/LOS probes,
  external validation, a V6 training comparison, or a SOTA claim.

Kueue job: `beagle/jcube-hospital-pilots-20261114-021826`, suspended for admission,
backoffLimit 0, one L4, 24 GiB RAM request / 64 GiB limit, 90-minute deadline.
Sources, inputs and artifacts are isolated under
`/orangefs/beagle-memory-lab/jcube-runs/jcube-hospital-pilots-20261114-021826`.
Shared dependency/model files are mounted read-only.

The LAN path had unresolved neighbor entries during this run. Access used a
separate ephemeral userspace Tailscale session and an SSH tunnel. The personal
Tailscale daemon/profile and stored credentials were not changed. Job submission
used the existing Kubernetes credentials, with TLS verification and pinned SSH
host-key checking retained.

## Verification

Full suite: **488 passed**, 13 dependency/deprecation warnings. Ruff passes for
touched training/identity/materialization code and tests. Focused mypy passes
for identity, generic materializer, V7 trainer and benchmark (imports skipped).
The new batch-budget regression verifies the bound and rejects a different
budget on resume. Final lab execution results are recorded below once complete.

Kueue was unavailable at submission: the replacement controller was Pending
for over two hours and its predecessor was Terminating; no Workload was
created for this Job. Only this task's Job was patched to remove its queue
label and resume under the normal Kubernetes scheduler. It retains its
one-GPU request, node selector, resource limits, isolation and deadline. No
cluster controller was restarted or reconfigured. The original queued
manifest, exact fallback patch and Kueue status are retained with the evidence.

## Completed lab results

The Job completed successfully (succeeded=1; container exit 0). All five
seeds completed five capped passes and selected pass 5. Thus the pilots reached
their fixed budget, not demonstrated convergence. The seed-0 preflight is
excluded from these results.

| Seed | Initial validation MRR | Selected validation MRR | Test MRR | Paired popularity MRR | Test queries / dropped |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.106775 | 0.435099 | 0.431628 | 0.193104 | 442 / 70 |
| 43 | 0.097686 | 0.419131 | 0.460306 | 0.214973 | 436 / 76 |
| 44 | 0.087548 | 0.423775 | 0.449042 | 0.200078 | 434 / 78 |
| 45 | 0.093569 | 0.389367 | 0.403297 | 0.184241 | 448 / 64 |
| 46 | 0.110143 | 0.426128 | 0.452022 | 0.185529 | 444 / 68 |

Mean test MRR **0.439259**, sample standard deviation
**0.022656** across five seeds. Mean paired popularity MRR
**0.195585**; mean paired improvement **+0.243674**.

These are sampled completion ranks on the evaluable subset, not all relations
or all held-out edges. Across the five tests, 2,204 queries were scored and 356
were dropped (out of 2,560 offered). Actual mean negatives per seed ranged
from 83.07 to 88.35 rather than 100. Each model/baseline comparison uses
identical candidates. The five-seed standard deviation is descriptive, not
a clinical confidence interval or a public leaderboard comparison.

Every seed used 655,360 edge exposures (1,280 optimizer steps) against about
6.65 million training edges. Repeated exposures across passes are possible;
this is not a distinct-edge coverage count. Peak PyTorch CUDA allocation was
about 2.61 GB. Whole runner wall time, including preflight, was 352.36 seconds.

The first preflight built a 1,496-row BGE cache. All five pilot seeds logged
a hit on the exact same content/revision key. Local input/source hashes match
the staged snapshot, and the resolved image digest matches the pinned image.
The L4 returned to 0 MiB / 0% utilization after completion.

Local evidence (manifest, original queue submission, fallback patch, Kueue
status, job/pod status, full/per-seed logs, configuration, input/source hashes,
reports and remote checkpoint inventory):
`/Users/josaum/Documents/Codex/2026-11-13/assess-the-project-and-make-sure/hospital-pilots/`.

Model checkpoints and the feature cache remain in the isolated OrangeFS
workspace named above. They were not copied into shared production paths.
These pilots support further completion-model development; Glosa/LOS probes,
causal forecasting, public TGB evaluation and identity-governance migration of
the historical hospital export remain unperformed.

Access cleanup verified: the owned SSH tunnel and userspace Tailscale daemon
were stopped, their temporary socket/log/helper files removed, and the
personal Tailscale profile remained `tail46cb9f.ts.net`. Stored credentials
were not changed. The remote checkpoint/cache inventory contains 13 files
(12 best/latest checkpoints including the excluded preflight, plus one
feature cache), totaling 768,670,149 bytes, with SHA256 for every file.
