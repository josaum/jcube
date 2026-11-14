# v7 design: typed temporal link objective

Written 2026-11-13. The sources, the metric section and a first objective were
written before the loss was changed. That first objective passed the fixture
and failed a larger local check, so the objective was changed a second time.
Both are recorded below. Every number in this file was measured on this Mac,
on CPU, in this session, unless it says otherwise. No cluster job belongs to
this document.

## What failed, in one paragraph

v7 trained `MSE(z1, z2) + SIGReg`, where `z1` and `z2` are two random
neighbourhoods of the same node. Nothing in that loss names an edge: the
predicate and `t_epoch` never reached it, and the linear predictor added
later had no source. Measured again today on the doubled fixture (10 nodes,
seed 42, one epoch, `python -m event_jepa_cube.v7_quality`): link AUC
0.61777778 at init, 0.52444444 trained. Recorded earlier in
`docs/v7-quality.md`: 0.527330 on a 2048-edge GHO-BRADESCO sample. Reported by
the user for the stopped 12-hour run: `sample_link_auc=0.469` at epoch 100.

## What the sources say

Each item says how it was read. "Verbatim" means the text or code was read
directly. Anything else is marked.

**LeJEPA, arXiv:2511.08544v3** (HTML, sections 1–7 verbatim; appendices not read).

- Objective, Eq. 9: `λ/V · Σ_v SIGReg(view v) + (1−λ)/B · Σ_n L_pred`. The
  prediction term (Eqs. 6–8) pulls every view of a sample to the mean of that
  sample's global views. No predictor, no stop-gradient, no teacher. Sec. 6.1
  recommends `λ=0.05` and batch size ≥128.
- SIGReg, Eq. 5: mean over random unit directions of the Epps-Pulley statistic
  of the projected embeddings against N(0, 1). The official code
  (`lejepa/univariate/epps_pulley.py`, read verbatim) integrates on `[0, 3]`
  with 17 knots, weight `exp(−t²/2)`, and multiplies by N. It does not centre,
  standardize or whiten the input. Directions are resampled every step.
  The paper text gives the weight as `exp(−t²/σ²)` and recommends `[−5, 5]`;
  the code differs. v7 follows the code.
- What the embedding is for: Sec. 3 (Lemmas 1–2, Thm. 1) is about the bias and
  variance of **linear, kNN and kernel probes** on frozen embeddings. Sec. 2.1
  assumes i.i.d. samples.
- Evaluation: frozen-backbone linear probes on image datasets. No cosine
  retrieval, no link prediction, no graph data anywhere in the sections read.

**Repo `regularizers.SIGReg`** centres each dimension and divides by its
standard deviation before the test, integrates on `[−5, 5]`, and weights by
`exp(−t²/σ²)`. That is a different statistic: it cannot see a wrong scale or
mean. v7's `_sigreg_torch` / `isotropic_gaussian_distance` match the official
code (unwhitened, `[0, 3]`, 17 knots, ×N) and stay that way. One deviation:
v7 uses 64 fixed-seed directions so the number is reproducible; the paper
recommends 1024, resampled.

**TGAT, arXiv:2002.07962** (ar5iv; §3.1–3.4, §4.2, §4.4 verbatim).

- Time encoding, Eq. 5: `Φ_d(t) = sqrt(1/d)[cos(ω_1 t), sin(ω_1 t), …]` with
  learned `ω`, applied to the difference `t − t_i`.
- Temporal neighbourhood, §3.2: only interactions prior to `t`. Sampling is
  uniform (§4.4).
- Edge features, Eq. 7: each neighbour row is
  `[h_i(t_i) ‖ x_{0,i}(t_i) ‖ Φ(t − t_i)]`.
- Loss, Eq. 8: sigmoid of the inner product of the two node embeddings at the
  edge time, plus `Q` negatives from `P_n(v)` "over the node space". The sign
  inside the sigmoid is reversed in the ar5iv rendering and I could not check
  the PDF. `Q` and `P_n` are not given. I use the equation only as evidence
  that the objective is link prediction with sampled negative nodes and an
  inner-product score.
- No per-node table or memory appears in the sections read. The paper's
  explicit statement on this was only seen through a summary, not verbatim.

**TGN, arXiv:2006.10637v3** (ar5iv; §3.1–3.2 verbatim).

- Temporal graph sum, Eqs. 10–11:
  `h̃ = ReLU(Σ_j W1(h_j ‖ e_ij ‖ φ(t − t_j)))`, `h = W2(h_i ‖ h̃)`, over
  interactions up to `t`.
- Memory: "a vector s_i(t) for each node i the model has seen so far". That is
  O(N) state. v7 does not take it.
- §3.2: updating state with an interaction before predicting that interaction
  "causes information leakage".
- Trained self-supervised on edge prediction. Negative count and sampling were
  not in the text I read.

**TNTComplEx, arXiv:2004.04926** (ar5iv; §2–5 verbatim).

- Score, Eq. 6: `Re⟨u_s, v^t_r ⊙ t_l + v_r, conj(u_o)⟩`. The predicate has a
  part modulated elementwise by the timestamp embedding and a static part.
- Loss, Eq. 2: softmax cross-entropy over all candidate objects. No negative
  sampling. §3: training data is augmented with reciprocal relations, so both
  ends are predicted.
- Timestamps are a table with one row per discrete timestamp.

**DistMult, arXiv:1412.6575** (HTML v4, §3.2 verbatim): bilinear score with a
diagonal relation matrix. Lacroix et al. note it can only represent symmetric
scores.

**Repo history.** `docs/SOTA_2026.md` sets the hospital bar at the probe suite
(Glosa AUC 0.690, LOS MAE 6.86 days) and gates on probes, not training loss.
`docs/V5_POSTMORTEM.md` records that turning on `edge_type_pred` and
`link_pred` (bilinear BCE) as auxiliary losses in V5 epoch 2 moved Glosa AUC
from 0.690 to 0.674 and LOS MAE from 6.86 to 6.93 days, and `SOTA_2026.md`
lists InfoNCE as deliberately not adopted for that reason.

## Does isotropic SIGReg fight cosine link ranking?

LeJEPA does not claim SIGReg helps link ranking. Its result is about probes
on the marginal distribution of i.i.d. samples, and link ranking is about
pairs. Before measuring, I argued (my argument, not the paper's) that a hub
forces its neighbours into a cone around it, that a cloud with most points in
one cone is not isotropic, and that the two goals therefore conflict.

Measured, with the final objective below and SIGReg added to the link loss at
weight `λ` (unwhitened paper statistic on the anchor embeddings, directions
changed every step):

| graph | batch | λ | trained link AUC | effective rank | top singular energy |
| --- | ---: | ---: | ---: | ---: | ---: |
| doubled fixture, mean of seeds 42–57 | 4 | 0 | 0.8789 | 8.14 | 0.382 |
| doubled fixture, mean of seeds 42–57 | 4 | 0.05 | 0.8931 | 8.20 | 0.263 |
| doubled fixture, mean of seeds 42–57 | 4 | 0.2 | 0.9178 | 8.14 | 0.254 |
| doubled fixture, mean of seeds 42–57 | 4 | 1.0 | 0.9161 | 8.07 | 0.274 |
| synthetic, 20,550 nodes, seed 42 | 512 | 0 | 0.7823 | 14.90 | 0.894 |
| synthetic, 20,550 nodes, seed 42 | 512 | 0.001 | 0.6637 | 26.67 | 0.307 |
| synthetic, 20,550 nodes, seed 42 | 512 | 0.005 | 0.6628 | 26.07 | 0.405 |
| synthetic, 20,550 nodes, seed 42 | 512 | 0.01 | 0.6299 | 26.36 | 0.345 |
| synthetic, 20,550 nodes, seed 42 | 512 | 0.05 | 0.5582 | 28.78 | 0.204 |

- On the 10-node fixture the conflict does **not** show. A small SIGReg term
  did not lower link AUC and the means are slightly higher with it. My
  argument was wrong at that scale, or too weak to see in 16 seeds.
- On the 20,550-node synthetic graph at batch 512 it **does** show. Every
  SIGReg weight tried lowered sample link AUC, and more weight lowered it
  more. The same runs kept the spectrum much flatter.
- The statistic is multiplied by N, so one `λ` is a different weight at
  batch 4 and at batch 512. The fixture rows and the synthetic rows are not
  the same setting.
- The synthetic graph is one seed and one generator. It is a sanity check.

So: SIGReg trades cosine link AUC for a flatter spectrum on the larger graph.
It stays out of the default loss (`sigreg_lambda = 0`) because the gate for
this task is link AUC. The cost is visible in the last column: without it the
first singular direction holds 0.894 of the centred energy on the synthetic
graph. LeJEPA's own argument says that hurts linear probes, and linear probes
are the hospital bar. That is an open risk, not a solved one.

The unwhitened paper statistic is still computed and reported as a
diagnostic. With `sigreg_lambda > 0` the loss is a hybrid of a link loss and
SIGReg. It is not the LeJEPA objective, whose other term is view invariance,
and it is below the paper's batch ≥128 regime on the fixture.

## Attempt 1: history before `t` only. Failed.

The first objective followed TGAT §3.2 literally: embed each node at the edge
time from its edges strictly before that time, score, and sample negatives at
the same time. Message rows carried the gap `t − t_j`.

- Doubled fixture, seed 42: link AUC 0.3156 → 0.8311. Seeds 42–57: trained
  mean 0.8314, 15 of 16 beat their own init.
- Synthetic graph (20,000 patients, 50 hospitals, 500 codes, each patient one
  `HAS_H` edge then three `HAS_CODE` edges within three hours; 80,000 edges;
  batch 512, one epoch, 157 steps): the training link loss fell to 0.3073
  against 2.1972 at chance, and sample link AUC went 0.4900 → **0.0204**.
  Cosine margin −1.4126, top singular energy 0.935.

The fixture passed and the model was wrong. What I think happened (inferred
from the numbers, not separately tested):

- Training embedded a patient with the history it had at the edge time, which
  is empty or nearly empty, because all of a patient's edges fall within three
  hours. Sampled negative patients were embedded at that same time and mostly
  had their full history. "Has no history yet" separated true subjects from
  negatives without using identity.
- The harness embeds every node with all of its edges. No patient looks like
  that in training when it is the subject of an edge. The evaluated embeddings
  were out of distribution and came out anti-aligned.

I expect hospital admissions to cluster in time the same way. That is an
expectation; nothing was measured on hospital data. TGAT and TGN evaluate at the edge time with negatives at
the same time, so their protocol does not expose it. This harness does.

## Objective (attempt 2, current)

Order of work, for the record: after attempt 1 failed, the loss was changed
and measured first and this section was rewritten afterwards. The first
objective was documented before any edit; this one was not.

Masked-edge completion with one embedding function for training and
evaluation. For each edge `(s, r, o, t)`:

1. **Typed, timed neighbourhood** (TGAT Eq. 7 rows; TGN Eqs. 10–11). Sample
   `k` incident edges of the node uniformly. Each contributes
   `W1[e_j ‖ rel(r_j, direction) ‖ Φ(t_j)]`, and
   `z = W2[e_v ‖ ReLU(mean_j …)]`. `e_v` is the hash codebook row, or the
   frozen BGE row for an ontology node. While an edge is scored, its subject
   does not see its object among its neighbours and the object does not see
   the subject. My departures from the papers: context is not restricted to
   edges before `t`; the time feature is the neighbour edge's own normalized
   time, not a gap; mean instead of sum; a node with no visible neighbour gets
   a zero aggregate.
2. **Typed temporal score** (TNTComplEx Eq. 6, DistMult).
   `score = ⟨ẑ_s ⊙ w(r, t), ẑ_o⟩ / τ`, with `ẑ` L2-normalized and
   `w(r, t) = softplus(a_r + b_r ⊙ T(t))`, where `T(t)` is a linear map of
   Fourier features of the edge's normalized time. This is where the
   timestamp of the target edge enters. My changes to the paper form: real
   instead of complex, Fourier features instead of a timestamp table,
   unit-norm embeddings, and positive weights. Positive weights keep the
   trained score a positively weighted cosine, so raising it for an edge
   cannot be done by anti-aligning the two embeddings.
3. **Loss** (TNTComplEx Eq. 2 and §3 reciprocal relations; TGAT Eq. 8 for
   sampled negative nodes). Softmax cross-entropy of the true object against
   `Q` sampled nodes, and of the true subject against `Q` sampled nodes; the
   loss is the mean of the two. Sampling instead of the full softmax is an
   approximation. Sampled nodes that are the anchor or a true neighbour of it
   are masked out. With no candidate masked, the loss at chance is
   `ln(1 + Q)`.

This is completion, as in TNTComplEx, not forecasting. A node's context
includes edges later than the one being scored. It does not support a claim
about predicting future edges.

Parameters: the node codebook, a relation codebook with `2 × relation_buckets`
rows (forward and inverse), two linear maps, 8 time frequencies, and the two
score tables with `relation_buckets` rows. None is sized by `num_nodes`.
Predicates are hashed into buckets, so the count does not depend on the
predicate vocabulary either. Measured: 2,150,432 bytes at 5, 10, 65, 85 and
20,550 nodes.

The symmetric diagonal score cannot tell `(s, r, o)` from `(o, r, s)`. Edge
direction enters only through the forward/inverse relation rows in the
messages.

## Metric

The gate is the existing harness, unchanged in what it measures:
`link_auc` in `event_jepa_cube/v7_quality.py` on the doubled hospital fixture,
init against trained, same run. Cosine margin and effective rank are reported
next to it.

What that number is, measured by dumping the 15 triples it scores for config
seed 42:

- The fixture is bipartite: patients on one side, `HOSP/h1` and `CODE_A` on
  the other. Edges are stored `a < b` and the two hubs sort first, so the
  anchor of every scored pair is a hub.
- `CODE_A` is adjacent to all 8 patients. Its only valid negative is `h1`.
  `h1` is adjacent to 7 patients. Its valid negatives are `CODE_A` and `p3`.
- The redraw loop gives up after `n_nodes` tries. For seed 42, 4 of the 15
  "negatives" are true neighbours of the anchor (`h1–x3`, `CODE_A–p2` twice,
  `CODE_A–x4`). Each of those is the cosine of a true edge, so this AUC is
  strictly below 1 for seed 42 whatever the embeddings are.
- The edges scored are the edges trained on. This is a fit check on 15 edges,
  not a held-out test. It is coarse: one swapped pair moves it by 1/225.

So on this fixture `link_auc` asks whether `cos(hub, patient)` beats
`cos(CODE_A, h1)` and `cos(h1, p3)`. I did not change the metric. Harness
edits are plumbing only: it calls `V7Trainer.embed_eval` for embeddings,
because the encoder's forward signature changed, and its docstring now says
what each number is.

## Why this objective can move this metric

- The harness compares a hub's cosine to its patients against its cosine to
  the other hub and to a non-adjacent patient. The subject-side softmax trains
  those comparisons: for `(?, HAS_H, h1)` the true patient competes with
  sampled non-neighbours of `h1`.
- Both hubs aggregate the same patient set. Typed messages (`HAS_H` inverse
  rows for `h1`, `HAS_CODE` inverse rows for `CODE_A`) let the two hub
  embeddings differ.
- The score is a positively weighted cosine of the embeddings the harness
  takes the plain cosine of, and those embeddings come from the same function
  in training and in evaluation, apart from the one hidden edge.

None of the three was isolated by an ablation. They are the reasons the
objective was chosen, and the measurement below is the only evidence.

## Results

Command: `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m event_jepa_cube.v7_quality`.
Doubled fixture, 10 nodes, 15 edges, seed 42, batch 4, 50 epochs (200 AdamW
steps), `sigreg_lambda = 0`.

| | init | trained |
| --- | ---: | ---: |
| link AUC | 0.30666667 | 0.83555556 |
| cosine margin | −0.13020568 | 0.31533539 |
| effective rank | 8.18660069 | 8.20521927 |
| top singular energy | 0.22920385 | 0.39591852 |
| SIGReg diagnostic | 2.73853207 | 0.70475948 |
| parameter bytes | 2150432 | 2150432 |

That table is the in-sample run from before the holdout. On the holdout, the same 50 passes memorize the 12 training edges: the scored pair's margin is positive at epoch 2 and negative by epoch 11. The epoch loop now stops after at least 3 passes once the mean link loss of a pass is under 5% of `ln(1+Q)`.

Trained beats init on the gate. Read it with these:

- Seed 42's init AUC is below chance. The comparison is easier than it looks.
  Across seeds 42–57 the init mean is 0.4678 and the trained mean is 0.8789
  (min 0.7089, max 0.9911). All 16 beat their own init.
- The old encoder's init on this fixture was 0.61777778. The trained 0.8356 is
  above that too.
- More steps do not help monotonically. One epoch (4 steps): trained mean
  0.7797, 15 of 16 beat init. 200 epochs: mean 0.8225, min 0.5356. 50 epochs
  was set before the sweep and left alone.
- Synthetic graph, 2048-edge sample, one epoch at batch 512: 0.4898 → 0.7823,
  link loss 1.1296 against 2.1972 at chance. In that sample the anchor is a
  patient and the negative is a uniformly drawn node, which is almost always
  another patient, so node type alone explains part of that number.
- Effective rank fell from 26.28 to 14.90 and top singular energy rose from
  0.119 to 0.894 on the synthetic graph. The embedding is close to one
  dominant direction there.

## What this does not address

- **Probes.** The hospital bar is Glosa AUC and LOS MAE. V5 showed a link
  loss added beside temporal lookahead lowered both. Here the link loss is the
  only loss, which removes the conflict between two objectives but not the
  possibility that link structure is the wrong thing to learn for those
  probes. Nothing here measures it. Link AUC on a 10-node fixture is not
  evidence about Glosa AUC.
- **Held-out edges.** Every link number above is on edges the model trained
  on.
- **Forecasting.** See the objective section.
- **Hospital data.** Nothing was run on GHO-BRADESCO. The Bradesco
  checkpoints were not touched, and the old `encoder.pt` files hold the old
  module's keys and will not load into this encoder.
- **GPU utilization.** Neighbour sampling moved from a Python LCG loop to
  tensor integer hashing, and the graph tensors move to the training device.
  On this Mac's CPU the synthetic run did about 20 steps per second at batch
  512. I cannot measure L4 utilization locally and do not claim it is fixed.
- **Bit-identical Mac/L4 fixture numbers.** The hand-written sequential
  float32 epoch implemented the old loss. It is removed. Fixture and hospital
  graphs run the same torch code and the same objective, and fixture numbers
  may differ in late digits between machines. The trainer no longer prints a
  `sigreg_statistic=` claim line. `3.171595` describes the withdrawn objective
  only.

## Before any GPU run

1. Add a held-out edge split and type-matched negatives to the harness, and
   fix its redraw guard. The current number can be raised by node type alone.
2. Decide the spectrum question on the probe suite, not on link AUC: `λ = 0`
   gives the best link AUC and the most concentrated spectrum.
3. Gate a Bradesco run on the probe suite in `docs/SOTA_2026.md`.

## Held-out link AUC

The Results table scores edges the model trained on. That is not the harness anymore.

Before training, `holdout_edge_index` holds out the nearest 20% of edges, `(2 * n + 5) // 10`, with at least one edge on each side when `n > 1`. Rank is `_mix64` of the edge index and `V7Config.seed`. On the doubled fixture, seed 42, that is 3 of 15 edges. The loss walks only the other 12. Neighbor draws read that training CSR, so a held-out edge is not encoder context on a training step. A sampled training negative that hits any observed edge, including a held-out one, is masked and is not trained as a non-edge.

`link_auc` scores only the held-out edges. The negative prefers the true object's type: the token before `/` or `_` (`HOSP` from `HOSP/p1` and from `HOSP/h1`, `CODE` from `CODE_A`). Every id on this fixture parses, so the preference is used. An id with neither delimiter is untyped; that object is drawn with no type preference. A draw that is still the anchor or a true neighbor is dropped, not scored. `CODE_A` is the only `CODE` node, so the two held-out edges into it have no legal negative (`n_dropped=2`). The one scored edge is `(HOSP/p2, HOSP/h1)`.

Doubled fixture, seed 42, 50 epochs, measured by `tests/test_v7_quality.py` on this run:

| | init | trained |
| --- | ---: | ---: |
| held-out link AUC | 0.0 | 0.0 |
| scored negatives | 1 | 1 |
| positive cosine | −0.01332912 | −0.38135254 |
| negative cosine | 0.28141037 | −0.13420117 |

Trained does not beat init. Both AUCs are 0 because that one positive cosine stays below its negative. Parameter bytes stay 2,150,432. This is not a hospital-probe result.
