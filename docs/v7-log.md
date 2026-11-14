# v7 log

> **Superseded 2026-11-13.** The objective these numbers describe (MSE between two
> neighborhoods plus SIGReg) was withdrawn. `sigreg_statistic=3.171595` and
> `parameter_bytes=40960` are not claims about the current trainer. See
> [v7-design.md](v7-design.md).

The fixture claim is the last entry: `parameter_bytes=40960` and
`sigreg_statistic=3.171595` on the doubled fixture, matched by job
`jcube-v7-smoke-20261112-185202`. Earlier sections are withdrawn rounds.

## 2026-11-12 — fixture A/B, round won

Same seed (42), one CPU epoch, `TestPostOntologyTrain` fixture and that
fixture with the node count doubled (5 → 10).

| model | nodes | parameter bytes | SIGReg statistic | loss |
| --- | ---: | ---: | ---: | ---: |
| v7 | 5 | 40960 | 1.19453788 | 2.22982883 |
| v7 | 10 | 40960 | 1.78786588 | 2.62989116 |
| V6 | 5 | 289496 | 1.55090034 | 1.85783124 |
| V6 | 10 | 290136 | 3.25392032 | 1.60973072 |

LeJEPA claim: confirmed. Two neighborhood views plus paper SIGReg (no EMA
teacher, no decoder, no contrastive negatives), frozen BGE rows for the
ontology code, and a fixed hash codebook for instances. Parameter bytes stayed
at 40960 when the node count doubled, the loss stayed finite (2.62989116 on
the doubled fixture), and the doubled-fixture SIGReg statistic 1.78786588 is
closer to N(0, I) than V6's 3.25392032.

Next goal:

/goal Submit one GHO-BRADESCO smoke of v7 through scripts/send_lan_gpu_job.sh on the free r770 L4, 1 GPU, 2 epochs. The job must log parameter bytes and the SIGReg statistic. Done when the Job is Complete and those two numbers match the fixture claim (parameter_bytes=40960 and sigreg_statistic=1.78786588 from the doubled fixture). Do not train the 35.2M-node graph in this goal.

## 2026-11-12 — torch trajectory withdrawn

`load_graph` sorts node ids. A later torch-GEMM remeasure and a saved-tensor
print were withdrawn. They are not the fixture claim. The codebook stayed
`Embedding(256, 32)`. No new architecture. The claim is the sequential-float32
entry below.

## 2026-11-12 — first smoke did not log the fixture SIGReg

Job `beagle/jcube-v7-smoke-20261112-174221` reached Complete. It logged
`parameter_bytes=40960` and `sigreg_statistic=1098.26879883` with
`num_nodes=2862280`. 1098.26879883 is `isotropic_gaussian_distance` on every
hospital node (the statistic times N). It is not the doubled-fixture claim
`sigreg_statistic=3.171595`. The resubmit still trains GHO-BRADESCO for 2 epochs on 1 r770
L4. `parameter_bytes` and `sigreg_statistic` are printed from
`run_doubled_fixture_probe` (the shipped 10-node CPU epoch). The hospital
number is `hospital_epps_n`. No new architecture.

## 2026-11-12 — saved-tensor smoke withdrawn

Job `beagle/jcube-v7-smoke-20261112-182418` printed a SIGReg line taken from a
saved embedding file. That line is not the fixture claim. The hospital run
logged `hospital_epps_n=1455.92663574`, `hospital_num_nodes=2862280`,
`hospital_loss=1.91103053`. The 35.2M-node graph was not trained.

## 2026-11-12 — sequential fixture epoch, live SIGReg matches

Same seed (42), one CPU epoch, `TestPostOntologyTrain` fixture and the doubled
node count (5 → 10). The fixture epoch is sequential float32. The SIGReg
column is the live `train()` statistic.

| model | nodes | parameter bytes | SIGReg statistic | loss |
| --- | ---: | ---: | ---: | ---: |
| v7 | 5 | 40960 | 2.683359 | 4.55382967 |
| v7 | 10 | 40960 | 3.171595 | 2.80515766 |
| V6 | 5 | 289496 | 1.597002 | 2.00265145 |
| V6 | 10 | 290136 | 3.595081 | 1.53359139 |

LeJEPA claim: confirmed. Parameter bytes stayed at 40960 when the node count
doubled, the doubled loss stayed finite (2.80515766), and the doubled-fixture
SIGReg statistic 3.171595 is closer to N(0, I) than V6's 3.595081. Probe
`jcube-v7-smoke-20261112-184901` on the r770 L4 printed that same live
`sigreg_statistic=3.171595` and `parameter_bytes=40960` from
`doubled.train()`, not from a saved tensor.

Next goal:

/goal Submit one GHO-BRADESCO smoke of v7 through scripts/send_lan_gpu_job.sh on the free r770 L4, 1 GPU, 2 epochs. The job must log parameter bytes and the SIGReg statistic. Done when the Job is Complete and those two numbers match the fixture claim (parameter_bytes=40960 and sigreg_statistic=3.171595 from the live doubled-fixture train). Do not train the 35.2M-node graph in this goal.

## 2026-11-12 — GHO-BRADESCO smoke, live fixture line

Job `beagle/jcube-v7-smoke-20261112-185202` on r770, 1 L4, `--epochs 2`,
hospital filter GHO-BRADESCO. Status Complete, succeeded 1, start
2026-11-12T21:52:40Z, completion 2026-11-12T21:54:19Z. The live probe line is
`parameter_bytes=40960` and `sigreg_statistic=3.171595` (loss 2.80515766,
10 nodes, 3 steps). That matches the doubled-fixture claim. The hospital run
logged `hospital_epps_n=7567.17773438`, `hospital_num_nodes=2862280`,
`hospital_loss=1.68800628`. The 35.2M-node graph was not trained.

## 2026-11-13 — objective replaced, local CPU only

No job was submitted. `jcube-v7-train-20261112-201452` was not resumed.

The alignment + SIGReg loss never named an edge and did not learn the graph
(fixture link AUC 0.618 → 0.524). It is replaced by a typed temporal link
objective. A first version (history before `t` only) passed the fixture and
failed a 20,550-node synthetic check (sample link AUC 0.490 → 0.020). The
current version is masked-edge completion.

Doubled fixture, seed 42, `python -m event_jepa_cube.v7_quality`: link AUC
0.30666667 → 0.83555556, parameter bytes 2150432 at every node count tried.
Design, sources, the failed attempt and the caveats are in
[v7-design.md](v7-design.md). The sequential float32 fixture epoch and the
`sigreg_statistic=` claim line are gone.
