# v7 vs V6 on the TestPostOntologyTrain fixture

> **Superseded 2026-11-13.** The objective these numbers describe (MSE between two
> neighborhoods plus SIGReg) was withdrawn. `sigreg_statistic=3.171595` and
> `parameter_bytes=40960` are not claims about the current trainer. See
> [v7-design.md](v7-design.md).

One epoch, CPU, seed 42. The graph is the five-edge hospital fixture from
`TestPostOntologyTrain`. The doubled graph adds five instance patients and
keeps the single matched ontology code (`CODE_A`), so the node count goes
from 5 to 10.

The SIGReg column is `isotropic_gaussian_distance` in
`event_jepa_cube/scale_pipeline_v7.py`: sliced Epps-Pulley distance to
N(0, I), 64 directions, seed 42, no whitening. The same function scores v7's
one-vector-per-node embeddings and `V6Trainer.node_emb.weight`. It is not
V6's weak-covariance training term. The loss column is each trainer's own
final training loss (v7: view alignment + SIGReg; V6: dense lookahead + weak
SIGReg). Those two losses are not compared.

Parameter bytes count unique `nn.Parameter` storage after init
(`numel * element_size`). v7 counts `LeJEPAEncoder` only. V6 also counts the
EMA target encoder, which is why the byte total is larger than the "trainable"
line V6 prints.

| model | nodes | parameter bytes | SIGReg statistic | loss |
| --- | ---: | ---: | ---: | ---: |
| v7 | 5 | 40960 | 2.683359 | 4.55382967 |
| v7 | 10 | 40960 | 3.171595 | 2.80515766 |
| V6 | 5 | 289496 | 1.597002 | 2.00265145 |
| V6 | 10 | 290136 | 3.595081 | 1.53359139 |

v7 parameter bytes stay at 40960 when the node count doubles (codebook 256 x
32 plus one 64-to-32 map, fp32). V6 grows by 640 bytes, which is the five
added `nn.Embedding` rows at dim 32. Both losses are finite. On the doubled
fixture, v7's SIGReg statistic 3.171595 is closer to the isotropic Gaussian
than V6's 3.595081.

Node ids are sorted before indexing. Graphs of at most 64 nodes train in
sequential float32 (hash, neighborhood mix, alignment, Adam, and Epps-Pulley),
so the live `doubled.train()` statistic does not depend on torch GEMM. SIGReg
is printed to 6 decimals (`format_sigreg`). The r770 probe
`jcube-v7-smoke-20261112-184901` printed the same live line:
`parameter_bytes=40960` and `sigreg_statistic=3.171595`.

Fixture claim the GHO-BRADESCO smoke must meet: `parameter_bytes=40960` and
`sigreg_statistic=3.171595`. Both numbers are `format_sigreg` of the live
doubled-fixture `train()` result inside `run_doubled_fixture_probe`. They are
not loaded from a saved embedding file. The hospital graph is a different
measurement: Epps-Pulley multiplies by N, so its statistic is logged as
`hospital_epps_n` and is not the fixture claim.
