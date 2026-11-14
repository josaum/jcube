# v7 encoder quality

> **Superseded 2026-11-13.** The objective these numbers describe (MSE between two
> neighborhoods plus SIGReg) was withdrawn. `sigreg_statistic=3.171595` and
> `parameter_bytes=40960` are not claims about the current trainer. See
> [v7-design.md](v7-design.md).

The GHO-BRADESCO smoke (`jcube-v7-smoke-20261112-185202`) logged
`hospital_loss=1.68800628` and `hospital_epps_n=7567.17773438` on
2,862,280 nodes, then exited. The artifact directory has the ontology BGE
cache and the fixture tables. It has no encoder file, so that hospital run
cannot be scored again.

The harness in `event_jepa_cube/v7_quality.py` scores a live trainer:

- `alignment_mse` is the gap between two fresh neighborhoods of the same seeds.
- `sigreg_statistic` is the sliced Epps-Pulley distance to N(0, I).
  `sigreg_per_node` divides by the row count.
- `link_auc` is the chance a true edge outranks a non-edge in cosine. 0.5 is chance.
- `effective_rank` and `top_singular_energy` are collapse checks.

Run it on the doubled `TestPostOntologyTrain` fixture (10 nodes, one epoch,
seed 42), which is the sequential epoch the smoke probe reproduced:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m event_jepa_cube.v7_quality
```

Measured on this machine, init against that one epoch:

| | init | trained |
| --- | ---: | ---: |
| parameter bytes | 40960 | 40960 |
| SIGReg statistic | 1.753482 | 3.171595 |
| SIGReg per node | 0.175348 | 0.317160 |
| alignment MSE | 0.053944 | 0.055038 |
| effective rank | 8.082280 | 8.246650 |
| top singular energy | 0.269296 | 0.258316 |
| link AUC (15 edges) | 0.617778 | 0.524444 |
| cosine margin | 0.085861 | 0.028868 |

The trained SIGReg statistic matches the smoke probe (`3.171595`). On this
fixture the epoch does not improve the quality checks against its own
initialization. The Gaussian distance gets larger, view alignment stays about
0.05, and link AUC moves from 0.62 toward chance. The cloud does not
collapse: effective rank stays near 8 out of a ceiling of 10, and the leading
singular component holds about a quarter of the energy.

Later hospital runs write `encoder.pt` next to the BGE cache (codebook, mix,
and the frozen ontology buffer). The 35.2M-node graph was not trained.

`jcube-v7-smoke-20261112-194828` completed on the r770 L4 and wrote
`/orangefs/beagle-memory-lab/jcube/artifacts/tkg-v7-smoke-GHO-BRADESCO/encoder.pt`
(247129 bytes). The live fixture line was again
`parameter_bytes=40960 sigreg_statistic=3.171595 loss=2.80515766`.
Hospital scalars matched the earlier L4 smoke:
`hospital_epps_n=7567.17773438`, `hospital_loss=1.68800628`,
`hospital_num_nodes=2862280`, `hospital_parameter_bytes=40960`.
This job is a new train on the same image. The sample scorer did not embed
all 2,862,280 nodes. It scored 2048 edges and 5074 rows:

| sample key | value |
| --- | ---: |
| parameter bytes | 40960 |
| rows / graph nodes | 5074 / 2862280 |
| SIGReg statistic | 33.198601 |
| SIGReg per node | 0.006543 |
| alignment MSE | 0.062547 |
| effective rank | 23.234301 |
| top singular energy | 0.181192 |
| link AUC | 0.527330 |
| cosine margin | 0.031677 |

Link AUC on that sample is near chance. Effective rank 23 of a ceiling of 32
is the collapse check, and the leading singular component holds about 18% of
the energy. The sample SIGReg is the statistic on those 5074 rows. It is not
the fixture claim and it is not `hospital_epps_n`.
