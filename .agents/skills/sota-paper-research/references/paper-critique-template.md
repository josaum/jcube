# Paper Critique Card & BibTeX Reference (JCube)

Copy-paste templates for rigorous SOTA literature triage, verbatim reading provenance, BibTeX/DOI hygiene across `paper/*.bib`, and Paper-to-Benchmark Spike handoffs.

---

## 1. Copy-Paste Paper Critique Card

```markdown
## Paper Critique: <Short Title> (`<citekey>`)

- **Citation**: <Authors> (<Year>). *<Full Title>*. <Venue / arXiv:YYMM.NNNNNvN>.
- **Identifiers**: DOI `<10.xxxx/... | N/A>` | arXiv `<YYMM.NNNNNvN | N/A>` | Code `<URL | None>`
- **Keshav Pass Depth**: `Pass 1` | `Pass 2` | `Pass 3`
- **JCube Status Decision**: `Adopt via Spike (HYP-NNN)` | `Watch` | `Deliberately Reject`
- **Target JCube Area**: `<TailFlow | HyperTailFlow | EVT | Event-JEPA-Cube | Rust Kernels | Lean Proofs>`

### 1. Reading Provenance Matrix (Mandatory — `docs/v7-design.md` Standard)

| Artifact | Format (PDF / HTML / ar5iv / Code) | Read Verbatim | Summary-Only / Unread / Caveats |
| :--- | :--- | :--- | :--- |
| Main Paper | <e.g., arXiv HTML v3> | <e.g., §§1–6, Eqs. 3–9> | <e.g., Appendices A–C unread> |
| Official Code | <e.g., `repo/path/file.py` @ commit> | <e.g., L1–L120 verbatim> | <e.g., Training scripts unread> |
| Secondary Notes | <e.g., Blog / abstract only> | None | `[SUMMARY-ONLY]` — not used for equations |

### 2. Keshav Five Cs Assessment

- **Category**: <Theory / System / Algorithm / Benchmark / Survey>
- **Context**: <Exact prior methods it builds on or competes with; relation to `docs/SOTA_2026.md`>
- **Correctness**: <Soundness of assumptions, proofs, splits, baselines; flag any lookahead or metric flaws>
- **Contributions**: <2–4 concrete verifiable contributions tagged `[VERBATIM]` or `[SUMMARY-ONLY]`>
- **Clarity**: <Clarity of equations, notation, and implementation details>

### 3. Core Mechanism & Key Equations (Pass 2 / Pass 3)
- <Concise summary of algorithm/estimator with exact `[VERBATIM: §/Eq./file:line]` tags.>

### 4. Explicit vs. Hidden Assumptions & Paper-vs-Code Discrepancies (Mandatory for Pass 3)
- **Explicit Assumptions**: <e.g., finite variance, i.i.d. sampling, stationary temporal intervals>
- **Hidden / Unstated Assumptions**: <e.g., light tails, balanced classes, GPU memory scale, specific init>
- **Paper-vs-Code Discrepancies**: <Exact differences found between text equations and official code, or `None observed` / `[UNVERIFIED — no official code]`>

### 5. Compute, Data & Hardware Requirements
- **Compute / Hardware**: <e.g., 8×A100 vs laptop CPU; compatibility with JCube zero-`torch` runtime>
- **Data Scale & Structure**: <Sample size, graph scale, temporal granularity, heavy-tail behavior>

### 6. Limitations, Failure Modes & Reproducibility
- **Known Limitations / Failure Modes**: <When does it break, collapse, or violate causal/EVT bounds?>
- **Reproducibility Rating**: `High (code + seeds + public data)` | `Medium (code only)` | `Low (closed/under-specified)`
- **Conflict Check Against Prior JCube Negative Results**: <Cross-check `docs/V5_POSTMORTEM.md`, `docs/v7-design.md`, `docs/v7-log.md`, `docs/research/HYPOTHESES_AND_DISCOVERIES.md`>

### 7. JCube Applicability & Next Action
- **If `Adopt via Spike`**: Bridge to `HYP-NNN` in `docs/research/HYPOTHESES_AND_DISCOVERIES.md`:
  - Baseline: `<exact JCube module/script, e.g., examples/bijepa_ab_benchmark.py>`
  - Scope Boundary: `<Explicitly tag Synthetic A/B vs Production Downstream Probe>`
  - Pass Threshold: `<exact metric delta, latency/memory ceiling, and timebox>`
- **If `Deliberately Reject` / `Watch`**:
  - Rationale: `<Concrete technical/invariant reason>`
  - Invalidation Condition: `<Revisit ONLY if [X] changes>`
```

---

## 2. BibTeX Hygiene & Templates (`paper/*.bib`)

JCube maintains three bibliography files:
1. `paper/tailflow_references.bib` (TailFlow & HyperTailFlow flagship preprint)
2. `paper/references.bib` (HyperPlatonic POT-JEPA companion preprint)
3. `paper/streaming_evt_references.bib` (Streaming EVT Anomaly Detection preprint)

### Hygiene Rules
- **Canonical Citekey Format**: `<firstauthor_lastname><year><short_keyword>` (lowercase ASCII, e.g., `siffer2017spot`, `durkan2019neural`, `grimshaw1993computing`).
- **No Cross-File Duplicate Aliases**: Before adding a key, search all three `.bib` files to avoid introducing split keys for the same work (e.g., the historical `siffer2017spot` vs `siffer2017anomaly` drift).
- **Mandatory Persistent Identifier**: Every entry MUST include `doi = {...}` (preferred for published venues) or `eprint = {YYMM.NNNNN}` + `archivePrefix = {arXiv}` (for preprints).

### Copy-Paste BibTeX Templates
```bibtex
@article{author2026keyword,
  author  = {Last, First and Second, Author},
  title   = {Exact Title Preserving {Proper Nouns} and {EVT}},
  journal = {Journal Name},
  year    = {2026},
  volume  = {1},
  number  = {1},
  pages   = {1--20},
  doi     = {10.xxxx/xxxxx}
}

@inproceedings{author2026conf,
  author    = {Last, First and Second, Author},
  title     = {Exact Conference Paper Title},
  booktitle = {Proceedings of the Conference Name},
  year      = {2026},
  pages     = {100--110},
  doi       = {10.xxxx/xxxxx}
}

@misc{author2026preprint,
  author        = {Last, First},
  title         = {Exact Preprint Title},
  year          = {2026},
  eprint        = {2601.00001},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

---

## 3. JCube SOTA Alignment Checklist

- [ ] Historical snapshot `docs/SOTA_2026.md` preserved intact; new living entries appended to `docs/research/SOTA_LITERATURE.md`.
- [ ] Every equation or hyperparameter checked against official code when available (`docs/v7-design.md` provenance standard).
- [ ] Synthetic benchmark claims (`examples/bijepa_ab_benchmark.py`, `examples/representation_gap_experiments.py`) strictly separated from production downstream hospital-TKG probe claims.
- [ ] Any proposed heavy-tail/bijection/causal change checks impact on `lean/TailFlow/*.lean` and `docs/engineering/INVARIANTS.md`.
