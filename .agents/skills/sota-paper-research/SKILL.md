---
name: sota-paper-research
description: "Conducts state-of-the-art literature reviews using the Keshav 3-Pass protocol, Five Cs evaluation, verbatim-reading provenance, BibTeX/DOI ledger hygiene, and Paper-to-Benchmark Spike bridging aligned with JCube docs/SOTA_2026.md, docs/research/SOTA_LITERATURE.md, and paper/*.bib. Use when evaluating academic papers or preprints. Do not use for internal engineering spikes or throwaway experiments (use hypothesis-and-discovery instead)."
---

# State-of-the-Art (SOTA) Paper Research

Evaluate ML, EVT, normalizing flow, JEPA, and systems literature with reproducible scientific rigor before any paper claim influences `event_jepa_cube/`, `rust/src/`, or `lean/TailFlow/`.

## When to Use / When Not to Use

- **Use this skill when**:
  - Triaging, critiquing, or comparing an academic paper, arXiv preprint, or official reference repository for potential adoption in `josaum/jcube`.
  - Updating `docs/research/SOTA_LITERATURE.md` or auditing citations in `paper/tailflow_references.bib`, `paper/references.bib`, or `paper/streaming_evt_references.bib`.
  - Designing a Paper-to-Benchmark Spike bridge to test a published method against JCube's deterministic baselines.
- **Do not use this skill when**:
  - Running internal engineering experiments, hypotheses, or throwaway spikes — use `/hypothesis-and-discovery`.
  - Authoring an architectural RFC or MADR ADR after a method is validated — use `/swe-problem-structuring` or `/adr-and-evolution`.

## Step-by-Step Protocol

### Step 1 — Execute Keshav's 3-Pass Protocol & Five Cs

Never read every paper linearly from page 1 to the appendix. Gate effort by pass depth:

1. **Pass 1 (5–10 min — Triage & Five Cs)**:
   - Read title, abstract, introduction, section/subsection headings, conclusions, and scan references.
   - Answer all **Five Cs**:
     - **Category**: What type of paper (theory, system, benchmark, survey, empirical study)?
     - **Context**: Which prior papers/baselines does it build on or challenge?
     - **Correctness**: Do the stated assumptions, derivations, and experimental setups look sound?
     - **Contributions**: What are the concrete claimed deltas over prior art?
     - **Clarity**: Is the paper clearly written and reproducible from the text?
   - **Decision Gate**: Stop and record `Deliberately Reject` or `Watch` in `docs/research/SOTA_LITERATURE.md`, OR advance to Pass 2.
2. **Pass 2 (~1 hr — Comprehension)**:
   - Read body carefully; examine every figure, table, axis, error bar, and ablation; mark unread key citations; skip detailed proofs.
   - Summarize the core mechanism and check whether benchmark wins rely on compute scale, data leakage, or weak baselines.
   - **Decision Gate**: Stop, OR advance to Pass 3 (**mandatory** before any adoption candidate moves to a spike or code).
3. **Pass 3 (4–5 hrs — Virtual Re-Implementation & Paper-vs-Code Audit)**:
   - Mentally re-implement the algorithm from stated assumptions; expose hidden assumptions, unstated hyperparameters, numerical stability traps, and hardware/memory requirements.
   - **Check official reference code verbatim** whenever available. Honor JCube's precedent in `docs/v7-design.md`, which read LeJEPA's `lejepa/univariate/epps_pulley.py` verbatim and caught a concrete **paper-vs-code discrepancy** (paper specified $\exp(-t^2/\sigma^2)$ on $[-5, 5]$, whereas official code used $\exp(-t^2/2)$ on $[0, 3]$ with 17 knots and $\times N$).

### Step 2 — Enforce Verbatim-Reading Provenance (Zero Fabricated Claims)

Modeled directly on `docs/v7-design.md` (*"Each item says how it was read. 'Verbatim' means the text or code was read directly. Anything else is marked."*), tag every technical claim, equation, or metric with exact provenance:

- `[VERBATIM: <source> §/Eq./file:line]` — primary paper text, PDF/HTML section, or official code read directly.
- `[SUMMARY-ONLY: <source>]` — seen only through an abstract, secondary summary, or blog post (**MUST NOT** be treated as verified equation truth or used to justify adoption).
- `[UNVERIFIED]` — corrupted rendering (e.g., ambiguous sign in ar5iv HTML) or missing appendix/code.

Never invent DOIs, arXiv IDs, equation numbers, or benchmark metrics.

### Step 3 — Complete Paper Critique Card & BibTeX/DOI Ledger

1. Load [Paper Critique Card & BibTeX Reference](references/paper-critique-template.md) and fill out the structured critique card.
2. Record synthesis in `docs/research/SOTA_LITERATURE.md` (preserving `docs/SOTA_2026.md` as its dated historical snapshot — never silently rewriting historical records).
3. Explicitly record **Deliberately Rejected** papers with repo-grounded rationale (continuing `docs/SOTA_2026.md`'s precedent rejecting SG-JEPA's InfoNCE because `docs/V5_POSTMORTEM.md` proved auxiliary contrastive/reconstruction objectives degraded V5 epoch-2 downstream probes).
4. Audit BibTeX hygiene across JCube's three bibliography files (`paper/tailflow_references.bib`, `paper/references.bib`, `paper/streaming_evt_references.bib`):
   - Enforce consistent `<firstauthor><year><keyword>` citekeys (avoiding cross-file alias drift such as `siffer2017spot` vs `siffer2017anomaly` for the same paper).
   - Include canonical `doi` or `eprint` + `archivePrefix = {arXiv}` on every new or edited entry.

### Step 4 — Bridge to a Paper-to-Benchmark Spike

- **Hard Rule**: Never adopt a published method directly into production `event_jepa_cube/` or `rust/src/` on paper claims alone.
- Translate every `Adopt via Spike` candidate into a falsifiable `HYP-NNN` hypothesis and seeded micro-benchmark via `/hypothesis-and-discovery`.
- Explicitly separate **library-scale synthetic A/B evidence** (e.g., `examples/bijepa_ab_benchmark.py`, `examples/representation_gap_experiments.py`) from **production downstream probe evidence** (e.g., hospital TKG Glosa AUC, LOS MAE) — never claim synthetic wins prove production wins.
- For an independent read-only audit of provenance, assumptions, and negative-result conflicts, delegate to `.agents/agents/research-synthesizer.md`.

## Reference Material

- Read [Paper Critique Card & BibTeX Reference](references/paper-critique-template.md) whenever writing a Paper Critique Card, formatting BibTeX entries for `paper/*.bib`, or bridging a paper to a benchmark spike.

## Verification Checklist

- [ ] Achieved Keshav Pass depth (`Pass 1`, `Pass 2`, or `Pass 3`) is explicitly declared (`Pass 3` required for adoption candidates).
- [ ] All Five Cs (*Category, Context, Correctness, Contributions, Clarity*) are answered.
- [ ] Every equation, metric, and claim carries `[VERBATIM: ...]`, `[SUMMARY-ONLY: ...]`, or `[UNVERIFIED]` provenance.
- [ ] Explicit vs hidden assumptions, limitations, compute/data requirements, and paper-vs-code deltas are documented.
- [ ] DOI / arXiv ID and canonical citekey are verified against `paper/*.bib` without duplicate alias drift.
- [ ] Adoption candidates are bridged to a falsifiable `HYP-NNN` spike; rejections document concrete rationale and revisit conditions.

## Anti-Patterns

- **Abstract-Driven Adoption**: Implementing a method from a blog summary or abstract without Pass 3 assumption and code verification.
- **Unattributed Magic Constants**: Copying paper hyperparameters into code without citing exact `[VERBATIM]` equation/code provenance.
- **Synthetic-to-Production Extrapolation**: Treating a 5-seed synthetic win as proof of production hospital-TKG improvement.
- **Silent Rejection**: Discarding a paper in chat without logging `Deliberately Reject` + rationale in `docs/research/SOTA_LITERATURE.md`.

## Cross-Skill & Governance Handoffs

- Independent read-only literature audit → `.agents/agents/research-synthesizer.md` subagent.
- Seeded benchmark spike & `HYP-NNN` execution → `/hypothesis-and-discovery` (`docs/research/HYPOTHESES_AND_DISCOVERIES.md`).
- Validated production design RFC → `/swe-problem-structuring`.
- Immutable adoption ADR & Lean/invariant updates → `/adr-and-evolution`.
