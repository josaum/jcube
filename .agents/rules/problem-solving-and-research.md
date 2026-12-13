---
trigger: model_decision
description: "Apply when structuring complex problems, designing RFCs, debugging non-trivial bugs, running research spikes or hypotheses, or reviewing state-of-the-art papers."
---

# Smart Problem Structuring, Problem Solving & Research Rigor

This rule governs how non-trivial engineering problems are framed, solved, debugged, explored via falsifiable hypotheses, and evaluated against state-of-the-art literature in `josaum/jcube`.

## 1. Smart Problem Structuring (Classify Before Acting)

- **Cynefin 5C Triage:** Classify the problem domain before committing effort:
  - *Clear:* Execute established checklists, standards, and verified commands.
  - *Complicated:* Analyze tradeoffs via a Design Doc / RFC before writing code.
  - *Complex:* Run a safe-to-fail, timeboxed spike (`HYP-NNN`) to surface emergent behavior before locking architecture.
  - *Chaotic:* Stabilize and contain blast radius first; perform root-cause analysis second.
  - *Confused (Aporetic):* Decompose into sub-problems and assign each sub-problem to its Cynefin domain.
- **SCQA + MECE + First Principles:** Frame every non-trivial proposal with **SCQA** (*Situation → Complication → Question → Answer*), decompose drivers using **MECE Issue Trees** (Mutually Exclusive, Collectively Exhaustive), and verify constraints from First Principles (math, memory/Arrow layout, ABI, complexity).
- **Google Design Docs / RFCs:** Non-trivial architectural designs MUST include: Context & Scope, Goals, **Explicit Non-Goals**, Proposed Design, **Alternatives Considered** (with steelmanned tradeoffs), and Cross-Cutting Concerns (invariants, testing, performance, migration), using **IETF RFC 2119** requirement keywords (`MUST`, `MUST NOT`, `SHOULD`, `MAY`).
- **Root-Cause Analysis (RCA):** Use **5 Whys** strictly for linear single-chain defects; use **Ishikawa (Fishbone)** diagrams or **Fault Tree Analysis (FTA)** for multi-factor distributed, Arrow/Rust FFI, or ML training failures.

## 2. Systematic Problem Solving & Scientific Debugging

- **Pólya 4-Step Discipline:** (1) *Understand* (inputs, outputs, invariants `INV-NNN`, failure bounds), (2) *Devise a plan* (vertical slice, verification oracle), (3) *Carry out* incrementally, (4) *Look back* (verify edge cases, simplify, codify lessons).
- **Scientific & Binary Search Debugging:** Never shotgun-debug. Follow five strict steps:
  1. Construct a **Minimal Reproducible Example (MRE)**.
  2. Write down a falsifiable hypothesis *before* editing code.
  3. Bisect the search space (`git bisect` on atomic history, pipeline stage bisection, or Delta Debugging on failing inputs).
  4. Change one variable at a time and observe the outcome.
  5. Prove the root cause on the MRE and lock in a permanent regression test.
- **Inversion & Steelmanning:** Ask *"What guarantees this design fails?"* before building, and articulate the strongest honest case for the best rejected alternative.
- **Walking Skeleton / Tracer Bullets:** For new cross-layer features (e.g., Rust C ABI kernel → Python ctypes wrapper → `JCUBE_REQUIRE_NATIVE=1` parity test), land a thin end-to-end vertical slice first before widening scope.

## 3. Ideas, Hypotheses, Curiosities & Discoveries (`docs/research/HYPOTHESES_AND_DISCOVERIES.md`)

- **Separate Exploration from Commitment:** Keep ideas, curiosities, and exploratory R&D in the Engineering Lab Notebook (`docs/research/HYPOTHESES_AND_DISCOVERIES.md`), distinct from committed milestone deliverables (`docs/engineering/ROADMAP_AND_MILESTONES.md`).
- **Falsifiable Hypothesis Format (`HYP-NNN`):** Every hypothesis MUST be phrased falsifiably:
  *"We believe that `[change/mechanism]` will result in `[measurable outcome]`. We will know this is true when `[metric/threshold/test]` within `[timebox/constraints]`."*
- **Timeboxed Spikes & Throwaway Isolation:** Give every spike a hard timebox (e.g., 2h–2d), a single concrete question, and isolated prototype code (never merge throwaway spike code directly into `event_jepa_cube/` or `rust/src/` without proper typing, tests, and invariant checks). Close every spike with a written verdict (`Validated`, `Falsified`, or `Inconclusive`).
- **Negative Results & Withdrawn Claims:** Explicitly log falsified hypotheses, dead ends, and retracted measurements with commit hash, seed, dataset size, and hardware (continuing JCube's `docs/v7-log.md` rigor) so future sessions never waste cycles re-running dead paths.

## 4. State-of-the-Art (SOTA) Paper Research (`docs/research/SOTA_LITERATURE.md`)

- **Keshav 3-Pass Protocol:** Evaluate papers progressively — **Pass 1** (5–10m + **Five Cs**: *Category, Context, Correctness, Contributions, Clarity*) → **Pass 2** (~1h figures, tables, assumptions) → **Pass 3** (4–5h virtual re-implementation and hidden-assumption audit for adoption candidates).
- **Verbatim Reading Provenance** (following `docs/v7-design.md`): Explicitly mark which equations, proofs, and code paths were read **verbatim** versus summarized, and record any discrepancy between paper equations and official reference code.
- **Paper-to-Benchmark Bridge:** Never adopt a technique into core JCube code from paper claims alone. Record canonical DOI/arXiv/BibTeX (`paper/*.bib`), document adopted vs. deliberately rejected rationale (following `docs/SOTA_2026.md`), and validate via a seed-controlled micro-benchmark against JCube's baseline.

## 5. On-Demand Skills & Subagent

Invoke `/swe-problem-structuring`, `/swe-problem-solving`, `/hypothesis-and-discovery`, or `/sota-paper-research`, or spawn the read-only `research-synthesizer` custom subagent (`.agents/agents/research-synthesizer.md`) for literature and hypothesis synthesis.
