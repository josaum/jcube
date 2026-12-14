"""Write the research report and a small checked-in benchmark snapshot."""

import json
import shutil

from sed11.common import ROOT

OUT = ROOT / "deliverables/Sed14"
REPO = ROOT / "jcube"


def read(name):
    return json.loads((OUT / name).read_text())


def main():
    r, health, bench, arrow = [
        read(x) for x in ("results.json", "representation-health.json", "benchmark.json", "arrow-validation.json")
    ]
    labels = {
        "ordered": "32D ordered",
        "split": "Two 16D products",
        "random": "32D randomized signs",
        "static": "No depth keys",
        "mlp": "JCube real MLP",
        "temporal": "Ordered with sequence-change loss",
    }
    table = "| Model | Selected regularizer | Chat error | WikiText error | Chat NLL |\n|---|---|---:|---:|---:|\n"
    table += (
        f"| Frozen Sed10 | — | {r['E']['models']['base']['mean']:.6f} | "
        f"{r['wiki']['models']['base']['mean']:.6f} | {r['language']['models']['base']['nll']:.6f} |\n"
    )
    for key, label in labels.items():
        reg = r["decision"]["choices"][key]["regularizer"] if key != "temporal" else "sequence change"
        score = f"{key}-{reg}" if key not in ("temporal", "mlp") else ("temporal" if key == "temporal" else "mlp-none")
        table += (
            f"| {label} | {reg} | {r['E']['models'][score]['mean']:.6f} | "
            f"{r['wiki']['models'][score]['mean']:.6f} | {r['language']['models'][key]['nll']:.6f} |\n"
        )
    reg_table = (
        "| JCube regularizer | Chat error | WikiText error | Effective rank | Mean squared feature |\n"
        "|---|---:|---:|---:|---:|\n"
    )
    for key in ("none", "norm", "weak", "sac"):
        model, wiki, z = (
            r["E"]["models"][f"ordered-{key}"],
            r["wiki"]["models"][f"ordered-{key}"],
            health["records"][key]["mean"],
        )
        reg_table += (
            f"| {key} | {model['mean']:.6f} | {wiki['mean']:.6f} | {z['effective_rank']:.2f} | "
            f"{z['mean_squared_norm_per_component']:.3f} |\n"
        )
    head_table = "| Ordered model, seed 0 | NLL | Change versus no regularizer | 95% interval |\n|---|---:|---:|---:|\n"
    head_table += f"| none | {r['language']['models']['ordered']['nll']:.6f} | — | — |\n"
    for key in ("norm", "weak", "sac"):
        rec = r["language"]["paired"][f"ordered_{key}_0_vs_ordered_nll"]
        head_table += (
            f"| {key} | {r['language']['models'][f'ordered_{key}_0']['nll']:.6f} | "
            f"{rec['mean']:+.6f} | [{rec['ci95'][0]:+.6f}, {rec['ci95'][1]:+.6f}] |\n"
        )
    primary = r["E"]["paired"]["ordered-none_vs_split-none"]
    motion = r["E"]["paired"]["temporal_vs_ordered-none"]
    state = r["language"]["paired"]["static_vs_base_nll"]
    times = bench["timings"]
    article = f"""# JCube and Cayley–Dickson latent operators

**Result.** The frozen Sed10 model remains the preferred language baseline on this test. All six selected
adapters raised reference-token loss on 192 additional chat turns. The results show useful representation and
execution properties, while leaving the advantage of a specific multiplication table unresolved.

The experiment uses JCube commit `6995123bfbfaae32d47dbcb87ce6023d82c393d7` with a frozen compressed
SmolLM2-135M-Instruct derivative. A pointwise correction reads hidden states at depths 10, 20 and 30. Training
and selection use teacher and student latent states only. Vocabulary heads enter the downstream diagnostic after
selection. No new end-to-end generation test was run.

The [isolated prototype](../../experiments/sedenion_jepa/README.md),
[next experiments](../../experiments/sedenion_jepa/NEXT.md),
[raw numbers](../benchmarks/sedenion-jepa-sed14.json) and [figure](../benchmarks/sedenion-jepa-sed14.png)
accompany this report.

## Architectures

{table}

Chat and WikiText error are mean squared state distance divided by the teacher state’s squared norm. They
average three training seeds. NLL uses one checkpoint selected using development latent error, measured in nats
per reference token. Lower is better. For each structured model the regularizer was selected by mean development
error. The no-intervention option was retained during selection. The no-key model won the structured development
comparison.

The ordered, split, random and no-key models each have 7,594 trainable scalars. They share a 32-dimensional
Cayley–Dickson encoder and decoder, a learned frame and a rank-six scalar path before final normalization.
In the split arm, **only the two
central products** operate separately on two 16-dimensional sedenions. The random arm changes signs in those
central products. The no-key arm skips them. Global key normalization is shared across the two halves. The JCube
MLP uses 7,500 scalars and different optimizer settings.

The original exploratory comparison of unregularized ordered minus unregularized split gave {
        primary["mean"] * 1e6:+.2f} × 10⁻⁶ [95% interval {primary["ci95"][0] * 1e6:+.2f}, {
        primary["ci95"][1] * 1e6:+.2f}] × 10⁻⁶ on chat.
The interval includes zero. The no-key model had lower average chat state error than ordered in all three
matched seeds. These comparisons do not establish a multiplication-specific advantage.

## Regularizers and representation health

The existing JCube `NormReg`, `WeakSIGReg` and `SACReg` were applied to 32-dimensional encoded value features
pooled across six units and positions. Their fixed loss multipliers were 0.001, 0.0001 and 0.00001. WeakSIGReg
used an eight-direction sketch. The feature statistics below use the first 64 E conversations and average three
seeds. Effective rank is the exponential entropy of the pooled covariance spectrum, with a maximum of 32. It is
not the rank of the final model representation.

{reg_table}

SACReg made the pooled spectrum more uniform in this experiment. On the previously inspected WikiText sample,
its ordered model's mean error minus the ordered no-regularizer model's error was −42.67 × 10⁻⁶ [−65.85, −23.27]
× 10⁻⁶. That is an exploratory comparison, and the SACReg model still had higher error than the frozen parent.

The following additional language comparison uses the same initialization seed for all ordered models. It was
added after the original protocol and after looking at the first language diagnostics. Intervals have no
multiplicity adjustment.

{head_table}

## Sequence-change objective

At the study baseline, `TemporalDifferenceReg` formed `(prediction - current) - (target - current)`. In exact arithmetic
the `current` terms cancel. For multi-step inputs the implementation therefore adds a weighted prediction error
for later positions. The [historical cancellation check](../../experiments/sedenion_jepa/check.py) and a [Lean
integer identity](../../experiments/sedenion_jepa/SedenionJepa.lean) demonstrate this behavior. Floating-point
roundoff can produce small differences.

The isolated candidate in `temporal.py` compares consecutive prediction changes with consecutive target changes.
A one-step window has no separate change term. A separately locked, post-protocol trial trained the ordered
model with a 0.1 weight on a teacher-normalized pair-change loss. It reduced E state error versus the
unregularized ordered model by {-motion["mean"] * 1e6:.2f} × 10⁻⁶, with paired interval [{
        motion["ci95"][0] * 1e6:+.2f}, {
        motion["ci95"][1] * 1e6:+.2f}] × 10⁻⁶ and 3/3 seed improvements. The follow-up was exploratory. Its
selected checkpoint still increased next-token loss relative to Sed10. JCube now implements consecutive changes
and uses the base loss for a single prediction position. This changes the baseline loss semantics. The
[original patch](../../experiments/sedenion_jepa/temporal-regularizer-fix.patch) remains for provenance and should
not be applied again to the corrected implementation. The recorded study was not rerun with the new semantics.

## Language and transfer

Sample E contains 192 first-turn UltraChat conversations and 48 reference answer positions each. It excludes
earlier exact prompt and answer-prefix hashes, while remaining from the same corpus. The original teacher and
student heads evaluated all 9,216 positions under reference prefixes. The selected no-key checkpoint increased
NLL by {state["mean"]:+.6f} nats [{state["ci95"][0]:+.6f}, {state["ci95"][1]:+.6f}] against Sed10. Its latent
error decreased by {-r["E"]["models"]["static-none"]["vs_base_pct"]:.2f}% across seeds, while its mean error on
the reused WikiText sample increased by {r["wiki"]["models"]["static-none"]["vs_base_pct"]:.2f}%.

The diagnostics do not establish generation quality, factuality or performance on unseen domains. Results use
one frozen parent, three seeds per training arm and one development-selected checkpoint per language arm.
Intervals resample conversations and, for state comparisons, seeds. They are exploratory and unadjusted for
multiple comparisons.

## Arrow and CPU

The prototype takes keyed Arrow fixed-size `float32[576]` vectors and uses JCube's existing Arrow-to-tensor
views. It validates nulls, non-finite values, dimensions and unique IDs. Single-chunk input shares the Arrow
buffer. Combining chunks can copy. Outputs are newly computed arrays wrapped as keyed Arrow vectors.

An IPC artifact containing {arrow["rows"]} real held-out positions round-tripped through `save_embeddings` and
`load_embedding_matrix`, including reversed vocabulary alignment. Its maximum absolute difference from the
cached selected-model evaluation was {arrow["max_error_against_cached_evaluation"]:.1f}. No Rust C Data
operator, Arrow Flight integration or GPU path was tested for this prototype.

On an AMD EPYC 9V74, a 512-position, single-thread FP32 eager-PyTorch adapter microbenchmark used the same
ordered-model weights for all branches. Median time was {times["ordered"]["median_us_per_position"]:.2f} μs per
position for ordered products, {times["split"]["median_us_per_position"]:.2f} μs for split products and
{times["static"]["median_us_per_position"]:.2f} μs for the no-key path. The first three start with precomputed
normalized states. The Arrow path took {times["arrow_ordered"]["median_us_per_position"]:.2f} μs and
additionally included validation, normalization and output packaging. These numbers cover the adapter alone and
do not establish end-to-end throughput.

## Checks and next tests

- The independent recursive NumPy implementation matched 12 held-out positions for each structured topology
  within 3.81 × 10⁻⁶ per coordinate. The saved evidence audit checks all 54 fit files, score means, paired
  intervals and eight full-vocabulary logits per selected head.
- Ten isolated checks covered multiplication, gradients, the scalar path, inference followed by training, row
  locality and Arrow slicing, nulls, chunks, ID alignment and IPC. Existing JCube regularizer, hyper-encoder and
  Arrow bridge tests passed 34/34.
- Standalone Lean 4.22 compiled the pointwise causality, direct-sum independence and cancellation statements
  with no `sorry`. It reported standard `propext` and `Quot.sound` axioms. JCube's own fold theorem has its own
  scope. Neither proof establishes end-to-end transformer causality or floating-point fidelity. The pinned JCube
  Lean 4.36/Mathlib build and full native Rust suite were not run in this environment.
- Next, train on mixed chat and document-disjoint prose using latent-only development selection, including a
  no-correction candidate. Test the sequence-change loss and SACReg at multiple fixed strengths against matched
  no-key and randomized controls. Reserve new data before fitting, then evaluate reference NLL and free
  generation after selection.

## Sources

- The study used [JCube regularizers at its pinned baseline](https://github.com/josaum/jcube/blob/6995123bfbfaae32d47dbcb87ce6023d82c393d7/event_jepa_cube/regularizers.py).
  The local [Arrow bridge](../../event_jepa_cube/arrow_bridge.py), [keyed
  artifacts](../../event_jepa_cube/embedding_artifact.py), [temporal memory
  proof](../../lean/TailFlow/TemporalMemory.lean) and [research ledger](HYPOTHESES_AND_DISCOVERIES.md) are its
  integration points.
- Biss et al., [Eigentheory of Cayley–Dickson algebras](https://arxiv.org/abs/0905.2987), for higher-dimensional
  multiplication and its failure of norm composition.
- JCube's [literature audit](SOTA_LITERATURE.md) documents the implementations and limitations of the JEPA
  regularizers used here.
"""
    dest = REPO / "docs/research/sedenion-jepa-spike.md"
    dest.write_text(article)
    shutil.copyfile(OUT / "results.json", REPO / "docs/benchmarks/sedenion-jepa-sed14.json")
    shutil.copyfile(OUT / "comparison.png", REPO / "docs/benchmarks/sedenion-jepa-sed14.png")
    print("Wrote", dest)


if __name__ == "__main__":
    main()
