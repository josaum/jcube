"""Write a research report directly from the audited result data."""

import json
import shutil

from sed11.common import ROOT

OUT = ROOT / "deliverables/Sed15"
REPO = ROOT / "jcube"


def interval(rec, factor=1.0):
    return f"{rec['mean'] * factor:+.4f} [{rec['ci95'][0] * factor:+.4f}, {rec['ci95'][1] * factor:+.4f}]"


def main():
    r = json.loads((OUT / "results.json").read_text())
    arrow_training = json.loads((OUT / "arrow-training-validation.json").read_text())
    mlp = json.loads((OUT / "mlp-exploratory.json").read_text())
    d = r["decision"]
    selected = d["selected"]
    labels = {"ordered": "32D ordered", "split": "Two 16D products", "random": "Random signs", "static": "No keys"}
    lines = ["# Mixed-domain JCube and Cayley–Dickson study", ""]
    if selected == "base":
        lines.append(
            "**The frozen parent won the latent development selection.** No adapter was selected for deployment."
        )
    else:
        label, objective = labels[selected], d["choices"][selected]["loss"]
        state = "passed" if r["language_gate"]["passed"] else "did not pass"
        lines.append(
            f"**The development-selected model used {label} with the {objective} objective.** "
            f"It {state} the predeclared language gate."
        )
    lines += [
        "",
        "The frozen parent is the Sed10 SmolLM2-135M-Instruct derivative. This study fitted 80 models, "
        "covering four topologies, four latent objectives and five seeds. It used no vocabulary logits or "
        "labels for fitting, development scoring or model selection. The frozen heads and reference tokens "
        "were used after selection to measure language transfer.",
        "",
        "The [prototype](../../experiments/sedenion_mixed/README.md), "
        "[protocol](../../experiments/sedenion_mixed/protocol.json), "
        "[raw results](../benchmarks/sedenion-mixed-sed15.json) and "
        "[figure](../benchmarks/sedenion-mixed-sed15.png) contain the details. "
        "The [MLP control results](../benchmarks/sedenion-mlp-sed15.json) are recorded separately.",
        "",
        "## Held-out results",
        "",
        "| Model | Development-selected objective | Chat error ↓ | Prose error ↓ | Chat NLL ↓ | Prose NLL ↓ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    chat, wiki = r["chat_F"], r["wiki_test"]
    lines.append(
        f"| Frozen Sed10 | — | {chat['latent']['models']['base']['mean']:.6f} | "
        f"{wiki['latent']['models']['base']['mean']:.6f} | {chat['language']['models']['base']['nll']:.6f} | "
        f"{wiki['language']['models']['base']['nll']:.6f} |"
    )
    for top, name in labels.items():
        loss = d["choices"][top]["loss"]
        key = f"{top}-{loss}"
        lines.append(
            f"| {name} | {loss} | {chat['latent']['models'][key]['mean']:.6f} | "
            f"{wiki['latent']['models'][key]['mean']:.6f} | {chat['language']['models'][top]['nll']:.6f} | "
            f"{wiki['language']['models'][top]['nll']:.6f} |"
        )
    lines.append(
        f"| JCube real-valued MLP † | {mlp['choice']['loss']} | {mlp['chat_F']['latent_mean']:.6f} | "
        f"{mlp['wiki_test']['latent_mean']:.6f} | {mlp['chat_F']['nll']:.6f} | {mlp['wiki_test']['nll']:.6f} |"
    )
    lines += [
        "",
        "Latent error is squared state distance divided by teacher-state squared norm, averaged over "
        "five seeds. NLL is in nats per reference token and uses one development-selected checkpoint "
        "per topology. Lower is better. The topology-specific objectives were selected on development "
        "states; they can differ across rows. † The MLP was added after initial held-out results were inspected.",
        "",
    ]
    for group, title in (("chat_F", "chat"), ("wiki_test", "prose")):
        rec = r[group]["latent"]["paired"]["ordered-state_vs_split-state"]
        lines.append(
            f"The original ordered-minus-split state-error difference on {title} was "
            f"{interval(rec, 1e6)} × 10⁻⁶ with a paired 95% interval."
        )
    lines += [
        "",
        "## Selection and language gate",
        "",
        "Each seed and epoch was scored by the larger of its chat and prose development error ratios "
        "against the frozen parent. The epoch with the smallest score was retained for each seed. "
        "The loss and topology were then chosen using mean development scores across seeds. "
        "The frozen parent was a candidate with score 1.0.",
        "",
    ]
    if selected == "base":
        lines.append(
            "The parent was selected by that rule. The language gate returns a pass by construction for "
            "the unchanged parent; this does not indicate that an adapter improved language."
        )
    else:
        for group, title in (("chat_F", "Chat"), ("wiki_test", "Prose")):
            rec = r[group]["language"]["paired"][f"{selected}_vs_base_nll"]
            lines.append(
                f"- {title} NLL change for the selected checkpoint was {interval(rec)} nats per token, "
                "with a paired 95% interval."
            )
        lines += [
            "",
            "The study's provisional gate required the upper end of the paired 95% NLL-change interval "
            "to be below 0.001 nats per token in both domains. This threshold was fixed before test scoring "
            "and is a research decision rule, not a universal measure of language ability.",
        ]
    lines += [
        "",
        "## Objectives and controls",
        "",
        "The ordered, split, randomized-sign and static models share 7,594 trainable scalars, a "
        "32-dimensional frame and encoder/decoder, and a rank-six scalar path before final normalization. "
        "The split arm changes the two central products to independent 16D sedenion products while "
        "retaining global key normalization. The random arm changes central multiplication signs. "
        "The static arm removes the central depth-conditioned products.",
        "",
        "The state objective uses teacher-normalized squared error. The motion objective adds 0.1 times "
        "the normalized error between consecutive predicted and teacher state changes. The covariance "
        "objective adds 0.5 times the error projected onto 32 leading teacher-state covariance directions, "
        "weighted by their normalized eigenvalues. Those directions use only balanced training states. "
        "The SACReg objective adds JCube's spectral penalty with multiplier 10⁻⁵. These are fixed "
        "settings rather than an exhaustive search.",
        "",
        "The post-hoc JCube `TemporalJEPAPredictor` control has 7,500 trainable scalars, a six-unit "
        "GELU hidden layer, a position-local depth-similarity input and a different optimizer schedule. "
        "It used the same balanced latent data, state and motion objectives, five seeds and worst-domain "
        "development selection. It was added after the selected model's initial held-out language results "
        "were observed, so its analysis is exploratory and does not revise the original gate.",
        "",
    ]
    for group, title in (("chat_F", "chat"), ("wiki_test", "prose")):
        rec = mlp[group]["latent_paired"]["mlp_vs_static"]
        lines.append(
            f"The MLP-minus-static mean state-error difference on {title} was {interval(rec, 1e6)} × 10⁻⁶ "
            "with a paired 95% interval across seeds and examples."
        )
    lines += [
        "",
        "These exploratory intervals do not establish a specific advantage for the structured model. "
        "The MLP comparison is not an identical-compute test and a new unseen evaluation set would be "
        "needed to confirm a new comparison chosen after looking at these results.",
        "",
        "## Greedy decoding and Arrow",
        "",
    ]
    for group, title in (("chat_F", "Chat"), ("wiki_test", "Prose")):
        g = r["generation"]["domains"][group]
        lines.append(
            f"- {title}, 16 prompts and up to 32 generated tokens each. Mean exact teacher-prefix "
            f"length was {g['base_mean_prefix']:.2f} tokens for Sed10 and "
            f"{g['selected_mean_prefix']:.2f} for the selected model. The paired difference was "
            f"{interval(g['paired_difference'], 1.0)} tokens."
        )
    g = r["generation"]
    lines += [
        "",
        "The generation comparison is exploratory. Exact teacher-prefix agreement does not measure "
        "factuality, fluency or task success. "
        + (
            "The selected adapter was attached to the CPU model's final normalization. "
            if selected != "base"
            else "The selected model was the unchanged CPU parent. "
        )
        + "Its held-out full-forward outputs were checked against the saved states. "
        f"The maximum future-prefix difference was {g['future_max_abs']:.3g} and the maximum "
        f"cached-versus-full difference was {g['cache_max_abs']:.3g} on the checked sequence.",
        "",
        "The JCube Arrow bridge consumed fixed-size float vectors without copying the input buffers. "
        "A keyed IPC artifact with 16 chat and 16 prose states was round-tripped with reversed ID order. "
        "For a 32-row memory-mapped training batch, JCube's ArrowBatchLoader shared input pointers and "
        f"matched the tensor-path weight gradients with maximum absolute difference "
        f"{arrow_training['max_abs_gradient_difference']:.3g}. The output is a new allocation. "
        "These tests used CPU PyArrow and PyTorch; they did not exercise "
        "a Rust C Data, Arrow Flight or GPU kernel.",
        "",
        "## Scope and verification",
        "",
        "The chat test contains 192 new UltraChat first turns, with exact prior request and answer-prefix "
        "hashes excluded. The 96 prose windows use distinct recognized WikiText-2 training titles "
        "held out from this experiment. The title detector is a heuristic, and neither split rules out "
        "pretraining exposure or unrecognized semantic duplicates.",
        "",
        "Paired latent intervals resample whole conversations or recognized prose titles and matched "
        "seeds. Language and generation intervals resample whole examples for one selected checkpoint. "
        "Secondary comparisons are exploratory and have no multiplicity adjustment. This is one frozen "
        "backbone and a limited sample, so the outcomes do not establish state-of-the-art performance "
        "or general language ability.",
        "",
        "The recorded fits pin the earlier `regularizers.py` by hash. The subsequent temporal-regularizer "
        "correction does not match that hash; an exact replay requires the "
        "[documented historical checkout](../../experiments/sedenion_mixed/README.md#reproduction). "
        "These fits were not rerun with the corrected implementation.",
        "",
        "The independent recursive NumPy reference checked selected topologies on both domains. The "
        "evidence audit rechecks source hashes, all 80 fits, selection, score means, paired intervals, "
        "saved full-vocabulary logits, greedy traces and numerical witnesses. Standalone Lean 4.22 "
        "checks a small integer version of the two-domain selection property using `propext`. It does "
        "not verify the floating-point optimizer or the transformer. The full JCube Lean/Mathlib and "
        "native Rust suites were not run in this environment.",
        "",
        "## Sources",
        "",
        "- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), "
        "[UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) and "
        "[WikiText](https://huggingface.co/datasets/Salesforce/wikitext) provide the teacher and corpora. "
        "The protocol and local sample metadata record source hashes.",
        "- JCube's [regularizers](../../event_jepa_cube/regularizers.py), "
        "[Arrow bridge](../../event_jepa_cube/arrow_bridge.py) and "
        "[temporal-memory formalism](../../lean/TailFlow/TemporalMemory.lean) provide the integration points.",
        "- Biss et al., [Eigentheory of Cayley–Dickson algebras](https://arxiv.org/abs/0905.2987).",
        "",
    ]
    dest = REPO / "docs/research/sedenion-mixed-sed15.md"
    dest.write_text("\n".join(lines))
    shutil.copyfile(OUT / "results.json", REPO / "docs/benchmarks/sedenion-mixed-sed15.json")
    shutil.copyfile(OUT / "mlp-exploratory.json", REPO / "docs/benchmarks/sedenion-mlp-sed15.json")
    shutil.copyfile(OUT / "comparison.png", REPO / "docs/benchmarks/sedenion-mixed-sed15.png")
    print("Wrote", dest, flush=True)


if __name__ == "__main__":
    main()
