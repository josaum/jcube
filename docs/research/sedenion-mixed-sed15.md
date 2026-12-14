# Mixed-domain JCube and Cayley–Dickson study

**The development-selected model used No keys with the motion objective.** It did not pass the predeclared language gate.

The frozen parent is the Sed10 SmolLM2-135M-Instruct derivative. This study fitted 80 models, covering four topologies, four latent objectives and five seeds. It used no vocabulary logits or labels for fitting, development scoring or model selection. The frozen heads and reference tokens were used after selection to measure language transfer.

The [prototype](../../experiments/sedenion_mixed/README.md), [protocol](../../experiments/sedenion_mixed/protocol.json), [raw results](../benchmarks/sedenion-mixed-sed15.json) and [figure](../benchmarks/sedenion-mixed-sed15.png) contain the details. The [MLP control results](../benchmarks/sedenion-mlp-sed15.json) are recorded separately.

## Held-out results

| Model | Development-selected objective | Chat error ↓ | Prose error ↓ | Chat NLL ↓ | Prose NLL ↓ |
|---|---|---:|---:|---:|---:|
| Frozen Sed10 | — | 0.024532 | 0.016647 | 1.766268 | 3.335765 |
| 32D ordered | motion | 0.023630 | 0.015981 | 1.766333 | 3.335069 |
| Two 16D products | motion | 0.023625 | 0.015986 | 1.766391 | 3.334618 |
| Random signs | motion | 0.023630 | 0.015991 | 1.767004 | 3.336082 |
| No keys | motion | 0.023604 | 0.015982 | 1.767096 | 3.335663 |
| JCube real-valued MLP † | motion | 0.023623 | 0.015968 | 1.766823 | 3.336593 |

Latent error is squared state distance divided by teacher-state squared norm, averaged over five seeds. NLL is in nats per reference token and uses one development-selected checkpoint per topology. Lower is better. The topology-specific objectives were selected on development states; they can differ across rows. † The MLP was added after initial held-out results were inspected.

The original ordered-minus-split state-error difference on chat was +13.1136 [+2.1590, +24.3942] × 10⁻⁶ with a paired 95% interval.
The original ordered-minus-split state-error difference on prose was +2.5569 [-5.8352, +11.2636] × 10⁻⁶ with a paired 95% interval.

## Selection and language gate

Each seed and epoch was scored by the larger of its chat and prose development error ratios against the frozen parent. The epoch with the smallest score was retained for each seed. The loss and topology were then chosen using mean development scores across seeds. The frozen parent was a candidate with score 1.0.

- Chat NLL change for the selected checkpoint was +0.0008 [-0.0009, +0.0026] nats per token, with a paired 95% interval.
- Prose NLL change for the selected checkpoint was -0.0001 [-0.0022, +0.0019] nats per token, with a paired 95% interval.

The study's provisional gate required the upper end of the paired 95% NLL-change interval to be below 0.001 nats per token in both domains. This threshold was fixed before test scoring and is a research decision rule, not a universal measure of language ability.

## Objectives and controls

The ordered, split, randomized-sign and static models share 7,594 trainable scalars, a 32-dimensional frame and encoder/decoder, and a rank-six scalar path before final normalization. The split arm changes the two central products to independent 16D sedenion products while retaining global key normalization. The random arm changes central multiplication signs. The static arm removes the central depth-conditioned products.

The state objective uses teacher-normalized squared error. The motion objective adds 0.1 times the normalized error between consecutive predicted and teacher state changes. The covariance objective adds 0.5 times the error projected onto 32 leading teacher-state covariance directions, weighted by their normalized eigenvalues. Those directions use only balanced training states. The SACReg objective adds JCube's spectral penalty with multiplier 10⁻⁵. These are fixed settings rather than an exhaustive search.

The post-hoc JCube `TemporalJEPAPredictor` control has 7,500 trainable scalars, a six-unit GELU hidden layer, a position-local depth-similarity input and a different optimizer schedule. It used the same balanced latent data, state and motion objectives, five seeds and worst-domain development selection. It was added after the selected model's initial held-out language results were observed, so its analysis is exploratory and does not revise the original gate.

The MLP-minus-static mean state-error difference on chat was +19.2737 [-21.4403, +61.4783] × 10⁻⁶ with a paired 95% interval across seeds and examples.
The MLP-minus-static mean state-error difference on prose was -13.2515 [-26.7056, +1.1279] × 10⁻⁶ with a paired 95% interval across seeds and examples.

These exploratory intervals do not establish a specific advantage for the structured model. The MLP comparison is not an identical-compute test and a new unseen evaluation set would be needed to confirm a new comparison chosen after looking at these results.

## Greedy decoding and Arrow

- Chat, 16 prompts and up to 32 generated tokens each. Mean exact teacher-prefix length was 5.06 tokens for Sed10 and 3.69 for the selected model. The paired difference was -1.3750 [-3.6875, +0.2500] tokens.
- Prose, 16 prompts and up to 32 generated tokens each. Mean exact teacher-prefix length was 9.56 tokens for Sed10 and 9.00 for the selected model. The paired difference was -0.5625 [-2.9375, +1.5625] tokens.

The generation comparison is exploratory. Exact teacher-prefix agreement does not measure factuality, fluency or task success. The selected adapter was attached to the CPU model's final normalization. Its held-out full-forward outputs were checked against the saved states. The maximum future-prefix difference was 0 and the maximum cached-versus-full difference was 2.77e-05 on the checked sequence.

The JCube Arrow bridge consumed fixed-size float vectors without copying the input buffers. A keyed IPC artifact with 16 chat and 16 prose states was round-tripped with reversed ID order. For a 32-row memory-mapped training batch, JCube's ArrowBatchLoader shared input pointers and matched the tensor-path weight gradients with maximum absolute difference 0. The output is a new allocation. These tests used CPU PyArrow and PyTorch; they did not exercise a Rust C Data, Arrow Flight or GPU kernel.

## Scope and verification

The chat test contains 192 new UltraChat first turns, with exact prior request and answer-prefix hashes excluded. The 96 prose windows use distinct recognized WikiText-2 training titles held out from this experiment. The title detector is a heuristic, and neither split rules out pretraining exposure or unrecognized semantic duplicates.

Paired latent intervals resample whole conversations or recognized prose titles and matched seeds. Language and generation intervals resample whole examples for one selected checkpoint. Secondary comparisons are exploratory and have no multiplicity adjustment. This is one frozen backbone and a limited sample, so the outcomes do not establish state-of-the-art performance or general language ability.

The recorded fits pin the earlier `regularizers.py` by hash. The subsequent temporal-regularizer correction does not match that hash; an exact replay requires the [documented historical checkout](../../experiments/sedenion_mixed/README.md#reproduction). These fits were not rerun with the corrected implementation.

The independent recursive NumPy reference checked selected topologies on both domains. The evidence audit rechecks source hashes, all 80 fits, selection, score means, paired intervals, saved full-vocabulary logits, greedy traces and numerical witnesses. Standalone Lean 4.22 checks a small integer version of the two-domain selection property using `propext`. It does not verify the floating-point optimizer or the transformer. The full JCube Lean/Mathlib and native Rust suites were not run in this environment.

## Sources

- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) and [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) provide the teacher and corpora. The protocol and local sample metadata record source hashes.
- JCube's [regularizers](../../event_jepa_cube/regularizers.py), [Arrow bridge](../../event_jepa_cube/arrow_bridge.py) and [temporal-memory formalism](../../lean/TailFlow/TemporalMemory.lean) provide the integration points.
- Biss et al., [Eigentheory of Cayley–Dickson algebras](https://arxiv.org/abs/0905.2987).
