# Mixed-domain latent research

This isolated study extends [the JCube and Cayley–Dickson spike](../sedenion_jepa/README.md). The frozen parent is the Sed10 SmolLM2-135M-Instruct derivative. The model sees only hidden states when fitting and selecting an adapter. Frozen vocabulary heads and reference tokens are used later to measure language transfer.

The [protocol](protocol.json) was written before the samples were locked and before scoring the new test sets. The lock is local. It is not an independently timestamped registration.

## Data

Each training epoch combines 256 previously captured chat conversations and 256 prose windows. Development uses 64 chat conversations and 64 prose windows. A prose window contains 48 context tokens and 48 reference positions. Prose training, development and test windows are drawn from different recognized WikiText-2 training titles, with at most one window per recognized title. Recognized titles appearing in WikiText-2 validation or test and the prior Sed5 article windows are excluded. The title detector is a text-boundary heuristic and can misidentify document boundaries.

The chat test contains 192 additional UltraChat first turns. Earlier recorded requests and 48-token answer prefixes are excluded by hash. The prose test contains 96 additional recognized titles. These are held out from the experiment. They can still appear in the original pretrained model's data, and exact-match exclusions cannot detect paraphrases or all duplicate content.

## Models and objectives

Four 32-coordinate models share the same learned frame, outer Cayley–Dickson encoder and decoder, six units and 7,594 trainable scalars. They use ordered products, two independent 16-coordinate central products, randomized central-product signs, or a static path without depth keys. The split model changes the two central products while retaining the 32-coordinate outer maps and common normalization.

For each topology, five matched seeds compare four objectives. The base objective is teacher-normalized hidden-state squared error. The other objectives add a consecutive-change term, a training-only covariance-weighted projection term, or JCube SACReg on the 32-coordinate value features. The covariance directions and weights are computed once from balanced training teacher states. No test data or vocabulary weights enter the covariance calculation.

Each seed selects an FP16-rounded epoch using the worse of chat and prose development errors, expressed relative to the frozen parent. Each topology selects its loss by the mean of these scores across seeds. The best topology is compared with the parent, which has score 1.0 and remains selectable. The language gate compares paired 95% NLL intervals with the fixed 0.001-nat threshold specified in the protocol.

An additional [real-valued JCube MLP control](protocol_mlp.json) uses 7,500 trainable scalars, the same mixed-domain training and development data, five seeds and the same development selection rule. Its hidden width and learning-rate schedule differ from the structured operators. This control was specified **after the original selected model's held-out language means and intervals were inspected**. Its comparisons are exploratory and do not alter the original selection or gate.

## Reproduction

The study requires the source datasets, frozen teacher, Sed10 parent archive and previous Sed11 and Sed13 hidden captures in the locations used by `/workspace`. The evidence archive omits these large inputs. To regenerate the later captures, install PyTorch, NumPy, PyArrow, Transformers and the other dependencies in `/workspace/requirements.txt`, and rebuild the earlier stage inputs first.

The recorded fits pin the original `event_jepa_cube/regularizers.py` by hash. For an exact replay, use an isolated workspace with `/workspace/jcube` at commit `673da362296744682e2ddf7dab8948bc55822287`; later corrections to the regularizer fail the provenance check. The reported fits were not rerun with the corrected implementation.

```sh
cd /workspace/jcube
source /tmp/sedenv/bin/activate
export PYTHONPATH=/workspace:/workspace/jcube
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/sedenion_mixed/capture.py
bash experiments/sedenion_mixed/run.sh
bash experiments/sedenion_mixed/evaluate.sh
python experiments/sedenion_mixed/language.py
python experiments/sedenion_mixed/generate.py
python experiments/sedenion_mixed/results.py
bash experiments/sedenion_mixed/mlp_run.sh
python experiments/sedenion_mixed/plot.py
python experiments/sedenion_mixed/witness.py
python experiments/sedenion_mixed/arrow_demo.py
python experiments/sedenion_mixed/arrow_train_check.py
python experiments/sedenion_mixed/audit.py
```

The optional `assist.py`, `assist_late.py` and `assist_last.py` processed selected later motion jobs while the original four-worker scheduler started at seed zero. They did not change the fitting code or selection criterion. Run them concurrently only while earlier motion jobs still provide a buffer. They are unnecessary for a full rerun.

`check.py` validates sample separation and the saved covariance basis. `MixedSelection.lean` proves a small integer statement about the worst-domain selection rule. The Lean result does not verify the optimizer, floating-point arithmetic or language quality. The evidence audits recheck the saved decisions, scores, selected confidence intervals, a subset of full-vocabulary logits and recursive numerical witnesses.
