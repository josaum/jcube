# JCube and Cayley–Dickson latent research

This isolated CPU experiment connects JCube's latent regularizers, Arrow bridge and `TemporalJEPAPredictor` to the frozen SmolLM2 research model in `/workspace`. It uses the JCube checkout at `6995123bfbfaae32d47dbcb87ce6023d82c393d7`. No production JCube API is replaced.

The experiment predicts a correction from the hidden states at decoder depths 10, 20 and 30. All fitting, development scoring and selection use the hidden states alone. The teacher and student vocabulary heads are used only for the later teacher-forced diagnostic. See [the next experiments](NEXT.md) for mixed-domain and native Arrow follow-up.

## Comparisons

Each structured model has 7,594 trainable scalars, six units, 32 coordinates per unit, the same learned frame, the same outer encoder and decoder, the same globally normalized keys and the same scalar path. Its central feature computation is one of the following.

- **ordered** computes `q * (p * z)` using the 32-dimensional Cayley–Dickson multiplication.
- **split** computes the same ordered expression separately in two 16-dimensional sedenions. This replaces only the two central multiplications. The outer encoder and decoder still use 32-dimensional multiplication. The input keys are normalized across all 32 coordinates, so the two branches are not individually normalized.
- **random** changes the multiplication signs of the two central products while keeping their XOR routing. The outer maps retain the standard signs.
- **static** uses `z` in place of the two central products, keeping the same parameter count and frame. It performs less arithmetic.

For each topology, the grid fits no auxiliary regularizer, JCube `NormReg`, `WeakSIGReg` and `SACReg`. They operate on the 32-dimensional encoded value features, pooling positions and six units. Their respective multipliers are 0, 0.001, 0.0001 and 0.00001. The WeakSIGReg sketch has eight directions fixed independently of the minibatch order. These are single chosen weights, not a comprehensive search. The baseline `TemporalJEPAPredictor` is JCube's real GELU residual with six hidden units and 7,500 parameters. Its optimizer settings differ from the structured model, so comparisons are exploratory.

The three seeds use 512 fitting and 128 development conversations, 48 positions each. Epoch and regularizer selection are based on development hidden-state error. The 192-conversation sample E is additional UltraChat data with exact prompt and answer-prefix exclusions. The WikiText sample was used in earlier studies. Per-token score arrays and selected checkpoints are kept under `/workspace/scratch/sed14`.

`TemporalDifferenceReg` at the pinned study baseline subtracts the same `current` from both predicted and target states. Its difference residual therefore equals prediction minus target in exact arithmetic. With a multi-step window the extra term reweights the later prediction errors. `temporal.py` contains a separate candidate that compares changes in successive predictions with changes in successive targets. A post-protocol follow-up trains this loss on ordered products, with matched seeds and a fixed multiplier of 0.1. The JCube implementation now uses consecutive changes; this changes its loss semantics. The [original patch](temporal-regularizer-fix.patch) is retained for provenance and should not be applied again to the corrected implementation.

## Arrow interface

`arrow_adapter.predict_arrow` accepts an Arrow table or record batch with unique nonempty `node_id` strings and three fixed-size lists of 576 `float32` values named `h10`, `h20` and `h30`. The adapter refuses nulls, non-finite values, wrong dimensions and duplicate fields. It uses JCube's `fixed_size_list_to_torch` with chunk combining disabled by default. Single-chunk input buffers are read without copying, including sliced vectors. Setting `allow_chunk_combine=True` permits a copy to combine chunks.

The result contains keyed fixed-size float vectors named `embedding` and can be saved with JCube's `save_embeddings` and loaded with `load_embedding_matrix`. Computing the output allocates new memory. This is a CPU PyArrow and PyTorch integration, not a Rust C Data, Arrow Flight, GPU or full-model inference kernel.

## Run checks in this workspace

The Python environment requires PyTorch, NumPy and PyArrow. This experiment imports the existing `/workspace/sed11` and `/workspace/sed13` source and captured states. It is not a self-contained installed JCube extension.

The recorded study pins the earlier `regularizers.py` by hash. To replay its original fits and audits, use an isolated workspace with `/workspace/jcube` at commit `673da362296744682e2ddf7dab8948bc55822287` and the required earlier inputs. The corrected implementation in later commits does not match that hash; the recorded results were not rerun with it.

```sh
cd /workspace/jcube
source /tmp/sedenv/bin/activate
export PYTHONPATH=/workspace:/workspace/jcube
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/sedenion_jepa/check.py
/tmp/lean-six/bin/lean -j1 -DwarningAsError=true experiments/sedenion_jepa/SedenionJepa.lean
```

With the earlier saved fit/development states and the pinned Sed10 archive in place, `capture.py`, `run.sh`, `run_temporal.sh`, `run_eval.sh`, `temporal_evaluate.py`, `language.py` and `results.py` reproduce the experiment. `run.sh` creates the original lock after training. Run `temporal_train.py --select` after that lock and before `temporal_evaluate.py`. The sample and decision files use exclusive locks. Keep earlier research and checkpoints intact when rerunning.

JCube's `TailFlow.TemporalMemory.causal_fold_zero_lookahead` proves causality for its abstract memory fold. The standalone Lean file here proves a pointwise composition lemma and independence of the two components of an abstract direct-sum product. It also proves the shared-reference cancellation over integers. It does not verify the transformer, PyTorch floating-point behavior, Arrow ownership or language ability. `check.py` tests those implementation boundaries numerically where applicable.
