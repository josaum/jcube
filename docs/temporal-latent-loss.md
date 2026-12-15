# Arrow temporal latent loss

`event_jepa_cube.temporal_difference_loss` computes a latent-state loss and its gradient with respect to predicted vectors using PyArrow compute kernels. It needs neither NumPy, PyTorch nor the JCube Rust extension. The caller supplies the predictions, targets and sequence boundaries; the function does not run a model or update model parameters.

```python
import pyarrow as pa
from event_jepa_cube import temporal_difference_loss

# Two sequences, each containing two 2D latent vectors.
predicted = pa.array([[0.0, 1.0], [1.0, 2.0], [8.0, 0.0], [9.0, 1.0]], type=pa.list_(pa.float32(), 2))
target = pa.array([[0.0, 0.0], [0.0, 1.0], [8.0, 0.0], [8.0, 1.0]], type=pa.list_(pa.float32(), 2))
result = temporal_difference_loss(predicted, target, sequence_offsets=[0, 2, 4], delta_weight=0.5)
print(result.loss, result.state_loss, result.change_loss, result.pair_count)
print(result.gradient.to_pylist())
```

Each row is a time position and each fixed-size list is a latent vector. Offsets begin at zero, end at the row count and increase strictly; each interval is one nonempty sequence. The caller must supply correctly ordered, aligned predictions and targets. Adjacent rows on opposite sides of a boundary never form a temporal pair.

For residuals `r[i,t,d] = predicted[i,t,d] - target[i,t,d]`, the objective is

```text
state  = sum(r[i,t,d]^2) / (D * sum_i T_i)
change = sum((r[i,t,d] - r[i,t-1,d])^2) / (D * sum_i (T_i - 1))
loss   = state + delta_weight * change
```

The change sum includes only `t > 0` within a sequence. If every sequence has one position, `change` is zero. By default (`normalize_by_target=False`), these are global element and pair means, so longer sequences contribute more positions or pairs. Setting `normalize_by_target=True` (with positive `eps`, default `1e-12`) switches to the teacher-norm-squared normalization matching Eq. (4) of *What Do Sedenion Products Add to Latent Distillation?*:

```text
state  = mean_j (||r_j||_2^2 / max(||target_j||_2^2, eps))
change = mean_(j,j+1) (||r_{j+1} - r_j||_2^2 / max(||target_{j+1}||_2^2, eps))
loss   = state + delta_weight * change
```

`result.gradient` contains the exact float64 derivative of the selected scalar objective with respect to each predicted vector. To propagate that gradient end-to-end into a PyTorch-free latent operator's parameters (optionally under the head-aligned vocabulary/Fisher metric), use `CalibratedLatentAdapter.step_arrow_temporal_loss` in [`event_jepa_cube/latent_distillation.py`](../event_jepa_cube/latent_distillation.py). For direct contiguous NumPy `float64` callers with the native Rust library loaded, `temporal_difference_loss_native` in [`event_jepa_cube/native_distill.py`](../event_jepa_cube/native_distill.py) (`rust/src/latent_distill.rs`) provides a `≤ 1e-12` parity pure-Rust kernel with the same overflow-safe norm division.

Inputs may be sliced fixed-size lists or chunked arrays of `float32` or `float64`. Calculations and the returned gradient use `float64`. Nulls, non-finite values, invalid boundaries, negative or non-finite weights, and inputs over four million latent elements are rejected. Arithmetic overflow is rejected; ordinary floating-point rounding and underflow still apply. Multiple chunks may be combined, and Arrow compute allocates intermediate and output buffers. This interface makes no end-to-end zero-copy or Rust-kernel claim.

For a post-hoc numerical smoke check on the saved Sed15 training captures, run `python experiments/sedenion_mixed/arrow_temporal_smoke.py /path/to/sed15/captures`. The script verifies the saved file hashes and takes one gradient step on the latent predictions themselves. It requires NumPy only to read the existing `.npy` files; it does not train model weights or measure language quality.
