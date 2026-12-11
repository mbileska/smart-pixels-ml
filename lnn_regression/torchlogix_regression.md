# TorchLogix regression branch

Use `feat-regression-qat` in the `mbileska/torchlogix` fork, based on
`feat-multi-groupsum` (`0bc8df5` in the current checkout).

```bash
cd ~/torchlogix
git switch feat-multi-groupsum
git switch -c feat-regression-qat
# Commit the weighted reduction, then the learnable convolution connections.
git push -u fork feat-regression-qat
```

## Commit 1 — signed fixed-point weighted reduction

Add `torchlogix/layers/weighted_reduction.py` and re-export the class from
`torchlogix.layers` with this interface:

```python
FixedPointWeightedReduction(
    in_features, out_features, *, weight_bits=8, fractional_bits, device="cpu"
)
```

- Use trainable float32 parameters `weight[out_features, in_features]` and
  `bias[out_features]`. Keep the signed integer `fractional_bits[out_features]`
  as a persistent buffer on the same device. Accept one integer per output;
  negative values are valid.
- For each output `j`, compute `q_w[j] = round_even(weight[j] * 2**f[j])`
  and clamp to the symmetric signed range `[-(2**(weight_bits-1)-1),
  +(2**(weight_bits-1)-1)]`. Compute `q_b[j] = round_even(bias[j] * 2**f[j])` in
  the accumulator scale. The bias has a wider integer representation.
- `forward(x)` accepts Boolean or floating inputs with last dimension
  `in_features`. Its output is `sum(x * q_w) + q_b`, scaled by `2**(-f[j])`
  per output. Dequantize the coefficients and use `torch.nn.functional.linear`
  for the differentiable forward. Use a straight-through estimator on the
  round and clamp during training, for example
  `master + (dequantized - master).detach()`. Evaluation uses the same
  quantized coefficients.
- `integer_parameters()` returns `(q_w, q_b, fractional_bits)` as `torch.int64`
  tensors on the layer device. Shapes are `(out_features, in_features)`,
  `(out_features,)`, and `(out_features,)`. The export code uses those exact
  integers to size the accumulator and emit conditional constants and adders.

Keep the scalar and vector `GroupSum(k, tau, beta)` interface and export tests
from the parent branch. The SmartPixels experiment exports its Boolean
backbone with `Circuit.from_model` and uses `integer_parameters()` for the
weighted head. This keeps the circuit representation shared by the existing
GroupSum exporters independent of this experiment.

## Commit 2 — learnable wiring for ordinary Conv2D

Extend the `structure="conv"` factory in `torchlogix/connections.py` so that
the existing convolution constructor accepts:

```python
LogicConv2d(..., connections="learnable", connections_kwargs={"temperature": 1.0})
```

- Learn the **leaf wiring** at tree level 0. Use
  `connections.connection_logits` as an `nn.Parameter` of shape
  `[lut_rank, num_kernels, lut_rank ** (tree_depth - 1), candidates]`.
  Candidates are `(local_row, local_col, channel)` from the receptive field,
  ordered with channel varying fastest. Share logits across all translated
  windows. The upper tree levels use the existing fixed connections.
- Implement `connections.initialize_from_fixed(fixed_connections)`. Read
  `fixed_connections.indices[0]`, map each leaf back to its local candidate,
  and initialize its winning logit to **1.0** with the others zero. The
  resulting hard wiring must match the saved checkpoint exactly. The caller
  copies the convolution’s existing `tree_weights` separately.
- Implement `connections.resolve_connections()`. Return the hard argmax
  choice after applying each window’s stride and padded input offset. The
  result is a `torch.int64` tensor in the same layout and axis order as
  `FixedConvConnections.indices[0]`, namely
  `[lut_rank, kernels, positions, leaf_slots, 3]`.
- Use hard selection in the training forward, with gradients from a softmax
  over candidate logits divided by `temperature`. One implementation is
  `hard.detach() + (soft - soft.detach())`.
  Build each local patch once as `[batch, positions, candidates]`, then use
  matrix multiplication against the flattened `[candidates, leaf_pins]`
  probabilities for the soft path. Reshape the result to the existing
  level-0 layout `[batch, lut_rank, kernels, positions, leaf_slots]`.
  The convolution applies padding before calling the connections.
- In eval and export mode, use the resolved indices and the same gather as
  fixed connections. Cache `_export_indices` in the export-mode hook so
  `Circuit.from_model` sees a constant gather. The exported wires must match
  hard inference after the logits change and after a state-dict round trip.

The current experiment uses two-input LUTs with a `3 × 1` window and 12
channels, so each leaf chooses from 36 local bits. Trainable state should
follow `.to(device)` and serialize with `state_dict`.

## Install and check from a fresh Della shell

After pushing both commits to the fork:

```bash
cd ~/smart-pixels-ml
git switch wip-mila
git pull --ff-only origin wip-mila

DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
TLX="$DATA/torchlogix-regression"
REG_ENV="$DATA/torchlogix_regression_env"
BRANCH=feat-regression-qat
module load anaconda3/2026.7

if [[ -d "$TLX/.git" ]]; then
  git -C "$TLX" switch "$BRANCH"
  git -C "$TLX" pull --ff-only origin "$BRANCH"
else
  git clone --branch "$BRANCH" git@github.com:mbileska/torchlogix.git "$TLX"
fi

if [[ ! -d "$REG_ENV/conda-meta" ]]; then
  conda create -y --prefix "$REG_ENV" --clone "$DATA/env"
fi
conda activate "$REG_ENV"
python -m pip install --no-deps -e "$TLX"
git -C "$TLX" rev-parse HEAD > "$DATA/torchlogix-regression.sha"
export MPLCONFIGDIR="$DATA/mplconfig"
mkdir -p "$MPLCONFIGDIR"

CHECK=$(sbatch --parsable lnn_regression/della_torchlogix_check.sbatch)
printf '%s\n' "${CHECK%%;*}" > "$DATA/torchlogix-regression-check.job"
echo "TorchLogix check: $CHECK"
```

The check verifies the editable import and commit, per-group GroupSum,
quantized arithmetic, gradients, rewirable convolution and bit parity of the
exported gather. It also initializes both models on real prepared data and
runs a CUDA backward pass. To inspect it from another shell:

```bash
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
CHECK=$(cat "$DATA/torchlogix-regression-check.job")
sacct -j "$CHECK" --format=JobID,State,ExitCode,Elapsed
tail -n 50 "$DATA/lnn-tlx-check-$CHECK.out"
```

After it reports `COMPLETED 0:0`, launch the two runs:

```bash
cd ~/smart-pixels-ml
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
JOB=$(sbatch --parsable lnn_regression/della_weighted_train.sbatch)
printf '%s\n' "${JOB%%;*}" > "$DATA/torchlogix-regression-training.job"
echo "Weighted QAT array: $JOB"
```

Array task `0` uses fixed wiring and task `1` uses learnable wiring. Both start
from the completed 140-feature frozen probe, use 8-bit coefficients and the
same normalized MSE, and run 1,000 epochs. Both select checkpoints on
validation and report test residuals and compact RTL. The learnable model
also reports the fraction of convolution leaf wires that changed. Outputs
are under `runs_centered/conv1d_slim_weighted_qat_fixed` and
`runs_centered/conv1d_slim_weighted_qat_learnable` on scratch.
