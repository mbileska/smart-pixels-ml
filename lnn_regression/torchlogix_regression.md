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

## Paired seed repeats, β diagnostics and FPGA synthesis

After seed 42 completes, array tasks `2–5` run paired repeats for seeds 43 and
44. Every run uses the same frozen initialization and 1,000 epochs. Within
each pair the data order and training settings match. This measures
sensitivity to training order for this warm start. The new run directories
end in `_s43` or `_s44`.

```bash
cd ~/smart-pixels-ml
git switch wip-mila
git pull --ff-only origin wip-mila
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
RUNS="$DATA/runs_centered"

SEEDS=$(sbatch --parsable --array=2-5 lnn_regression/della_weighted_train.sbatch)
BETA=$(sbatch --parsable lnn_regression/della_beta_bias.sbatch)
printf '%s %s\n' "${SEEDS%%;*}" "${BETA%%;*}" > "$DATA/weighted_qat_followup.jobs"

BUNDLE="$RUNS/weighted_qat_vivado"
python -m lnn_regression.stage_weighted_synth --runs "$RUNS" --out "$BUNDLE"
tar -czf "$BUNDLE.tar.gz" -C "$RUNS" "$(basename "$BUNDLE")"
```

The β job uses the existing seed-42 models and saved QKeras predictions.
It checks truth row alignment and reports bias and MAE in identical 5° bins
on validation and test. The plot also shows the change in true-angle
population across the splits. Find `beta_bias.png`, `beta_bias.pdf` and
`beta_bins.csv` under `runs_centered/weighted_qat_beta_bias`.

After the seed array completes, run the summary:

```bash
cd ~/smart-pixels-ml
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
RUNS="$DATA/runs_centered"
read -r SEEDS BETA < "$DATA/weighted_qat_followup.jobs"
sacct -j "$SEEDS,$BETA" --format=JobID,State,ExitCode,Elapsed
python -m lnn_regression.weighted_seed_summary --runs "$RUNS" --out "$RUNS/weighted_qat_seeds"
```

The summary reports the mean and standard deviation of the paired changes
and the number of seeds that favor learned wiring. Negative deltas mean
lower error with learned wiring.

The Vivado archive contains the original fixed and learnable seed-42
designs, with identical 384-bit inputs and a common signed output width.
Each wrapper registers the inputs and outputs so the routed core has a
register-to-register timing path. Transfer the archive to the SmartPixels
Vivado host (`cmstrigger02` in the synthesis repo's setup) and run:

```bash
tar -xzf weighted_qat_vivado.tar.gz
cd weighted_qat_vivado
source /opt/Xilinx/Vitis/2024.1/settings64.sh
bash run_weighted_vivado.sh
cat reports/summary.tsv
```

The default proxy is Xilinx `xcvu13p-flga2577-2-e` at 25 ns. The bundle
reports routed setup slack, datapath delay, CLB LUTs and registers, and carry
and DSP cell counts, plus the full synthesis and route reports. The measured
boundary starts with projected charge bits and ends with signed integer
accumulators. These are FPGA proxy measurements of the registered cores.

## β acceptance and y-projection trials

Both runs start from the same frozen Conv1D and 8-bit probe initialization as
the original seed-42 learnable run. They use the same inputs, optimizer, batch
order, 1,000 epochs and unweighted validation MSE for checkpoint selection.

- Array task 0 gives the β squared error four times the relative weight
  between 75° and 105°. This window approximates the angular span of the
  16 mm sensor at a 30 mm production distance for straight tracks. The average β weight is
  normalized to one using only the training split. The x and y losses retain
  their original weighting.
- Array task 1 uses the original loss and increases the y branch from five to
  ten learnable kernels. The 70 added Boolean features connect only to β with
  signed 8-bit coefficients. Their coefficients start at zero, preserving the
  reference warm-start predictions. The original 140 features remain shared.

On Della, submit the trials and their report together:

```bash
cd ~/smart-pixels-ml
git switch wip-mila
git pull --ff-only origin wip-mila
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"

TRIALS=$(sbatch --parsable lnn_regression/della_beta_trials.sbatch)
TRIALS=${TRIALS%%;*}
REPORT=$(sbatch --parsable --dependency="afterok:$TRIALS" lnn_regression/della_beta_trial_report.sbatch)
printf '%s %s\n' "$TRIALS" "${REPORT%%;*}" > "$DATA/weighted_qat_beta_trials.jobs"
printf 'β trials %s\nReport %s\n' "$TRIALS" "$REPORT"
```

The report compares the new trials with the seed-42 learnable reference and
QKeras on validation and test. Look at the all-target residual intervals and
the β bias and MAE curves. `beta_window.json` gives width, MAE and bias for
events with true β between 75° and 105°.

```bash
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
read -r TRIALS REPORT < "$DATA/weighted_qat_beta_trials.jobs"
sacct -j "$TRIALS,$REPORT" --format=JobID,JobName%20,State,ExitCode,Elapsed
tail -n 50 "$DATA/lnn-beta-report-$REPORT.out"
RESULTS="$DATA/runs_centered/weighted_qat_beta_trials"
ls -lh "$RESULTS/"{val_comparison.png,test_comparison.png,beta_bias.pdf,beta_bins.csv,beta_window.json}
```

## Acceptance weight repeats and frozen readouts

Array tasks 2 and 3 repeat acceptance weighting for seeds 43 and 44. They
train for 1,000 epochs and check their initialization and settings against
each seed's existing unweighted learnable model. A follow-up job summarizes
paired width, MAE and absolute bias on validation and test across seeds 42–44.
It reports the full split for all targets and true β of 75°–105° for β.

The independent frozen readout job extracts the 140 Boolean features from the
seed-42 acceptance-weighted checkpoint. It fits a floating-point weighted
least-squares readout and uses that fit to initialize a readout with a 32-unit
ReLU residual. Both heads use the same acceptance-weighted loss and feature
matrix. All 100 nonlinear training epochs run, with model selection on
weighted validation MSE. The report also includes the original 8-bit readout
and QKeras.

```bash
cd ~/smart-pixels-ml
git switch wip-mila
git pull --ff-only origin wip-mila
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"

REPEATS=$(sbatch --parsable --array=2-3 lnn_regression/della_beta_trials.sbatch)
REPEATS=${REPEATS%%;*}
SUMMARY=$(sbatch --parsable --dependency="afterok:$REPEATS" lnn_regression/della_beta_seed_summary.sbatch)
PROBE=$(sbatch --parsable lnn_regression/della_frozen_readout_probe.sbatch)
printf '%s %s %s\n' "$REPEATS" "${SUMMARY%%;*}" "${PROBE%%;*}" > "$DATA/weighted_qat_beta_followup.jobs"
printf 'Seed repeats %s\nSeed summary %s\nFrozen readouts %s\n' "$REPEATS" "$SUMMARY" "$PROBE"
```

```bash
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
read -r REPEATS SUMMARY PROBE < "$DATA/weighted_qat_beta_followup.jobs"
sacct -j "$REPEATS,$SUMMARY,$PROBE" --format=JobID,JobName%20,State,ExitCode,Elapsed
tail -n 45 "$DATA/lnn-beta-seeds-$SUMMARY.out"
tail -n 45 "$DATA/lnn-readout-$PROBE.out"
ls -lh "$DATA/runs_centered/weighted_qat_beta_seed_repeats/"{seed_summary.json,paired_seeds.csv}
ls -lh "$DATA/runs_centered/weighted_qat_frozen_readout/"{metrics.json,test_comparison.png,beta_bias.pdf}
```
