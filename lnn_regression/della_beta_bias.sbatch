#!/bin/bash
#SBATCH --job-name=lnn-beta-bias
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-beta-bias-%j.out
set -euo pipefail
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
cd "$SLURM_SUBMIT_DIR"
RUNS="$DATA/runs_centered"
export MPLCONFIGDIR="$DATA/mplconfig"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
mkdir -p "$MPLCONFIGDIR"
TLX_SHA=$(git -C "$DATA/torchlogix-regression" rev-parse HEAD)
test "$TLX_SHA" = "$(cat "$RUNS/conv1d_slim_weighted_qat_fixed/torchlogix.sha")"
test "$TLX_SHA" = "$(cat "$RUNS/conv1d_slim_weighted_qat_learnable/torchlogix.sha")"
python -u -m lnn_regression.beta_bias --device cuda \
  --data "$DATA/prepared/2frame_2bit" --checkpoint "$RUNS/conv1d_slim_charge_sum/best.pt" \
  --quantization "$RUNS/conv1d_slim_fixed_probe/quantization.json" \
  --fixed "$RUNS/conv1d_slim_weighted_qat_fixed/best.pt" \
  --learnable "$RUNS/conv1d_slim_weighted_qat_learnable/best.pt" \
  --qkeras "$RUNS/reference_conv1d_slim_qkeras_centered" --out "$RUNS/weighted_qat_beta_bias"
