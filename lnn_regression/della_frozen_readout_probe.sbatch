#!/bin/bash
#SBATCH --job-name=lnn-readout
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-readout-%j.out
set -euo pipefail
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR="$DATA/mplconfig"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
RUNS="$DATA/runs_centered"
SOURCE="$RUNS/conv1d_slim_weighted_qat_learnable_beta_acceptance"
OUT="$RUNS/weighted_qat_frozen_readout"

mkdir -p "$MPLCONFIGDIR" "$OUT"
exec 9>"$OUT/.lock"
flock -n 9
TLX_SHA=$(git -C "$DATA/torchlogix-regression" rev-parse HEAD)
test "$TLX_SHA" = "$(cat "$SOURCE/torchlogix.sha")"
python -u -m lnn_regression.frozen_readout_probe --device cuda \
  --data "$DATA/prepared/2frame_2bit" --checkpoint "$RUNS/conv1d_slim_charge_sum/best.pt" \
  --quantization "$RUNS/conv1d_slim_fixed_probe/quantization.json" --source "$SOURCE/best.pt" \
  --qkeras "$RUNS/reference_conv1d_slim_qkeras_centered" --out "$OUT"
