#!/bin/bash
#SBATCH --job-name=lnn-beta-seeds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-beta-seeds-%j.out
set -euo pipefail
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR="$DATA/mplconfig"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
RUNS="$DATA/runs_centered"
OUT="$RUNS/weighted_qat_beta_seed_repeats"

mkdir -p "$MPLCONFIGDIR" "$OUT"
exec 9>"$OUT/.lock"
flock -n 9
TLX_SHA=$(git -C "$DATA/torchlogix-regression" rev-parse HEAD)
test "$TLX_SHA" = "$(cat "$RUNS/conv1d_slim_weighted_qat_learnable/torchlogix.sha")"
python -u -m lnn_regression.beta_seed_summary --device cuda \
  --data "$DATA/prepared/2frame_2bit" --runs "$RUNS" --out "$OUT"
