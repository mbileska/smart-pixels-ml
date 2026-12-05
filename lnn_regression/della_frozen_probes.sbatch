#!/bin/bash
#SBATCH --job-name=lnn-probes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-probes-%j.out
set -euo pipefail
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/env"
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR="$DATA/mplconfig"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
RUNS="$DATA/runs_centered"
OUT="$RUNS/conv1d_slim_frozen_probes"
mkdir -p "$OUT" "$MPLCONFIGDIR"
exec 9>"$OUT/.lock"
flock -n 9
python -u -m lnn_regression.probe --data "$DATA/prepared/2frame_2bit" \
  --checkpoint "$RUNS/conv1d_slim_charge_sum/best.pt" --out "$OUT" --device cuda
