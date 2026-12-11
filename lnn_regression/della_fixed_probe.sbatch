#!/bin/bash
#SBATCH --job-name=lnn-fixed-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-fixed-probe-%j.out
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
CONTROL="$RUNS/conv1d_slim_charge_sum"
QKERAS="$RUNS/reference_conv1d_slim_qkeras_centered"
OUT="$RUNS/conv1d_slim_fixed_probe"
mkdir -p "$OUT" "$MPLCONFIGDIR"
exec 9>"$OUT/.lock"
flock -n 9
python -u -m lnn_regression.fixed_probe --data "$DATA/prepared/2frame_2bit" \
  --checkpoint "$CONTROL/best.pt" --probe-report "$RUNS/conv1d_slim_frozen_probes/metrics.json" \
  --out "$OUT" --device cuda
for split in val test; do
  if [[ ! -s "$QKERAS/$split/metrics.json" || ! -s "$CONTROL/$split/metrics.json" ]]; then
    echo "Skipping $split comparison: QKeras or original GroupSum metrics are missing" >&2
    continue
  fi
  echo "Probe baseline comparison on $split"
  python -u -m lnn_regression.compare \
    --metrics "$QKERAS/$split/metrics.json" "$CONTROL/$split/metrics.json" \
              "$OUT/$split/float.json" "$OUT/$split/q8.json" \
    --labels "QKeras centered" "Original GroupSum" "Float probe" "8-bit probe" \
    --out "$OUT/${split}_baselines.png"
done
