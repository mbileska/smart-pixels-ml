#!/bin/bash
#SBATCH --job-name=lnn-threshold
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-threshold-%j.out
set -euo pipefail
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/env"
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR="$DATA/mplconfig"
PREPARED="$DATA/prepared/2frame_2bit"
RUNS="$DATA/runs_centered"
CONTROL="$RUNS/conv1d_slim_charge_sum"
QKERAS="$RUNS/reference_conv1d_slim_qkeras_centered"
OUT="$RUNS/conv1d_slim_charge_sum_threshold"
mkdir -p "$OUT" "$MPLCONFIGDIR"
exec 9>"$OUT/.lock"
flock -n 9
RESUME=()
if [[ -f "$OUT/latest.pt" ]]; then RESUME=(--resume); fi
python -u -m lnn_regression.run train --data "$PREPARED" --out "$OUT" \
  --architecture conv1d --projection charge_sum --task slim --device cuda \
  --readout-bits 64 --epochs 1000 --batch-size 5000 --seed 42 --lr 0.001 \
  --threshold-weight 0.1 --control-checkpoint "$CONTROL/best.pt" "${RESUME[@]}"
for split in val test; do
  python -u -m lnn_regression.run evaluate --data "$PREPARED" --checkpoint "$OUT/best.pt" \
    --out "$OUT/$split" --split "$split" --device cuda
done
python -u -m lnn_regression.export --checkpoint "$OUT/best.pt" --out "$OUT/export"
for split in val test; do
  if [[ ! -s "$QKERAS/$split/metrics.json" || ! -s "$CONTROL/$split/metrics.json" ]]; then
    echo "Skipping $split comparison: QKeras or original GroupSum metrics are missing" >&2
    continue
  fi
  echo "Comparison on the $split split"
  python -u -m lnn_regression.compare \
    --metrics "$QKERAS/$split/metrics.json" "$CONTROL/$split/metrics.json" "$OUT/$split/metrics.json" \
    --labels "QKeras centered" "Original GroupSum" "Threshold supervision" \
    --out "$OUT/${split}_comparison.png"
done
