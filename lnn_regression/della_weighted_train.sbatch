#!/bin/bash
#SBATCH --job-name=lnn-weighted
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-weighted-%A_%a.out
set -euo pipefail
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR="$DATA/mplconfig"
RUNS="$DATA/runs_centered"
CONTROL="$RUNS/conv1d_slim_charge_sum"
FROZEN="$RUNS/conv1d_slim_fixed_probe"
QKERAS="$RUNS/reference_conv1d_slim_qkeras_centered"
VARIANTS=(fixed learnable)
WIRING=${VARIANTS[SLURM_ARRAY_TASK_ID % 2]}
SEED=$((42 + SLURM_ARRAY_TASK_ID / 2))
OUT="$RUNS/conv1d_slim_weighted_qat_$WIRING"
if [[ "$SEED" != 42 ]]; then OUT="${OUT}_s${SEED}"; fi
mkdir -p "$OUT" "$MPLCONFIGDIR"
exec 9>"$OUT/.lock"
flock -n 9
TLX_SHA=$(git -C "$DATA/torchlogix-regression" rev-parse HEAD)
test "$TLX_SHA" = "$(cat "$DATA/torchlogix-regression.sha")"
if [[ "$SEED" != 42 ]]; then
  for reference in "${VARIANTS[@]}"; do
    test "$TLX_SHA" = "$(cat "$RUNS/conv1d_slim_weighted_qat_$reference/torchlogix.sha")"
  done
fi
TLX_IMPORT=$(python -c 'import pathlib, torchlogix; print(pathlib.Path(torchlogix.__file__).resolve())')
if [[ "$TLX_IMPORT" != "$(realpath "$DATA/torchlogix-regression")/"* ]]; then
  echo "TorchLogix is importing from $TLX_IMPORT" >&2
  exit 1
fi
if [[ -s "$OUT/torchlogix.sha" ]]; then
  test "$TLX_SHA" = "$(cat "$OUT/torchlogix.sha")"
fi
printf '%s\n' "$TLX_SHA" > "$OUT/torchlogix.sha"
python -u -m lnn_regression.weighted_train \
  --data "$DATA/prepared/2frame_2bit" --checkpoint "$CONTROL/best.pt" \
  --quantization "$FROZEN/quantization.json" --out "$OUT" --wiring "$WIRING" \
  --device cuda --epochs 1000 --batch-size 5000 --seed "$SEED" --lr 0.0003
for split in val test; do
  echo "Weighted comparison on $split"
  python -u -m lnn_regression.compare \
    --metrics "$QKERAS/$split/metrics.json" "$FROZEN/$split/q8.json" "$OUT/$split/metrics.json" \
    --labels "QKeras centered" "Frozen 8-bit" "8-bit QAT, $WIRING wiring" \
    --out "$OUT/${split}_comparison.png"
done
