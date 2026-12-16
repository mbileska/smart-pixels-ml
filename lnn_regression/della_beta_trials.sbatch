#!/bin/bash
#SBATCH --job-name=lnn-beta-trial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-beta-trial-%A_%a.out
set -euo pipefail
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR="$DATA/mplconfig"
RUNS="$DATA/runs_centered"
REFERENCE="$RUNS/conv1d_slim_weighted_qat_learnable"
case "$SLURM_ARRAY_TASK_ID" in
  0) SEED=42; VARIANT=beta_acceptance ;;
  1) SEED=42; VARIANT=beta_y10 ;;
  2) SEED=43; VARIANT=beta_acceptance ;;
  3) SEED=44; VARIANT=beta_acceptance ;;
  *) echo "Unknown β trial $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
if [[ "$SEED" != 42 ]]; then REFERENCE="${REFERENCE}_s$SEED"; fi
OUT="${REFERENCE}_$VARIANT"

mkdir -p "$OUT" "$MPLCONFIGDIR"
exec 9>"$OUT/.lock"
flock -n 9
TLX_SHA=$(git -C "$DATA/torchlogix-regression" rev-parse HEAD)
test "$TLX_SHA" = "$(cat "$REFERENCE/torchlogix.sha")"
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
  --data "$DATA/prepared/2frame_2bit" --checkpoint "$RUNS/conv1d_slim_charge_sum/best.pt" \
  --quantization "$RUNS/conv1d_slim_fixed_probe/quantization.json" --reference "$REFERENCE/best.pt" \
  --out "$OUT" --wiring learnable --variant "$VARIANT" \
  --device cuda --epochs 1000 --batch-size 5000 --seed "$SEED" --lr 0.0003
