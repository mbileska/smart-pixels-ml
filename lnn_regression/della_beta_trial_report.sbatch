#!/bin/bash
#SBATCH --job-name=lnn-beta-report
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-beta-report-%j.out
set -euo pipefail
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR="$DATA/mplconfig"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
RUNS="$DATA/runs_centered"
REFERENCE="$RUNS/conv1d_slim_weighted_qat_learnable"
ACCEPTANCE="${REFERENCE}_beta_acceptance"
WIDE="${REFERENCE}_beta_y10"
QKERAS="$RUNS/reference_conv1d_slim_qkeras_centered"
OUT="$RUNS/weighted_qat_beta_trials"

mkdir -p "$MPLCONFIGDIR" "$OUT"
exec 9>"$OUT/.lock"
flock -n 9
TLX_SHA=$(git -C "$DATA/torchlogix-regression" rev-parse HEAD)
for run in "$REFERENCE" "$ACCEPTANCE" "$WIDE"; do
  test "$TLX_SHA" = "$(cat "$run/torchlogix.sha")"
done
for split in val test; do
  echo "β trial comparison on $split"
  python -u -m lnn_regression.compare \
    --metrics "$QKERAS/$split/metrics.json" "$REFERENCE/$split/metrics.json" \
              "$ACCEPTANCE/$split/metrics.json" "$WIDE/$split/metrics.json" \
    --labels "QKeras" "Learnable reference" "Acceptance weighted" "10 y kernels" \
    --out "$OUT/${split}_comparison.png"
done
python -u -m lnn_regression.beta_bias --device cuda \
  --data "$DATA/prepared/2frame_2bit" --checkpoint "$RUNS/conv1d_slim_charge_sum/best.pt" \
  --quantization "$RUNS/conv1d_slim_fixed_probe/quantization.json" \
  --learnable "$REFERENCE/best.pt" --acceptance "$ACCEPTANCE/best.pt" --wide "$WIDE/best.pt" \
  --qkeras "$QKERAS" --out "$OUT"
