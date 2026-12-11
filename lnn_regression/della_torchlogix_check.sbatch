#!/bin/bash
#SBATCH --job-name=lnn-tlx-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:1
#SBATCH --output=/scratch/gpfs/IOJALVO/mb7126/lnn_regression/lnn-tlx-check-%j.out
set -euo pipefail
DATA=/scratch/gpfs/IOJALVO/mb7126/lnn_regression
module load anaconda3/2026.7
conda activate "$DATA/torchlogix_regression_env"
cd "$SLURM_SUBMIT_DIR"
export MPLCONFIGDIR="$DATA/mplconfig"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
mkdir -p "$MPLCONFIGDIR"
python -u - "$DATA" <<'PY'
import pathlib
import subprocess
import sys

import torch
import torchlogix

data = pathlib.Path(sys.argv[1])
repo = data / "torchlogix-regression"
expected = (data / "torchlogix-regression.sha").read_text().strip()
head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
if head != expected or not pathlib.Path(torchlogix.__file__).resolve().is_relative_to(repo.resolve()):
    raise SystemExit("TorchLogix checkout or editable import differs from the pinned regression revision")
if not torch.cuda.is_available():
    raise SystemExit("This check requires a CUDA allocation")
print(f"TorchLogix {head} from {torchlogix.__file__}; CUDA {torch.cuda.get_device_name()}")
PY
python -u -m lnn_regression.torchlogix_contract
RUNS="$DATA/runs_centered"
for wiring in fixed learnable; do
  python -u -m lnn_regression.weighted_train --check-only --device cuda --wiring "$wiring" \
    --data "$DATA/prepared/2frame_2bit" --checkpoint "$RUNS/conv1d_slim_charge_sum/best.pt" \
    --quantization "$RUNS/conv1d_slim_fixed_probe/quantization.json"
done
