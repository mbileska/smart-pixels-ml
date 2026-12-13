#!/bin/bash
set -euo pipefail
BUNDLE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PART=${PART:-xcvu13p-flga2577-2-e}
CLOCK_NS=${CLOCK_NS:-25.0}
THREADS=${SLURM_CPUS_PER_TASK:-4}
command -v vivado >/dev/null || { echo "Load Vivado on the synthesis host first" >&2; exit 1; }
REPORTS="$BUNDLE/reports"
mkdir -p "$REPORTS"
exec 9>"$REPORTS/.lock"
flock -n 9
vivado -version > "$REPORTS/vivado_version.txt"

for variant in fixed learnable; do
  RUN="$REPORTS/$variant"
  mkdir -p "$RUN"
  (
    cd "$RUN"
    vivado -mode batch -source "$BUNDLE/weighted_vivado.tcl" \
      -tclargs "$BUNDLE/$variant" "$PART" "$CLOCK_NS" "$THREADS"
  )
done
{
  printf 'model\tpart\tclock_ns\tclb_luts\tclb_registers\tcarry_cells\tdsp_cells\tsetup_slack_ns\tdatapath_ns\n'
  for variant in fixed learnable; do
    printf '%s\t' "$variant"
    cat "$REPORTS/$variant/route_metrics.tsv"
  done
} > "$REPORTS/summary.tsv"
cat "$REPORTS/summary.tsv"
