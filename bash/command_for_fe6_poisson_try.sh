#!/bin/bash
set -euo pipefail

# Optional arguments: trials, initial seed (empty for a random seed), run tag.
export TRIALS="${1:-10}"
export SEED="${2:-}"
export TAG="${3:-fe6_poisson_try}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
if [[ -f "${PROJECT_ROOT}/venv/bin/activate" ]]; then
  source "${PROJECT_ROOT}/venv/bin/activate"
fi

OUTPUT_DIR="${PROJECT_ROOT}/output"
export MPLCONFIGDIR="${OUTPUT_DIR}/.mplconfig"
export MPLBACKEND=Agg
mkdir -p "${OUTPUT_DIR}" "${MPLCONFIGDIR}"

# Physical settings used by the CSV.
export MODEL=s27 SPECIES=ibd CHANNEL=ibd
export RA=-60.0 DEC=-30.0 PIXEL32=11990
export YIELD_SK=7800 YIELD_SNOPLUS=280 YIELD_JUNO=7200 YIELD_LVD=360
export DISTANCE=10 LAG_NBINS=200 LAG_WINDOW=1.0
export LAG_SCAN_LOW=-0.05 LAG_SCAN_HIGH=0.05 LAG_SCAN_STEP=0.0002
export LAG_LEAD_TIME=-0.1 LAG_SIGMA_FUDGE=1.0

set --
if [[ -n "${SEED}" ]]; then
  set -- --seed "${SEED}"
fi
python -m snewpdag.trials.Simple Control -n "${TRIALS}" | \
python -m snewpdag --jsonlines "$@" \
    snewpdag/data/fe6_poisson_try.csv
