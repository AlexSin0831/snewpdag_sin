#!/bin/bash
set -euo pipefail

# Optional arguments: trials, initial seed (empty for a random seed), run tag.
export TRIALS="${1:-2}"
export SEED="${2:-}"
export TAG="${3:-poisson_skymap_single}"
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
export RA=60.0 DEC=30.0 EPOCH_BASE=1635744156.328
export PIXEL8=18 PIXEL32=297
export YIELD_IC=660000 YIELD_SK=7800 YIELD_SNOPLUS=280 YIELD_JUNO=7200
export BG_IC=1476000 BG_SK=0.1 BG_SNOPLUS=0.001 BG_JUNO=0.0015
export SEN_IC=94285 SEN_SK=1114 SEN_SNOPLUS=40 SEN_JUNO=1029
export DISTANCE=10 BIN_WIDTH=0.002
export WINDOW_START=-0.5 WINDOW_SIZE=2.0
export SIGMA_GND=0.005 IMPACT_RANGE=2.0 CACHE_HIST1=True

set --
if [[ -n "${SEED}" ]]; then
  set -- --seed "${SEED}"
fi
python -m snewpdag.trials.Simple Control -n "${TRIALS}" | \
python -m snewpdag --jsonlines "$@" --log INFO \
    snewpdag/data/fe7.csv
