#!/bin/bash
set -euo pipefail

# Optional arguments: trials, initial seed, run tag.
export TRIALS="${1:-10}"
export SEED="${2:-2001}"
export TAG="${3:-poisson_skymap_mc_toy}"

export NSIDE="${NSIDE:-8}"
if [[ ! "${NSIDE}" =~ ^[1-9][0-9]{0,8}$ ]] || (( NSIDE > 536870912 || (NSIDE & (NSIDE - 1)) != 0 )); then
  printf 'Invalid NSIDE=%s: expected a positive power of two up to 536870912 for NESTED HEALPix.\n' "${NSIDE}" >&2
  exit 2
fi
export SKY_NPIX="$((12 * NSIDE * NSIDE))"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
if [[ -f "${PROJECT_ROOT}/venv/bin/activate" ]]; then
  source "${PROJECT_ROOT}/venv/bin/activate"
fi

export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/poisson_config_mc_toy/${TAG}}"
export MPLCONFIGDIR="${OUTPUT_DIR}/.mplconfig"
export MPLBACKEND=Agg
mkdir -p "${OUTPUT_DIR}" "${MPLCONFIGDIR}"

# Physical settings used by the CSV.
export MODEL=s27 SPECIES=ibd CHANNEL=ibd
export RA=-60.0 DEC=-30.0 EPOCH_BASE=1635744156.328
export YIELD_IC=660000 YIELD_SK=7800 YIELD_SNOPLUS=280 YIELD_JUNO=7200
export BG_IC=1476000 BG_SK=0.1 BG_SNOPLUS=0.001 BG_JUNO=0.0015
export SEN_IC=94285 SEN_SK=1114 SEN_SNOPLUS=40 SEN_JUNO=1029
export DISTANCE=10 BIN_WIDTH=0.002
export WINDOW_START=-0.6 WINDOW_STOP=8.6 WINDOW_SIZE=9.2
export SIGMA_GND=0.01 IMPACT_RANGE=0.05 CACHE_HIST1=True

python -m snewpdag.trials.Simple Control -n "${TRIALS}" | \
python -m snewpdag --jsonlines --seed "${SEED}" --log INFO \
    snewpdag/data/poisson_config_mc_toy.csv
