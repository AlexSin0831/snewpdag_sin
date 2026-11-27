#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
mkdir -p output .mplconfig
export MPLCONFIGDIR="${PROJECT_ROOT}/.mplconfig"
if [[ -f "${PROJECT_ROOT}/venv/bin/activate" ]]; then
  source "${PROJECT_ROOT}/venv/bin/activate"
fi

python -m snewpdag.trials.Simple Control -n 1000 | \
env MPLCONFIGDIR="${MPLCONFIGDIR}" \
    TAG=fe5_try \
    MODEL=s27 \
    SPECIES=ibd \
    CHANNEL=ibd \
    RA=-60.0 \
    DEC=-30.0 \
    PIXEL8=749 \
    PIXEL16=2997 \
    YIELD_SK=7800 \
    YIELD_SNOPLUS=280 \
    YIELD_JUNO=7200 \
    YIELD_LVD=360 \
    DISTANCE=10 \
python -m snewpdag --jsonlines --seed 1 snewpdag/data/fe5_try.csv
