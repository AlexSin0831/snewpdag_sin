#!/usr/bin/env bash
set -euo pipefail

# model can be s27 or s11

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
mkdir -p output .mplconfig
export MPLCONFIGDIR="${PROJECT_ROOT}/.mplconfig"
if [[ -f "${PROJECT_ROOT}/venv/bin/activate" ]]; then
  source "${PROJECT_ROOT}/venv/bin/activate"
fi

python -m snewpdag.trials.Simple Control -n 10 | \
env MPLCONFIGDIR="${MPLCONFIGDIR}" \
    TAG=fe6_try \
    MODEL=s27 \
    SPECIES=ibd \
    CHANNEL=ibd \
    RA=-60.0 \
    DEC=-30.0 \
    PIXEL8=749 \
    PIXEL32=11990 \
    YIELD_SK=7800 \
    YIELD_SNOPLUS=280 \
    YIELD_JUNO=7200 \
    YIELD_LVD=360 \
    DISTANCE=10 \
python -m snewpdag --jsonlines snewpdag/data/fe6_try.csv
