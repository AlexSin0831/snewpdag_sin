#!/bin/bash
set -euo pipefail

# Optional arguments: initial seed, run tag.
SEED="${1:-2000}"
export SEED
export TAG="${2:-generalised_poisson_single_toy}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
if [[ -f "${PROJECT_ROOT}/venv/bin/activate" ]]; then
  source "${PROJECT_ROOT}/venv/bin/activate"
fi

export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/generalised_single_toy/${TAG}}"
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
export WINDOW_START=-0.6 WINDOW_STOP=8.6
read -r WINDOW_SIZE WINDOW_NBINS < <(
  python - "${WINDOW_START}" "${WINDOW_STOP}" "${BIN_WIDTH}" <<'PY'
import sys
from decimal import Decimal

start, stop, bin_width = map(Decimal, sys.argv[1:])
if not all(value.is_finite() for value in (start, stop, bin_width)):
    raise SystemExit('Window endpoints and bin width must be finite.')
if stop <= start or bin_width <= 0:
    raise SystemExit('WINDOW_STOP must exceed WINDOW_START, and BIN_WIDTH must be positive.')
size = stop - start
nbins = size / bin_width
if nbins != nbins.to_integral_value():
    raise SystemExit('The window duration must be an integer multiple of BIN_WIDTH.')
print(size, int(nbins))
PY
)
export WINDOW_SIZE WINDOW_NBINS
export SIGMA_GND=0.01 IMPACT_RANGE=0.05 CACHE_HIST1=True

python -m snewpdag.trials.Simple Control -n 1 | \
python -m snewpdag --jsonlines --seed "${SEED}" --log INFO \
    snewpdag/data/generalised_poisson_config_single_toy.csv
