#!/bin/bash
set -euo pipefail

# Arguments: job ID, trials per job, Condor cluster ID.
JOB_ID=$1
TRIALS_PER_JOB=$2
CLUSTER_ID=$3
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
source venv/bin/activate

SEED=$((2000 + JOB_ID))
export OUTPUT_DIR="${PROJECT_ROOT}/output/poisson_config_mc_toy/cluster_${CLUSTER_ID}/job_${JOB_ID}"

# Run all trials together so the graph retains its accumulated results.
bash "${PROJECT_ROOT}/bash/command_poisson_config_mc_toy.sh" \
  "${TRIALS_PER_JOB}" "${SEED}" "mc_${CLUSTER_ID}_${JOB_ID}"
