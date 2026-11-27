#!/bin/bash
set -euo pipefail

if (( $# < 3 || $# > 6 )); then
  printf 'Usage: %s PROCESS TRIALS_PER_JOB CLUSTER [NSIDE [SEED_BASE [RUN_NAME]]]\n' "$0" >&2
  exit 2
fi

JOB_ID="$1"
TRIALS_PER_JOB="$2"
CLUSTER_ID="$3"
export NSIDE="${4:-${NSIDE:-8}}"
SEED_BASE="${5:-2000}"
RUN_NAME="${6:-generalised_mc_toy}"

if [[ ! "${JOB_ID}" =~ ^(0|[1-9][0-9]{0,17})$ ||
      ! "${TRIALS_PER_JOB}" =~ ^[1-9][0-9]*$ ||
      ! "${CLUSTER_ID}" =~ ^(0|[1-9][0-9]*)$ ||
      ! "${SEED_BASE}" =~ ^(0|[1-9][0-9]{0,17})$ ]]; then
  printf 'Expected nonnegative integer process, cluster and seed base, and a positive trial count.\n' >&2
  exit 2
fi

if [[ ! "${RUN_NAME}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  printf 'Invalid run name: %s. Start with a letter or digit and use only letters, digits, underscores and hyphens.\n' "${RUN_NAME}" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED=$((SEED_BASE + JOB_ID))
export OUTPUT_DIR="${PROJECT_ROOT}/output/${RUN_NAME}/cluster_${CLUSTER_ID}/job_${JOB_ID}"
export MC_ARCHIVE_ONLY=1

# All trials in a job share one graph and report once.
exec bash "${PROJECT_ROOT}/bash/command_generalised_mc_toy.sh" \
  "${TRIALS_PER_JOB}" "${SEED}" "mc_${CLUSTER_ID}_${JOB_ID}"
