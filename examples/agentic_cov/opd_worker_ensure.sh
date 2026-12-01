#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SLIME_ROOT="$(cd "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
WORK_DIR="${OPD_WORK_DIR:-${HOME}/.local/state/llm4cov-opd}"
SCRIPT="${OPD_WORKER_SCRIPT:-${SCRIPT_DIR}/opd_worker.py}"
LOG="${WORK_DIR}/opd_worker.log"
PID_FILE="${WORK_DIR}/opd_worker.pid"

export OPD_SLIME_DIR="${OPD_SLIME_DIR:-${SLIME_ROOT}}"
export PYTHONPATH="${OPD_SLIME_DIR}/third_party/llm4cov_oss/src:${PYTHONPATH:-}"

if pgrep -f "${SCRIPT}" >/dev/null 2>&1; then
  echo "opd_worker already running"
  pgrep -af "${SCRIPT}"
  exit 0
fi

mkdir -p "${WORK_DIR}"
nohup /usr/bin/python3 "${SCRIPT}" >>"${LOG}" 2>&1 &
echo "$!" >"${PID_FILE}"
echo "started opd_worker pid=$(cat "${PID_FILE}") log=${LOG}"
