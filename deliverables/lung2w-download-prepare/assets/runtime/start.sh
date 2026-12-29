#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
: "${LUNG2W_DATA:?Set LUNG2W_DATA to the dedicated output directory}"
python_bin="$(command -v "${LUNG2W_PYTHON:-python3}")"
python_bin="$(realpath -s "$python_bin")"
export LUNG2W_PYTHON="$python_bin"
export LUNG2W_DATA="$(realpath -m "$LUNG2W_DATA")"
export LUNG2W_SOURCE="${LUNG2W_SOURCE:-auto}"
case "$LUNG2W_SOURCE" in auto|nbia|idc) ;; *) echo "Invalid LUNG2W_SOURCE" >&2; exit 78 ;; esac
if [[ -n "${LUNG2W_PILOT_ID:-}" && ! "$LUNG2W_PILOT_ID" =~ ^[0-9]{6}$ ]]; then
    echo "LUNG2W_PILOT_ID must be a six-digit patient ID" >&2
    exit 78
fi
cpus="${LUNG2W_CPUS:-$("$python_bin" -B -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:4])))')}"
unit="${LUNG2W_UNIT:-lung2w-portable.service}"
run=runs/lung2w_20261222
if systemctl --user is-active --quiet "$unit"; then
    echo "Already running as $unit"
    exit 0
fi
mkdir -p "$LUNG2W_DATA" "$run"/{logs,tmp,pending,incoming}
if ! flock -n "$run/job.lock" true; then
    echo "This runtime already has an active coordinator" >&2
    exit 76
fi
env_args=()
for key in LUNG2W_PYTHON LUNG2W_DATA LUNG2W_SOURCE LUNG2W_GPU LUNG2W_PILOT_ID LUNG2W_RETRY_REVIEW https_proxy HTTPS_PROXY http_proxy HTTP_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY REQUESTS_CA_BUNDLE SSL_CERT_FILE; do
    if [[ -v $key ]]; then env_args+=("--setenv=$key=${!key}"); fi
done
exec systemd-run --user --collect --service-type=exec --unit="$unit" --same-dir \
    -p "CPUAffinity=$cpus" -p MemoryAccounting=yes -p MemoryHigh=4G -p MemoryMax=8G \
    -p KillMode=mixed -p TimeoutStopSec=30min -p Restart=on-failure -p RestartSec=90s \
    -p 'RestartPreventExitStatus=65 76 78 130 143' \
    "${env_args[@]}" /usr/bin/bash "$PWD/lung2w/worker.sh"
