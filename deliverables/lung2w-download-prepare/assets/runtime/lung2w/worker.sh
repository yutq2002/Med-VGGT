#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
run=runs/lung2w_20261222
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LUNG2W_SOURCE="${LUNG2W_SOURCE:-auto}"
python_bin="${LUNG2W_PYTHON:-python3}"
export LUNG2W_OBJECT_WORKERS=2
export MALLOC_ARENA_MAX=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=3
mkdir -p "$run/logs"
exec > >(tee -a "$run/logs/worker.log") 2>&1
"$python_bin" -B -m lung2w.limits || exit 78
child=""
stop_rc=0

request_stop() {
    stop_rc=$1
    if [[ -n $child ]]; then
        kill -TERM "$child" 2>/dev/null || true
    fi
}
trap 'request_stop 143' TERM
trap 'request_stop 130' INT

wait_for_child() {
    local status=0
    wait "$child" || status=$?
    # A trap can interrupt wait before the coordinator has drained its workers.
    if (( stop_rc != 0 )) && kill -0 "$child" 2>/dev/null; then
        wait "$child" || true
    fi
    child=""
    return "$status"
}
delay() {
    sleep "$1" &
    child=$!
    wait_for_child || true
    if (( stop_rc != 0 )); then exit "$stop_rc"; fi
}
save_exit() {
    printf '%s\n' "$1" > "$run/logs/.exit_code.$$"
    mv -f "$run/logs/.exit_code.$$" "$run/logs/exit_code"
}

while (( stop_rc == 0 )); do
    # Continue to reserve headroom for the original 1.5 mm segmentation models.
    gpu=$(nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits |
        awk -F', ' -v preferred="${LUNG2W_GPU:-}" '
        $3+0 >= 11500 && (preferred == "" || $1 == preferred || $2 == preferred) && $3+0 > most {
            selected=$2; most=$3+0
        } END {print selected}' || true)
    if (( stop_rc != 0 )); then exit "$stop_rc"; fi
    if [[ ! $gpu =~ ^GPU-[a-f0-9-]+$ ]]; then
        printf '%s Waiting for a GPU with at least 11500 MiB free\n' "$(date -Is)"
        delay 60
        continue
    fi
    export CUDA_VISIBLE_DEVICES="$gpu"
    printf '%s Launching NLST 256^3 on %s\n' "$(date -Is)" "$gpu"
    # Clear old markers only inside Python after the new process owns job.lock.
    "$python_bin" -B -u -m lung2w.pipeline &
    child=$!
    rc=0
    wait_for_child || rc=$?
    if (( rc == 76 )); then echo 'Another coordinator owns the lock'; exit "$rc"; fi
    if (( stop_rc != 0 )); then rc=$stop_rc; fi
    proof="$run/verified.json"
    if [[ -n "${LUNG2W_PILOT_ID:-}" ]]; then proof="$run/pilot_verified.json"; fi
    if (( rc == 0 )) && [[ ! -s "$proof" ]]; then
        echo "No final verification record despite exit 0"
        rc=78
    fi
    save_exit "$rc"
    case "$rc" in
        0) echo "Verification passed: $proof"; exit 0 ;;
        65) echo 'Review outstanding cases in needs_review.json'; exit 65 ;;
        78) echo 'Configuration, recovery or final audit is blocked. Check fatal.json'; exit 78 ;;
        130|143) echo 'Stopped by signal'; exit "$rc" ;;
    esac
    printf '%s exit=%d, recovering in 90s\n' "$(date -Is)" "$rc"
    delay 90
done
exit "$stop_rc"
