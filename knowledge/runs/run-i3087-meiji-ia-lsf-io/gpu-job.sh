#!/usr/bin/env bash
set -euo pipefail
probe=$1
case_name=$2
export TZ=UTC
printf 'case=%s utc=%s\n' "$case_name" "$(date -u +%FT%T.%NZ)"
if [[ $(hostname) == "$(<"$probe/submit-host")" ]]; then
    printf 'execution_is_login_host=yes\n'
else
    printf 'execution_is_login_host=no\n'
fi
for name in CUDA_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES0 CUDA_DEVICE_ORDER NVIDIA_VISIBLE_DEVICES LSB_GPU_NUM LSB_GPU_ID LSB_GPU_REQ LSB_GPU_NEW_SYNTAX LSB_JOBID; do
    printf '%s=%s\n' "$name" "${!name-<unset>}"
done
nvidia-smi --query-gpu=index,compute_mode,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid --format=csv,noheader |
    awk 'NF {count++} END {print "compute_apps=" count+0}'
if [[ $case_name == once ]]; then
    exit 0
fi
signal_log="$probe/signals.$LSB_JOBID"
record() { printf '%s bash %s\n' "$(date +%s.%N)" "$1" >>"$signal_log"; }
trap 'record SIGINT' INT
trap 'record SIGTERM' TERM
trap 'record SIGHUP' HUP
trap 'record SIGQUIT' QUIT
record READY
python3 -u "$probe/gpu-signal.py" "$signal_log" &
child=$!
while true; do
    status=0
    wait "$child" || status=$?
    if ! kill -0 "$child" 2>/dev/null; then
        record "child_exit=$status"
        exit "$status"
    fi
done
