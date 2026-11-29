#!/usr/bin/env bash
set -euo pipefail

run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
case "${1:-}" in
    prepare) script=fixed_inputs.py ;;
    smoke) script=check_val_replay.py ;;
    val|test) script=compare.py ;;
    review) script=render_examples.py ;;
    record) script=publish_metrics.py ;;
    *) printf '%s\n' 'usage: bash repro.sh {prepare|smoke|val|test|review|record} [arguments]' >&2; exit 2 ;;
esac
stage=$1
shift
cd -- "$(git -C "$run_dir" rev-parse --show-toplevel)"
# The fixed geometry and the paired cohorts retain verified NumPy mmap arrays.
limit=$(ulimit -Sn)
if [[ $limit != unlimited ]] && (( limit < 32768 )); then
    ulimit -Sn 32768
fi
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $stage == val || $stage == test ]]; then
    exec .venv/bin/python -B -u "$run_dir/$script" "$stage" "$@"
fi
exec .venv/bin/python -B -u "$run_dir/$script" "$@"
