#!/usr/bin/env bash
# E035 and E036: train NAME [--resume RUN_ID], evaluate NAME RUN_ID main|all|causes|lasting,
# evaluate NAME RUN_ID geometry --beside RUN_ID, evaluate NAME RUN_ID chosen --generation
# GENERATION, curves NAME RUN_ID, or smoke. See selfcorrect/job.py.
# E037: fixed RUN_ID NAME... --predictions RUN_ID --estimates RUN_ID, see compression/fixed.py,
# and short RUN_ID NAME --mb-per-s NUMBER, see compression/short.py.
# E038: e038 check, e038 pilot|train [--resume RUN_ID], or e038 gradients RUN_ID, see
# rollout/job.py.
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}"
[[ ${LSB_QUEUE:-} == gpu && ${1:-} =~ ^(train|evaluate|curves|smoke|fixed|short|e038)$ ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
drawing="$root/cache/nvdiffrast-0.4.0"
(cd "$drawing" && sha256sum --quiet -c installed.sha256)
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$drawing${PYTHONPATH:+:$PYTHONPATH}"
module=selfcorrect.job
if [[ $1 =~ ^(fixed|short)$ ]]; then module=compression.$1; shift; fi
if [[ $1 == e038 ]]; then module=rollout.job; shift; fi
exec "$root/venv/bin/python" -u -m "src.tasks.mono_scene_fm.$module" "$@"
