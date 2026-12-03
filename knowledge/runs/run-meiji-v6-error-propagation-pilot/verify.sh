#!/usr/bin/env bash
# Run from the repository root using a fresh PostgreSQL 17 database and owner team.
set -euo pipefail
run=knowledge/runs/run-meiji-v6-error-propagation-pilot
c5=knowledge/runs/run-i2939-meiji-analytics-comparison
c14=knowledge/runs/run-i3276-meiji-v6-analytics
: "${OUT:?}" "${OWNER:?}" "${DATABASE_URL:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source "$c5/v5-pins.sh"
export RELEASE_ROOT="$MEIJI_ROOT/benchmarks/multiview-v6"
export MANIFEST_SHA256=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
export LINKS_SHA256=1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10
export LINKS_DIR="$MEIJI_ROOT/benchmarks/multiview-v6-identity/$MANIFEST_SHA256/match_default"
printf '%s  %s\n' f6cd65e6b93c5883110ea49272ccc8c928c165860aa155f2427c4e702b0a46a4 "$RELEASE_ROOT/SHA256SUMS" | sha256sum --check
mkdir -p "$OUT"
.venv/bin/python "$run/verify_control.py"
bash "$c5/prepare.sh" --reuse-auto
bash "$c14/repro.sh" v6 --reuse-contexts
(cd "$OUT" && sha256sum --check "$OLDPWD/$c14/v6-reference-sha256.txt")
cmp "$OUT/SHA256SUMS" "$c14/v6-reference-sha256.txt"
