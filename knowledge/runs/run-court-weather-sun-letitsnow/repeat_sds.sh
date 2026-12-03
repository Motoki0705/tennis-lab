#!/usr/bin/env bash
# Run each measurement in a fresh process under the queue stage's GPU guard.
set -euo pipefail
output=$1
shift
command=("$@")

if [[ ${W2_PREFLIGHT:-0} != 1 ]]; then mkdir "$output"; fi

trial() {
  name=$1
  shift
  options=(--repeatability-sample "$output/$name.pth" "$@")
  workspace=(env -u CUBLAS_WORKSPACE_CONFIG)
  if [[ "$name" == deterministic-* ]]; then
    workspace=(env CUBLAS_WORKSPACE_CONFIG=:4096:8)
  fi
  if [[ ${W2_PREFLIGHT:-0} == 1 ]]; then
    "${workspace[@]}" CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
      "${command[0]}" "${command[@]:2}" "${options[@]}" --validate-only
  else
    "${workspace[@]}" "${command[@]}" "${options[@]}"
  fi
}

trial baseline-1
if [[ ${W2_PREFLIGHT:-0} != 1 ]]; then
  trial baseline-2
  trial baseline-3
fi
trial stripes-32 --vae-stripe-rows 32
trial cudnn-layout --vae-cudnn-layout
trial deterministic-1 --repeatability-deterministic
if [[ ${W2_PREFLIGHT:-0} != 1 ]]; then
  trial deterministic-2 --repeatability-deterministic
fi
