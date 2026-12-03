#!/usr/bin/env bash
# Run from the checkout root. All generated assets and results are outside Git.
set -euo pipefail

run=knowledge/runs/run-meiji-codetr-dinov3-detection
comparison=knowledge/runs/run-meiji-player-model-comparison
assets=$(realpath -m "${CODINO_ASSETS:-outputs/tennis_scene/evaluate/co-detr-dinov3/assets}")
source_root=data/tennis_multiview/processed/meiji_4cam/benchmarks
export PYTHONPATH=".:$assets/Co-DETR:$assets/mmcv-v1.5.0:$assets/python-deps:$comparison"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

if [[ ${1:-} == setup ]]; then
    mkdir -p "$assets"
    checkout() {
        local url=$1 commit=$2 target=$3
        if [[ ! -d $target/.git ]]; then
            git init -q "$target"
            git -C "$target" fetch -q --depth=1 "$url" "$commit"
            git -C "$target" checkout -q --detach FETCH_HEAD
        fi
        [[ $(git -C "$target" rev-parse HEAD) == "$commit" ]]
        git -C "$target" diff --quiet HEAD
    }
    checkout https://github.com/Sense-X/Co-DETR.git 26653521e47157fdd819e764b4bb949057ea9f3b "$assets/Co-DETR"
    mmcv="$assets/mmcv-v1.5.0"
    checkout https://github.com/open-mmlab/mmcv.git 235c0253ab8806a2a2ee6954b4258a95358497ac "$mmcv"
    uv pip install --python .venv/bin/python --target "$assets/python-deps" --no-deps \
        addict==2.4.0 yapf==0.32.0 terminaltables==3.1.10 fairscale==0.4.13 \
        fvcore==0.1.5.post20221221 iopath==0.1.10 yacs==0.1.8 tabulate==0.9.0

    native="$assets/python-deps/codino-native"
    mkdir -p "$native"
    csrc="$mmcv/mmcv/ops/csrc"
    # CUDA 13 provides the native float/double atomics used by this translation unit.
    sed '/#include <THC\/THCAtomics.cuh>/d' "$csrc/pytorch/cuda/ms_deform_attn_cuda.cu" \
        > "$native/ms_deform_attn_cuda.cu"
    cp -- "$csrc/pytorch/nms.cpp" "$native/nms_dispatch.cpp"
    cat > "$native/bindings.cpp" <<'CPP'
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/types.h>

at::Tensor softnms_cpu(at::Tensor boxes, at::Tensor scores, at::Tensor dets,
                       float iou_threshold, float sigma, float min_score,
                       int method, int offset);
at::Tensor ms_deform_attn_cuda_forward(
    const at::Tensor& value, const at::Tensor& shapes, const at::Tensor& starts,
    const at::Tensor& locations, const at::Tensor& weights, int step);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("softnms", &softnms_cpu, py::arg("boxes"), py::arg("scores"),
        py::arg("dets"), py::arg("iou_threshold"), py::arg("sigma"),
        py::arg("min_score"), py::arg("method"), py::arg("offset"));
  m.def("ms_deform_attn_forward", [](
      const at::Tensor& value, const at::Tensor& shapes, const at::Tensor& starts,
      const at::Tensor& locations, const at::Tensor& weights, int step) {
    const c10::cuda::CUDAGuard guard(value.device());
    TORCH_CHECK(value.scalar_type() == at::kFloat &&
                locations.scalar_type() == at::kFloat &&
                weights.scalar_type() == at::kFloat,
                "MMCV 1.5 Co-DINO CUDA kernel requires FP32 tensors");
    return ms_deform_attn_cuda_forward(value, shapes, starts, locations, weights, step);
  }, py::arg("value"), py::arg("shapes"), py::arg("starts"),
     py::arg("locations"), py::arg("weights"), py::arg("im2col_step"));
}
CPP
    CUDA_VISIBLE_DEVICES="" TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=1 \
        .venv/bin/python - "$csrc" "$native" <<'PY'
import shutil
import sys
from pathlib import Path

from torch.utils.cpp_extension import load

source, build = map(Path, sys.argv[1:])
ops = load(
    name="codino_mmcv_ops",
    sources=[
        str(build / "bindings.cpp"),
        str(build / "ms_deform_attn_cuda.cu"),
        str(build / "nms_dispatch.cpp"),
        str(source / "pytorch/cpu/nms.cpp"),
    ],
    extra_include_paths=[str(source / "common"), str(source / "common/cuda")],
    extra_cflags=["-O2"],
    build_directory=str(build),
    verbose=True,
    with_cuda=True,
)
shutil.copy2(ops.__file__, build.parent / "codino_mmcv_ops.so")
PY
    # MMCV checks the names of every extension at import, including training ops.
    cat > "$mmcv/mmcv/_ext.py" <<'PY'
from codino_mmcv_ops import ms_deform_attn_forward as native_msda
from codino_mmcv_ops import softnms

CODINO_MMCV_COMMIT = "235c0253ab8806a2a2ee6954b4258a95358497ac"


def ms_deform_attn_forward(value, shapes, starts, locations, weights, im2col_step):
    # MMCV 1.5's native CUDA kernel accepts float and double only.
    # Keep the kernel arithmetic in FP32 at the AMP boundary.
    result = native_msda(
        value.float().contiguous(), shapes, starts, locations.float().contiguous(),
        weights.float().contiguous(), im2col_step,
    )
    return result.to(value.dtype)


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)

    def unavailable(*args, **kwargs):
        raise NotImplementedError(f"MMCV operator {name!r} is outside the Co-DINO inference build")

    return unavailable
PY
    exit
fi

if [[ $# -lt 2 ]]; then
    printf 'Usage: %s setup | MODEL ACTION [ARGS...]\n' "$0" >&2
    exit 2
fi
model=$1
action=$2
shift 2
case "$model" in
    codino-swin-l) weights="$assets/co_dino_5scale_swin_large_16e_o365tococo.pth" ;;
    codino-vit-l) weights="$assets/pytorch_model.pth" ;;
    *) printf 'Unknown Co-DINO model %s\n' "$model" >&2; exit 2 ;;
esac
runner=(.venv/bin/python -B -u "$run/codino.py" --model-id "$model"
    --upstream "$assets/Co-DETR" --weights "$weights")
cohort=(--source "$source_root/multiview-v1" --benchmark "$source_root/multiview-player-evaluation-v1")
case "$action" in
    cpu-smoke)
        exec env CUDA_VISIBLE_DEVICES="" "${runner[@]}" smoke --backend PT32 --device cpu \
            "${cohort[@]}" --official-check "$@"
        ;;
    gpu-smoke)
        : "${TENNIS_REPRO_DIR:?Run Co-DINO GPU smoke in the training queue}"
        out=$1
        shift
        mkdir -p -- "$out"
        realpath "$out" > "$TENNIS_REPRO_DIR/output_dir.txt"
        exec "${runner[@]}" smoke --backend PT16 --device cuda:0 \
            "${cohort[@]}" --output "$out/smoke.json" --frames 120 122 124 126 "$@"
        ;;
    export)
        exec env CUDA_VISIBLE_DEVICES="" "${runner[@]}" export "$@"
        ;;
    build|parity|precision-parity)
        exec "${runner[@]}" "$action" --device cuda:0 "$@"
        ;;
    accuracy)
        exec "${runner[@]}" accuracy --device cuda:0 "${cohort[@]}" "$@"
        ;;
    speed)
        exec "${runner[@]}" speed --device cuda:0 "$@"
        ;;
    assets)
        exec "${runner[@]}" assets "$@"
        ;;
    *) printf 'Unknown Co-DINO action %s\n' "$action" >&2; exit 2 ;;
esac
