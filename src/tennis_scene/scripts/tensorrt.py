"""Export and build TensorRT FP16 engines for scene reconstruction."""

from __future__ import annotations

import argparse
import fcntl
import os
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from hydra import compose, initialize_config_dir

from src.submodules.models.dino.onnx_export import export_dino_onnx
from src.submodules.models.gvhmr.onnx_export import ROTARY_MAX_FRAMES, export_gvhmr_onnx
from src.submodules.models.rfdetr.onnx_export import export_rfdetr_onnx
from src.submodules.models.rtmpose.pose2d import ONNX_OPSET as RTMPOSE_OPSET
from src.submodules.models.rtmpose.pose2d import load_rtmpose_x
from src.submodules.smpl_assets import require_smpl_asset
from src.submodules.vendor.gvhmr.hmr2 import load_hmr2
from src.submodules.vendor.gvhmr.vitpose import build_vitpose_huge
from src.tasks.player_association.appearance.encoders import (
    CLIP_REID_PROFILE,
    ClipReIDEncoder,
    encoder_weights,
)
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.pipeline.runtime.model_resources import (
    clip_tensorrt,
    dino_tensorrt,
    gvhmr_tensorrt,
    hmr2_tensorrt,
    rfdetr_tensorrt,
    rtmpose_tensorrt,
    vitpose_tensorrt,
)
from src.tennis_scene.pipeline.runtime.tensorrt_assets import TensorRTModel
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.device import resolve_device
from src.utils.models.tensorrt_artifacts import (
    EXPORT_MANIFEST,
    ExportManifest,
    InputProfile,
)
from src.utils.models.tensorrt_build import build_bundle, export_bundle
from src.utils.models.tensorrt_runtime import (
    TensorRTRunner,
    engine_environment,
    tensorrt_module,
)
from src.utils.paths import PROJECT_ROOT

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.tensorrt",
    fields=(
        BoundaryPathField(
            "directory", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "export_manifest", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.FILE,
            must_exist=True, required=False,
        ),
    ),
)


def export_image_model(path: Path, model: torch.nn.Module, spec: TensorRTModel, *, opset: int = 19) -> None:
    """Export an image model with one dynamic batch dimension."""
    pixels = spec.inputs["pixels"]
    batch = spec.batch_multiplier
    with torch.no_grad():
        torch.onnx.export(
            model,
            (
                torch.zeros(
                    batch, *pixels.shape[1:], dtype=getattr(torch, pixels.dtype)
                ),
            ),
            str(path),
            input_names=list(spec.inputs),
            output_names=list(spec.outputs),
            dynamic_axes={name: {0: "batch"} for name in (*spec.inputs, *spec.outputs)},
            opset_version=opset,
            dynamo=False,
        )


class _HMR2Bindings(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.hmr = model

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor = self.hmr({"img": pixels})
        return result


class _ClipBindings(torch.nn.Module):
    def __init__(self, visual: torch.nn.Module) -> None:
        super().__init__()
        self.visual = visual

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return torch.cat(self.visual(pixels), dim=-1)


def _align_hmr2_token(
    _module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    # HMR2 creates its singleton token in FP32. Follow the export context dtype.
    return (args[0].to(kwargs["context"].dtype), *args[1:]), kwargs


def _model_spec(
    cfg: PipelineRuntimeConfig, model: str, image_size: Sequence[int] | None = None,
) -> TensorRTModel:
    config = cfg.people
    if model == "dino":
        if image_size is None:
            raise ValueError("DINO export requires --image-size HEIGHT WIDTH after resize")
        height, width = image_size
        return dino_tensorrt(config, height, width)
    if image_size is not None:
        raise ValueError("--image-size is used only for DINO")
    if model == "clip":
        checkpoint = encoder_weights(
            CLIP_REID_PROFILE,
            checkpoint_root=cfg.roots.checkpoint_root,
            external_root=cfg.roots.external_asset_root,
        )
        return clip_tensorrt(checkpoint)
    if model == "rfdetr-l":
        _, rf_runtime = config.rfdetr_settings()
        return rfdetr_tensorrt(config, rf_runtime.batch_size)
    return {
        "vitpose": vitpose_tensorrt,
        "hmr2": hmr2_tensorrt,
        "gvhmr": gvhmr_tensorrt,
        "rtmpose-x": rtmpose_tensorrt,
    }[model](config)


def _export_model(
    directory: Path, cfg: PipelineRuntimeConfig, model: str, spec: TensorRTModel,
    *, keep_mask_reference: bool = False,
) -> None:
    config = cfg.people
    def export(path: Path) -> None:
        if model == "dino":
            height, width = spec.inputs["pixels"].shape[-2:]
            export_dino_onnx(
                config.dino_checkpoint, config.dino_repository, path, height, width
            )
            return
        if model == "gvhmr":
            export_gvhmr_onnx(config.gvhmr_checkpoint, path, keep_mask_reference=keep_mask_reference)
            return
        if model == "rfdetr-l":
            export_rfdetr_onnx(spec.assets["checkpoint"], path, spec.inputs["input"].shape[0])
            return
        if model == "rtmpose-x":
            export_image_model(path, load_rtmpose_x(spec.assets["checkpoint"]).half(), spec, opset=RTMPOSE_OPSET)
            return
        image_model: torch.nn.Module
        if model == "vitpose":
            image_model = build_vitpose_huge(
                str(config.vitpose_checkpoint), head_config=config.runtime.vitpose.head
            )
        elif model == "hmr2":
            mean = config.smpl_assets.hmr2_mean_params
            require_smpl_asset(mean, "hmr2_mean_params")
            hmr = load_hmr2(str(config.hmr2_checkpoint), mean_params_path=mean)
            hmr.smpl_head.transformer.register_forward_pre_hook(
                _align_hmr2_token, with_kwargs=True
            )
            image_model = _HMR2Bindings(hmr)
        else:
            image_model = _ClipBindings(
                ClipReIDEncoder(CLIP_REID_PROFILE, spec.assets["checkpoint"]).model
            )
        export_image_model(path, image_model.half().eval(), spec)

    export_bundle(
        directory,
        model=spec.model,
        settings=spec.settings,
        sources=spec.assets,
        export=export,
    )


def _profile(
    export: ExportManifest, *, opt_batch: int, max_batch: int, frames: Sequence[int] | None,
) -> dict[str, InputProfile]:
    batch_multiplier = 2 if export.settings.get("flip_test") is True else 1
    if not 1 <= opt_batch <= max_batch:
        raise ValueError("Expected 1 <= opt-batch <= max-batch")
    batches = (1, opt_batch, max_batch)
    is_gvhmr = export.model == "gvhmr_siga24_denoiser"
    if is_gvhmr and frames is None:
        raise ValueError("GVHMR TensorRT requires --frames MIN OPT MAX")
    if not is_gvhmr and frames is not None:
        raise ValueError("--frames is used only for GVHMR")
    if export.model == "rfdetr-l":
        spec = export.inputs["input"]
        batch = spec.shape[0]
        if batch < 1 or opt_batch != batch or max_batch != batch:
            raise ValueError(f"RF-DETR-L export fixes batch {batch}; use --opt-batch {batch} --max-batch {batch}")
        return {"input": InputProfile(minimum=spec.shape, optimum=spec.shape, maximum=spec.shape)}
    if frames is not None:
        minimum, optimum, maximum = frames
        if not 1 <= minimum <= optimum <= maximum <= ROTARY_MAX_FRAMES:
            raise ValueError(
                f"Expected 1 <= min frames <= opt frames <= max frames <= {ROTARY_MAX_FRAMES}"
            )
    profiles = {}
    for name, spec in export.inputs.items():
        if frames is not None and name != "length":
            dims = tuple((batch, length, *spec.shape[2:])
                         for batch, length in zip(batches, frames, strict=True))
        else:
            dims = tuple(
                (batch_multiplier * batch, *spec.shape[1:]) for batch in batches
            )
        profiles[name] = InputProfile(minimum=dims[0], optimum=dims[1], maximum=dims[2])
    return profiles


def _prepare_bundle(
    root: Path, cfg: PipelineRuntimeConfig, model: str, spec: TensorRTModel, *,
    device: torch.device, batch: int, workspace_mib: int, frames: Sequence[int] | None,
) -> None:
    def check(directory: Path) -> None:
        bundle = spec.bind(directory, device=str(device), batch_size=batch, require_environment=True)
        if frames is not None:
            for name, expected in _profile(bundle.export, opt_batch=batch, max_batch=batch, frames=frames).items():
                bundle.engine.profiles[name].require(expected.maximum, tensor=name)
        TensorRTRunner(bundle, device)

    root.parent.mkdir(parents=True, exist_ok=True)
    # Shared checkpoint roots may be used by more than one checkout.
    parent_fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(parent_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another TensorRT preparation is using {root.parent}; retry after it finishes.") from error
        if root.exists() or root.is_symlink():
            check(root)
            print(f"[{model}] Verified existing bundle at {root}", flush=True)
            return
        print(f"[{model}] Building bundle for {root}", flush=True)
        with TemporaryDirectory(prefix=f".{root.name}-prepare-", dir=root.parent) as stage:
            directory = Path(stage) / root.name
            _export_model(directory, cfg, model, spec)
            manifest = ExportManifest.model_validate_json((directory / EXPORT_MANIFEST).read_bytes())
            build_bundle(
                directory,
                _profile(manifest, opt_batch=batch, max_batch=batch, frames=frames),
                device=device,
                workspace_bytes=workspace_mib * 1024**2,
                detailed_profiling=model in {"gvhmr", "rtmpose-x"},
            )
            check(directory)
            if root.exists() or root.is_symlink():
                raise FileExistsError(f"TensorRT bundle appeared during preparation: {root}")
            directory.rename(root)
        print(f"[{model}] Published verified bundle at {root}", flush=True)
    finally:
        os.close(parent_fd)


def _prepare_defaults(cfg: PipelineRuntimeConfig, device: torch.device) -> None:
    print(f"TensorRT build environment: {engine_environment(device, tensorrt_module())}", flush=True)
    people = cfg.people
    rf, pose = people.rfdetr_settings()[1], people.rtmpose_settings()[1]
    runtime = people.runtime
    for model, engines, batch, workspace_mib, frames in (
        ("rfdetr-l", rf.engines, rf.batch_size, 2048, None),
        ("rtmpose-x", pose.engines, pose.batch_size, 1536, None),
        ("hmr2", runtime.hmr2.backend.engines, runtime.hmr2.batch_size, 1536, None),
        ("clip", runtime.clip_reid.backend.engines, runtime.clip_reid.batch_size, 1536, None),
        ("gvhmr", runtime.gvhmr.backend.engines, runtime.gvhmr.batch_size, 1536, (2, 177, cfg.sampling_max_frames)),
    ):
        root, = engines
        _prepare_bundle(
            root, cfg, model, _model_spec(cfg, model), device=device, batch=batch,
            workspace_mib=workspace_mib, frames=frames,
        )


def _pipeline(overrides: list[str]) -> PipelineRuntimeConfig:
    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "src/tennis_scene/configs"), version_base="1.3",
    ):
        raw = compose(config_name="pipeline", overrides=overrides)
    return PipelineRuntimeConfig.from_config(raw, bind_inputs=False, bind_event_detection=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    export = actions.add_parser(
        "export", help="Export the configured model to typed ONNX"
    )
    export.add_argument("model", choices=("vitpose", "hmr2", "clip", "dino", "gvhmr", "rfdetr-l", "rtmpose-x"))
    export.add_argument("directory", type=Path)
    export.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    export.add_argument("--keep-mask-reference", action="store_true", help="Retain the original GVHMR ONNX graph for ORT comparison")
    export.add_argument(
        "--override", action="append", default=[], help="Pipeline Hydra override"
    )
    build = actions.add_parser(
        "build", help="Build a plan from a completed ONNX export"
    )
    build.add_argument("directory", type=Path)
    build.add_argument("--device", default="cuda:0")
    build.add_argument("--opt-batch", type=int, default=1)
    build.add_argument("--max-batch", type=int, default=1)
    build.add_argument("--frames", type=int, nargs=3, metavar=("MIN", "OPT", "MAX"))
    build.add_argument("--workspace-mib", type=int, default=1536)
    prepare = actions.add_parser(
        "prepare", help="Build missing default scene engines in ckpt/ and check all five",
    )
    prepare.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "prepare":
        device = resolve_device(args.device)
        torch.backends.mha.set_fastpath_enabled(False)
        _prepare_defaults(_pipeline([]), device)
        return
    directory = (PROJECT_ROOT / args.directory.expanduser()).resolve()
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=PROJECT_ROOT,
        checkpoint_root=PROJECT_ROOT,
        artifact_root=directory,
        output_root=directory,
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    path_values = {"directory": directory}
    if args.action == "build":
        if args.workspace_mib < 1:
            parser.error("--workspace-mib must be positive")
        path_values["export_manifest"] = directory / EXPORT_MANIFEST
    paths = PATH_BOUNDARY.validate(path_values, resolver=PathResolver(roots))
    args.directory = paths.declared("directory").path
    if args.action == "export":
        if args.keep_mask_reference and args.model != "gvhmr":
            parser.error("--keep-mask-reference is used only for GVHMR")
        cfg = _pipeline(args.override)
        spec = _model_spec(cfg, args.model, args.image_size)
        torch.backends.mha.set_fastpath_enabled(False)
        _export_model(args.directory, cfg, args.model, spec, keep_mask_reference=args.keep_mask_reference)
    else:
        manifest = ExportManifest.model_validate_json(
            paths.declared("export_manifest").path.read_bytes()
        )
        result = build_bundle(
            args.directory,
            _profile(manifest, opt_batch=args.opt_batch, max_batch=args.max_batch, frames=args.frames),
            device=torch.device(args.device),
            workspace_bytes=args.workspace_mib * 1024**2,
            detailed_profiling=manifest.model in {"gvhmr_siga24_denoiser", "rtmpose-x"},
        )
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
