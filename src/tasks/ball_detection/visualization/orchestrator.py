"""Orchestrate clip-level ball detection prediction visualizations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Literal, cast

import torch
from omegaconf import DictConfig, OmegaConf

from src.tasks.ball_detection.configuration import (
    BallRuntimePaths,
    require_external_outputs,
    validate_overlay,
)
from src.tasks.ball_detection.inference import BallDetectionPredictor
from src.tasks.ball_detection.visualization.api.predict import (
    build_mdd_frames,
    predict_clip,
)
from src.tasks.ball_detection.visualization.io.clip import load_clip_sequence
from src.tasks.ball_detection.visualization.io.manifest import build_overlay_manifest
from src.tasks.ball_detection.visualization.rendering import (
    DrawStyle,
    LayoutStyle,
    render_animation_frames,
    render_overlay_frames,
)
from src.tasks.ball_detection.visualization.rendering.markers import (
    OverlayMarker,
    RingStyle,
    TrailStyle,
)
from src.tasks.base.visualization.gif import save_gif
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathResolver, PathRole
from src.utils.configuration.sequences import (
    parse_float_triplet as _parse_float_triplet,
)
from src.utils.configuration.sequences import (
    parse_hw as _parse_hw,
)
from src.utils.configuration.sequences import (
    parse_rgb as _parse_rgb,
)
from src.utils.device import resolve_device
from src.utils.io import save_json
from src.utils.video.writer import VideoWriter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved runtime settings for ball detection visualization."""

    dataset_dir: Path
    clip_id: str
    checkpoint: Path
    checkpoint_role: PathRole
    save: Path
    device: torch.device
    fps: float | None
    window_stride: int
    inference_batch_size: int
    sequence_length: int
    image_size_hw: tuple[int, int]
    peak_threshold: float
    start_frame: int
    max_frames: int | None
    normalize_imagenet: bool
    imagenet_mean: tuple[float, float, float]
    imagenet_std: tuple[float, float, float]
    gif_loop: int
    info: bool
    clip_label: str
    draw: DrawStyle
    layout: Literal["grid_2x2", "overlay"]
    grid: LayoutStyle
    overlay_output_width: int
    overlay_frame_stride: int
    overlay_styles: tuple[OverlayMarker, ...]
    overlay_ring: RingStyle
    overlay_trail: TrailStyle
    resolver: PathResolver
    subpixel_refine: bool
    strict: bool
    weights_only: bool
    resolved_config: dict[str, Any]


def build_runtime_config(cfg: DictConfig) -> RuntimeConfig:
    """Build runtime config from composed Hydra config."""
    vis = cfg.visualization
    layout = str(vis.layout)
    if layout not in {"grid_2x2", "overlay"}:
        raise ValueError("visualization.layout must be 'grid_2x2' or 'overlay'.")
    validate_overlay(vis.overlay)
    overlay_output_width = int(vis.overlay.output_width)
    run = cfg.run
    data_cfg = cfg.data
    metrics_cfg = cfg.metrics
    paths = BallRuntimePaths.from_config(cfg)

    dataset_dir = paths.data(str(vis.dataset_dir))
    clip_id = str(vis.clip_id)
    checkpoint = paths.checkpoint_input(vis, "checkpoint", path="visualization")
    save_path = paths.artifact(str(vis.save))
    require_external_outputs([dataset_dir], save_path)

    image_size_hw = _parse_hw(data_cfg.image_size, name="data.image_size")
    sequence_length = int(cfg.model.num_frames)
    window_stride = int(vis.window_stride)
    if window_stride <= 0 or window_stride > sequence_length:
        raise ValueError(
            f"visualization.window_stride must be in [1, {sequence_length}], got {window_stride}."
        )

    inference_batch_size = int(vis.inference_batch_size)
    if inference_batch_size <= 0:
        raise ValueError("visualization.inference_batch_size must be positive.")

    fps = None if vis.fps is None else float(vis.fps)
    if fps is None and layout != "overlay":
        raise ValueError("visualization.fps=null requires overlay layout")
    if fps is not None and (not isfinite(fps) or fps <= 0):
        raise ValueError("visualization.fps must be positive.")

    max_frames_raw = vis.max_frames
    max_frames = None if max_frames_raw is None else int(max_frames_raw)
    if max_frames is not None and max_frames <= 0:
        raise ValueError("visualization.max_frames must be positive when set.")
    start_frame = int(vis.start_frame)
    if start_frame < 0:
        raise ValueError("visualization.start_frame must be nonnegative.")

    normalize_cfg = data_cfg.augmentation.normalize_imagenet
    normalize_imagenet = bool(normalize_cfg.enabled)
    imagenet_mean = _parse_float_triplet(
        normalize_cfg.mean,
        name="data.augmentation.normalize_imagenet.mean",
    )
    imagenet_std = _parse_float_triplet(
        normalize_cfg.std,
        name="data.augmentation.normalize_imagenet.std",
    )

    draw_cfg = vis.draw
    layout_cfg = vis.grid
    gif_cfg = vis.gif

    return RuntimeConfig(
        dataset_dir=dataset_dir,
        clip_id=clip_id,
        checkpoint=checkpoint.path,
        checkpoint_role=checkpoint.role,
        save=save_path,
        device=resolve_device(str(run.device)),
        fps=fps,
        window_stride=window_stride,
        inference_batch_size=inference_batch_size,
        sequence_length=sequence_length,
        image_size_hw=image_size_hw,
        peak_threshold=float(vis.peak_threshold),
        start_frame=start_frame,
        max_frames=max_frames,
        normalize_imagenet=normalize_imagenet,
        imagenet_mean=imagenet_mean,
        imagenet_std=imagenet_std,
        gif_loop=int(gif_cfg.loop),
        info=bool(vis.info),
        clip_label=clip_id,
        draw=DrawStyle(
            gt_radius=int(draw_cfg.gt_radius),
            pred_radius=int(draw_cfg.pred_radius),
            thickness=int(draw_cfg.thickness),
            gt_color_rgb=_parse_rgb(
                draw_cfg.gt_color_rgb, name="visualization.draw.gt_color_rgb"
            ),
            pred_color_rgb=_parse_rgb(
                draw_cfg.pred_color_rgb, name="visualization.draw.pred_color_rgb"
            ),
            text_color_rgb=_parse_rgb(
                draw_cfg.text_color_rgb, name="visualization.draw.text_color_rgb"
            ),
            muted_text_color_rgb=_parse_rgb(
                draw_cfg.muted_text_color_rgb,
                name="visualization.draw.muted_text_color_rgb",
            ),
        ),
        layout=cast(Literal["grid_2x2", "overlay"], layout),
        overlay_output_width=overlay_output_width,
        overlay_frame_stride=int(vis.overlay.frame_stride),
        overlay_styles=tuple(cast(OverlayMarker, name) for name in vis.overlay.styles),
        overlay_ring=RingStyle(**dict(vis.overlay.ring)),
        overlay_trail=TrailStyle(**dict(vis.overlay.trail)),
        grid=LayoutStyle(
            header_height=int(layout_cfg.header_height),
            tile_gap=int(layout_cfg.tile_gap),
            text_scale=float(layout_cfg.text_scale),
            text_thickness=int(layout_cfg.text_thickness),
            background_rgb=_parse_rgb(
                layout_cfg.background_rgb, name="visualization.grid.background_rgb"
            ),
            panel_label_height=int(layout_cfg.panel_label_height),
        ),
        resolver=paths.resolver,
        subpixel_refine=bool(metrics_cfg.subpixel_refine),
        strict=bool(vis.strict),
        weights_only=bool(vis.weights_only),
        resolved_config=cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
    )


def run_visualization(cfg: RuntimeConfig) -> int:
    """Save a clip GIF, with a companion H.264 MP4 for overlays."""
    clip = load_clip_sequence(
        dataset_dir=cfg.dataset_dir,
        clip_id=cfg.clip_id,
        sequence_length=cfg.sequence_length,
        image_size_hw=cfg.image_size_hw,
        max_frames=cfg.max_frames,
        start_frame=cfg.start_frame,
        normalize_imagenet=False,
        imagenet_mean=cfg.imagenet_mean,
        imagenet_std=cfg.imagenet_std,
        render_width=cfg.overlay_output_width if cfg.layout == "overlay" else None,
    )

    logger.info("Loaded clip %s with %d frames.", cfg.clip_label, len(clip.frame_names))
    gif_fps = (
        overlay_playback_fps(cfg.fps, clip.source_fps, cfg.overlay_frame_stride)
        if cfg.layout == "overlay" else cast(float, cfg.fps)
    )
    if cfg.info:
        logger.info("Checkpoint: %s", cfg.checkpoint)
        logger.info("Save path: %s", cfg.save)
        logger.info("Sequence length: %d", cfg.sequence_length)
        logger.info("Window stride: %d", cfg.window_stride)
        return 0

    predictor = BallDetectionPredictor.load_from_checkpoint(
        cfg.checkpoint,
        resolver=cfg.resolver,
        checkpoint_role=cfg.checkpoint_role,
        device=cfg.device,
        subpixel_refine=cfg.subpixel_refine,
        strict=cfg.strict,
        weights_only=cfg.weights_only,
    )
    normalization = predictor.image_normalization
    if cfg.normalize_imagenet != normalization.enabled or (
        normalization.enabled and (
            cfg.imagenet_mean != normalization.mean or cfg.imagenet_std != normalization.std
        )
    ):
        raise ValueError("Visualization normalization must match the saved checkpoint preprocessing.")
    if cfg.image_size_hw != predictor.image_size_hw:
        raise ValueError(
            f"data.image_size {cfg.image_size_hw} must match the input size of the "
            f"checkpoint's training {predictor.image_size_hw}."
        )
    predictions = predict_clip(
        predictor=predictor,
        clip=clip,
        sequence_length=cfg.sequence_length,
        window_stride=cfg.window_stride,
        inference_batch_size=cfg.inference_batch_size,
        image_size_hw=cfg.image_size_hw,
        peak_threshold=cfg.peak_threshold,
    )
    frames_rgb = [frame.cpu().numpy() for frame in clip.render_frames_rgb]
    pred_visibility = [bool(value.item()) for value in predictions.visibility]
    if cfg.layout == "overlay":
        coords = [_coord_tensor_to_tuple(coord) for coord in predictions.coords_normalized]
        manifest = build_overlay_manifest(
            dataset_dir=cfg.dataset_dir,
            clip_id=cfg.clip_id,
            frame_names=clip.frame_names,
            start_frame=cfg.start_frame,
            checkpoint=cfg.checkpoint,
            resolved_config=cfg.resolved_config,
        )
        manifest["playback"] = {
            "source_fps": clip.source_fps,
            "frame_stride": cfg.overlay_frame_stride,
            "gif_fps": gif_fps,
            "inference_frames": len(clip.frame_names),
            "rendered_frames": len(clip.frame_names[::cfg.overlay_frame_stride]),
        }
        manifest["rendered_frame_names"] = list(clip.frame_names[::cfg.overlay_frame_stride])
        for style in cfg.overlay_styles:
            save_path = cfg.save if len(cfg.overlay_styles) == 1 else cfg.save.parent / style / cfg.save.name
            require_external_outputs(
                [cfg.dataset_dir], save_path, save_path.with_suffix(".mp4"), save_path.parent / "manifest.json"
            )
            rendered_frames = render_overlay_frames(
                frames_rgb=frames_rgb,
                pred_coords_normalized=coords,
                pred_visibility=pred_visibility,
                draw=cfg.draw,
                style=style,
                ring=cfg.overlay_ring,
                trail=cfg.overlay_trail,
                frame_stride=cfg.overlay_frame_stride,
            )
            save_gif(frames_rgb=rendered_frames, path=save_path, fps=gif_fps, loop=cfg.gif_loop)
            video_path = save_path.with_suffix(".mp4")
            with VideoWriter(video_path, fps=gif_fps) as writer:
                for frame_rgb in rendered_frames:
                    writer.write_frame(frame_rgb)
            outputs = {
                name: {"path": str(path), "sha256": dual_sha256(path)}
                for name, path in (("gif", save_path), ("mp4", video_path))
            }
            save_json(
                {**manifest, "overlay_style": style, "outputs": outputs},
                save_path.parent / "manifest.json",
            )
            logger.info("Saved %s overlay to %s and %s", style, save_path, video_path)
            del rendered_frames
    else:
        rendered_frames = render_animation_frames(
            frames_rgb=frames_rgb,
            frame_names=clip.frame_names,
            mdd_frames_rgb=build_mdd_frames(predictor=predictor, clip=clip),
            pred_coords_px=[
                _coord_tensor_to_tuple(coord) for coord in predictions.coords_px
            ],
            pred_visibility=pred_visibility,
            pred_confidences=[float(value.item()) for value in predictions.confidences],
            pred_heatmaps=[heatmap.cpu().numpy() for heatmap in predictions.heatmaps],
            peak_threshold=cfg.peak_threshold,
            clip_label=cfg.clip_label,
            draw=cfg.draw,
            layout=cfg.grid,
        )
        save_gif(
            frames_rgb=rendered_frames,
            path=cfg.save,
            fps=cast(float, cfg.fps),
            loop=cfg.gif_loop,
        )
        logger.info("Saved clip visualization to %s", cfg.save)
    return 0


def overlay_playback_fps(fps: float | None, source_fps: float, frame_stride: int) -> float:
    """Resolve explicit playback fps or source-speed playback after rendering stride."""
    if not isfinite(source_fps) or source_fps <= 0 or frame_stride <= 0:
        raise ValueError("Overlay source_fps and frame_stride must be positive and finite")
    result = source_fps / frame_stride if fps is None else fps
    if not isfinite(result) or not 0 < result <= 100:
        raise ValueError("Overlay GIF fps must be in (0, 100] for 10ms timing")
    return result


def _coord_tensor_to_tuple(coord: torch.Tensor) -> tuple[float, float]:
    return float(coord[0].item()), float(coord[1].item())
