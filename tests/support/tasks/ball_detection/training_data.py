"""Tiny production-format camera clips with explicitly specified facts."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    Camera,
    MeijiClip,
    MeijiClipInfo,
    MeijiFrame,
    Split,
    TrackNetClip,
    TrackNetFrame,
    WebClip,
    WebFrame,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.ball_detection.data.selection import Selection, TrainingInputs

_SHA = "a" * 64
CONFIG = Path(__file__).resolve().parents[4] / "src/tasks/ball_detection/configs"


def training_config(
    root: Path, *, frames: int = 2, names: tuple[str, ...] = ("tracknet",)
) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG), version_base="1.3"):
        cfg = compose(config_name="train")
    cfg.paths.data_root = str(root)
    cfg.data.datasets = [
        dict(name=name, root=f"ball_detection/{name}") for name in names
    ]
    cfg.data.train_sampling.windows_per_epoch = 9
    cfg.data.batch_size = 2
    cfg.data.num_workers = 0
    cfg.data.pin_memory = False
    cfg.data.image_size = [48, 64]
    cfg.data.heatmap_size = [24, 32]
    cfg.model.num_frames = frames
    for entry in cfg.data.augmentation.values():
        entry.enabled = False
    return cast(DictConfig, cfg)


def inputs(root: Path, name: str) -> TrainingInputs:
    selected = Selection.model_validate(
        dict(
            datasets=[dict(name=name, root=f"ball_detection/{name}")],
            teacher="observed_only",
            source_weights=None,
        )
    )
    return TrainingInputs(selected, root.joinpath)


def _header(
    key: str, count: int, size: tuple[int, int], *, fps: str = "30"
) -> dict[str, Any]:
    shard, image_index = clip_paths(key)
    return dict(
        clip_id=key,
        image_size=size,
        native_size=size,
        frame_count=count,
        fps=fps,
        time_base=str(1 / Fraction(fps)),
        shard=shard,
        image_index=image_index,
        annotation_sha256=_SHA,
        media_sha256=_SHA,
    )


def _pixels(i: int, size: tuple[int, int]) -> np.ndarray:
    image: np.ndarray = np.empty((size[1], size[0], 3), dtype=np.uint8)
    image[:] = (11, 30 + i % 100, 200)
    return image


def tracknet(
    root: Path,
    splits: Sequence[Split],
    kinds: Sequence[str],
    *,
    xy: tuple[int, int] = (10, 20),
) -> None:
    directory = root / "ball_detection/tracknet"
    directory.parent.mkdir(parents=True, exist_ok=True)
    size = (64, 48)
    with dataset_writer(directory, "tracknet") as writer:
        records = []
        for split in splits:
            clip = TrackNetClip(
                dataset="tracknet",
                recording_id=split,
                pts_source="nominal_fps",
                annotation=f"annotations/{split}/clip.csv",
                original_annotation_available=True,
                **_header(f"tracknet/{split}/clip", len(kinds), size),
            )
            rows = []
            for i, kind in enumerate(kinds):
                x, y = xy if kind else (None, None)
                rows.append(
                    TrackNetFrame.model_validate(
                        dict(
                            frame_index=i,
                            pts=i,
                            filename=f"{i:04d}.jpg",
                            visibility={"observed": 1, "occlusion_estimated": 3, "": 0}[
                                kind
                            ],
                            kind=kind or None,
                            raw_x=x,
                            raw_y=y,
                            raw_status=0 if kind else None,
                            stored_x=x,
                            stored_y=y,
                            event="none" if kind else "unlabeled",
                        )
                    )
                )
            writer.encode_clip(
                clip, ((row, _pixels(i, size)) for i, row in enumerate(rows))
            )
            records.append((clip, split))
        writer.publish(records)


def point(
    kind: str = "observed",
    track: str = "b1",
    *,
    xy: tuple[float, float] = (10.0, 20.0),
    support: tuple[int, int] | None = None,
) -> BallObservation:
    located = None if kind in {"unresolved", "out_of_frame"} else xy
    return BallObservation.model_validate(
        dict(
            track_id=track,
            kind=kind,
            xy_image=located,
            xy_native=located,
            occluded=kind == "occlusion_estimated",
            reported_visibility={
                "observed": "visible",
                "occlusion_estimated": "occluded",
            }.get(kind, kind),
            support_frames=support,
            confidence=None,
        )
    )


def web_frame(
    i: int,
    *balls: BallObservation,
    notes: str = "",
    reviewed: bool = True,
    target: bool = True,
) -> WebFrame:
    return WebFrame(
        frame_index=i,
        pts=i,
        source_frame_index=None,
        source_pts=None,
        is_target=target,
        reviewed=reviewed,
        notes=notes,
        break_before=False,
        balls=balls,
    )


def web(
    root: Path,
    clips: Iterable[tuple[Split, str, list[WebFrame]]],
    *,
    size: tuple[int, int] = (64, 48),
    fps: str = "30",
) -> None:
    directory = root / "ball_detection/web"
    directory.parent.mkdir(parents=True, exist_ok=True)
    with dataset_writer(directory, "web") as writer:
        records = []
        for split, name, rows in clips:
            key = f"{split}__{name}"
            clip = WebClip(
                dataset="web",
                recording_id=split,
                annotation=f"annotations/{key}.jsonl",
                title=name,
                annotation_status="partial",
                annotation_issues=(),
                source_media_sha256=None,
                source_time_base=None,
                **_header(f"chat_annotation/{key}", len(rows), size, fps=fps),
            )
            writer.encode_clip(
                clip, ((row, _pixels(i, size)) for i, row in enumerate(rows))
            )
            records.append((clip, split))
        writer.publish(records)


def meiji(
    root: Path,
    splits: Sequence[Split],
    n: int,
    *,
    scale: int = 1,
    xy: tuple[float, float] = (10.0, 20.0),
) -> None:
    directory = root / "ball_detection/meiji"
    directory.parent.mkdir(parents=True, exist_ok=True)
    size = (64, 48)
    native = (64 * scale, 48 * scale)
    with dataset_writer(directory, "meiji") as writer:
        records = []
        for split in splits:
            rec = {"train": "video_002", "val": "video_000", "test": "video_001"}[split]
            folder = f"recordings/{rec}/clips/clip_000"
            cameras = tuple(
                Camera(
                    camera_id=f"cam{i}",
                    source_path=f"cam{i}.mp4",
                    source_frame_start=0,
                    source_frame_end=n - 1,
                    source_fps=30.0,
                    offset_sec=0.0,
                    letterbox=None,
                )
                for i in range(3)
            )
            info = MeijiClipInfo(
                clip_id=f"{rec}/clip_000",
                frame_count=n,
                native_size=native,
                fps=30.0,
                global_start_sec=0.0,
                global_end_sec=n / 30,
                sync_source="test",
                sync_sha256=None,
                clip_sha256=_SHA,
                events_sha256=None,
                split_sha256=None,
                exported_at="now",
                cameras=cameras,
            )
            writer.sidecar(f"{folder}/clip.json", info)
            for camera in cameras:
                name = camera.camera_id
                header = _header(f"meiji/{rec}/clip_000/{name}", n, size)
                header["native_size"] = native
                clip = MeijiClip(
                    dataset="meiji",
                    recording_id=rec,
                    camera_id=name,
                    annotation=f"{folder}/{name}.jsonl",
                    recording_kind="3cam",
                    clip_info=f"{folder}/clip.json",
                    events=None,
                    created_by="test",
                    reviewed_at=None,
                    review_sha256=None,
                    annotation_notes=None,
                    track_scope=None,
                    **header,
                )
                ball = point(xy=xy).model_copy(
                    update={"xy_native": (xy[0] * scale, xy[1] * scale)}
                )
                rows = [
                    MeijiFrame(
                        frame_index=i,
                        pts=i,
                        point=ball,
                        annotation_pts=i,
                        time_seconds=i / 30,
                        notes=None,
                        break_before=False,
                        segment_id=0,
                        coordinate_source=None,
                        normalized_xy=(xy[0] / 64, xy[1] / 48),
                        review_decision=None,
                        image_score=None,
                        occlusion_estimation=None,
                    )
                    for i in range(n)
                ]
                writer.encode_clip(
                    clip, ((row, _pixels(i, size)) for i, row in enumerate(rows))
                )
                records.append((clip, split))
        writer.publish(records)
