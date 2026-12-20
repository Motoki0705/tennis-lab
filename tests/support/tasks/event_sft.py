from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np

from src.tasks.event_vlm.camera_layout import (
    composed_frame_size,
    layout_for_camera_count,
)
from src.tasks.event_vlm.db_qa import sha256_file_stream
from src.tasks.event_vlm.db_qa.schema import (
    AnswerSpec,
    CameraOriginSpec,
    DbQaRecord,
    EvidenceRef,
    SplitName,
    VideoWindowSpec,
)
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    FrameClock,
    GroundTruth,
    TargetView,
    Window,
    WindowView,
)
from src.tasks.event_vlm.sft import INPUT_PINS, VERSION
from src.tasks.event_vlm.sft.chat import make_example
from src.tasks.event_vlm.sft.release import SCHEMA
from src.tasks.event_vlm.sft.training import bundle as a1_bundle
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS
from src.tasks.event_vlm.web_events import SPLIT_USES
from src.utils.io import write_json_atomic, write_jsonl

_FAKE_SHA = "a" * 64


def _make_db_qa_record(
    *,
    split: SplitName = "train",
    media_sha256: dict[str, str] | None = None,
    cameras: int = 4,
    cell_size: tuple[int, int] = (16, 16),
) -> DbQaRecord:
    camera_ids = tuple(f"cam{i}" for i in range(cameras))
    layout = layout_for_camera_count(cameras)
    origins = {
        f"cam{i}": CameraOriginSpec(
            camera_id=f"cam{i}",
            offset_sec=float(i),
            source_fps=10.0,
            source_frame_start=i * 10,
            source_frame_end=i * 10 + 9,
        )
        for i in range(cameras)
    }
    spans = {f"cam{i}": (i * 10, i * 10 + 10) for i in range(cameras)}
    window = VideoWindowSpec(
        clip_id="video_000/clip_000",
        start_frame=0,
        stop_frame=10,
        start_global_sec=0.0,
        stop_global_sec=1.0,
        extends_beyond_clip_end=False,
        next_clip_guard_sec=None,
        fps=10.0,
        sampling_mode="uniform",
        sample_frames=(2, 5, 8),
        sample_relative_sec=(0.2, 0.5, 0.8),
        camera_ids=camera_ids,
        camera_origins=origins,
        camera_physical_frame_spans=spans,
        layout=layout,
        cell_size=cell_size,
        composed_size=composed_frame_size(cell_size, layout),
        estimated_video_tokens=64,
    )
    return DbQaRecord(
        question_id=f"q_{split}_{cameras}",
        variant_id=f"v_{split}_{cameras}",
        question_type="contact_classification",
        split=split,
        dataset_id="meiji_4cam",
        video_id="video_000",
        clip_id="video_000/clip_000",
        match_point_key="p001",
        target_frames=(5,),
        question="Classify the ball contact at t=0.5s.",
        answer=AnswerSpec(
            answer_type="contact_a1",
            value={"status": "resolved", "kind": "shot", "subtype": "serve_overhead"},
            answer_bucket="shot/serve_overhead",
        ),
        window=window,
        evidence=(
            EvidenceRef(
                table="ball_events",
                row_id=1001,
                role="anchor",
                provenance="annotation",
            ),
        ),
        provenance_tier="tier1_direct",
        provenance_tags=("annotation",),
        snapshot_sha256=_FAKE_SHA,
        v4_manifest_sha256=_FAKE_SHA,
        gt_release_sha256=None,
        media_sha256=media_sha256 or {},
    )


def _write_color_mp4(
    path: Path, frame_colors: list[tuple[int, int, int]], *, first_pts: int = 0
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for index, rgb in enumerate(frame_colors):
            arr: np.ndarray[Any, Any] = np.zeros((16, 16, 3), dtype=np.uint8)
            arr[:, :, 0] = rgb[0]
            arr[:, :, 1] = rgb[1]
            arr[:, :, 2] = rgb[2]
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = first_pts + index
            frame.time_base = Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _write_qa_records(path: Path, records: list[DbQaRecord]) -> None:
    write_jsonl(path, [record.model_dump(mode="json") for record in records])


def _write_a1_release(data_root: Path, split: SplitName) -> tuple[Path, str]:
    root = data_root / VERSION
    path = root / split / "web/window.mp4"
    _write_color_mp4(path, [(180, 35, 40)] * 21)
    asset = Asset(path=path.name, sha256=sha256_file_stream(path))
    clock = FrameClock(first_pts=0, pts_step=1024, time_base=(1, 10240))
    candidate = Candidate(
        candidate_id=f"web/{split}/10",
        clip_id=f"web/{split}",
        split=split,
        source="web_annotation",
        original_frame=10,
        original_fps=(10, 1),
        camera_views=(
            TargetView(camera_id="cam0", pts=10 * 1024, time_base=(1, 10240)),
        ),
        ground_truth=GroundTruth(
            event_id="contact",
            original_frame=10,
            kind="bounce",
            subtype="bounce",
            annotation_status="certain",
        ),
    )
    window = Window(
        candidate_id=candidate.candidate_id,
        clip_id=candidate.clip_id,
        split=split,
        original_fps=candidate.original_fps,
        clip_frames=21,
        source_start=0,
        source_stop=21,
        target_frame=10,
        camera_views=(
            WindowView(
                camera_id="cam0",
                source=asset,
                video=asset,
                size=(16, 16),
                source_clock=clock,
                window_clock=clock,
            ),
        ),
    )
    examples = root / split / "examples.jsonl"
    write_jsonl(examples, [make_example(candidate, window).model_dump(mode="json")])
    value: dict[str, Any] = {
        "schema_version": SCHEMA,
        "version": VERSION,
        "inputs": INPUT_PINS,
        "partitions": {
            split: {
                "use": SPLIT_USES[split],
                "examples": {
                    "path": examples.relative_to(root).as_posix(),
                    "sha256": sha256_file_stream(examples),
                },
            },
        },
    }
    if split == "train":
        value["source_manifest_sha256"] = a1_bundle.SOURCE_SHA256
    manifest = root / "manifest.json"
    write_json_atomic(manifest, value)
    return root, sha256_file_stream(manifest)


def _prepare_args(
    root: Path,
    manifest_sha: str,
    qa_path: Path,
    bundle: Path,
    cache: Path,
    output: Path,
) -> list[str]:
    return [
        "prepare-mixed-train",
        "--inputs",
        str(root),
        "--manifest-sha256",
        manifest_sha,
        "--db-qa-jsonl",
        str(qa_path),
        "--db-qa-bundle",
        str(bundle),
        "--db-qa-bundle-sha256",
        sha256_file_stream(bundle / "manifest.json"),
        "--cache",
        str(cache),
        "--output",
        str(output),
    ]


def _model_snapshot(cache: Path) -> Path:
    spec = MODEL_SPECS["M2"]
    repo_id: str = spec.repo_id
    revision: str = spec.revision
    snapshot = (
        cache / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
    )
    write_json_atomic(snapshot / "config.json", {"model_type": "qwen3_5"})
    return snapshot
