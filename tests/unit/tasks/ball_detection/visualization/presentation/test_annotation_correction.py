"""Classification, strict retained-input validation and real CPU video export."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from numpy.typing import NDArray
from omegaconf import DictConfig
from PIL import Image

from src.tasks.ball_detection.data.datasets.contracts import BallObservation as Ball
from src.tasks.ball_detection.data.datasets.contracts import Split, WebClip, clip_paths
from src.tasks.ball_detection.data.datasets.contracts import (
    WebFrame as BallFrameAnnotation,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.ball_detection.visualization.presentation.annotation_correction import (
    comparison_layout,
    draw_comparison_frame,
    playback_frames,
    run_visualization,
)
from src.tasks.ball_detection.visualization.presentation.annotation_correction_config import (
    build_runtime_config,
)
from src.tasks.ball_detection.visualization.presentation.annotation_correction_frames import (
    open_frame_input,
)
from src.tasks.ball_detection.visualization.presentation.annotation_correction_inputs import (
    Candidate,
    Correction,
    classify_frame,
    load_comparison,
    rank_clips,
)
from src.tasks.base.annotation.media import encode_video, probe_video
from src.utils.checksum import dual_sha256 as sha256_file
from src.utils.paths import PROJECT_ROOT


def _peak(x: float, y: float, score: float = 0.9) -> Candidate:
    return Candidate(center_px=[x, y], score=score)


def _ball(
    center: list[float] | None, *, status: str = "visible", track_id: str = "ball"
) -> Ball:
    kind = {
        "visible": "observed",
        "occluded": "unresolved" if center is None else "occlusion_estimated",
    }.get(status, status)
    result: Ball = Ball.model_validate(
        dict(
            track_id=track_id,
            kind=kind,
            xy_native=center,
            xy_image=None if center is None else [v / 2 for v in center],
            occluded=status == "occluded",
            reported_visibility=status,
            confidence=None,
            support_frames=[0, 2] if status == "interpolated" else None,
        )
    )

    return result


def _frame(*balls: Ball, reviewed: bool = True, index: int = 0) -> BallFrameAnnotation:
    return BallFrameAnnotation(
        frame_index=index,
        pts=index,
        source_frame_index=None,
        source_pts=None,
        is_target=True,
        reviewed=reviewed,
        balls=tuple(balls),
        break_before=False,
        notes="",
    )


@pytest.mark.parametrize(
    "peaks,frame,expected",
    [
        ([_peak(10, 10)], _frame(_ball([10, 10])), "agree"),
        ([_peak(10, 10)], _frame(_ball([18, 10])), "agree"),
        ([_peak(10, 10)], _frame(_ball([18.001, 10])), "moved"),
        ([_peak(10, 10), _peak(50, 50, 0.5)], _frame(_ball([58, 50])), "rerank"),
        ([_peak(10, 10)], _frame(_ball([50, 50])), "moved"),
        ([], _frame(_ball([50, 50])), "added"),
        ([], _frame(_ball([50, 50], status="occluded")), "added"),
        ([], _frame(_ball([50, 50], status="interpolated")), "added"),
        ([_peak(10, 10)], _frame(), "removed"),
        ([_peak(10, 10)], _frame(_ball(None, status="out_of_frame")), "removed"),
        ([_peak(10, 10)], _frame(_ball(None, status="unresolved")), "removed"),
        ([], _frame(_ball(None, status="occluded")), "both_none"),
        ([], _frame(), "both_none"),
        ([_peak(10, 10)], _frame(_ball([50, 50]), reviewed=False), "unreviewed"),
        ([], _frame(reviewed=False), "unreviewed"),
    ],
)
def test_classify_every_class_and_inclusive_radius(
    peaks: list[Candidate], frame: BallFrameAnnotation, expected: str
) -> None:
    assert classify_frame(peaks, frame, 8) == expected


@pytest.mark.parametrize(
    "positions,expected",
    [
        ([[10, 10], [50, 50]], "rerank"),
        ([[50, 50], [90, 90]], "moved"),
        ([[10, 10], None], "removed"),
        ([[90, 90], None], "removed"),
    ],
)
def test_multiple_tracks_take_strongest_class(
    positions: list[list[float] | None], expected: str
) -> None:
    frame = _frame(
        *[
            _ball(
                position,
                status="unresolved" if position is None else "visible",
                track_id=f"b{i}",
            )
            for i, position in enumerate(positions)
        ]
    )
    peaks = [_peak(10, 10), _peak(50, 50, 0.5)]
    assert classify_frame(peaks, frame, 8) == expected
    # No proposals: a located track outranks a null-position track.
    assert classify_frame([], frame, 8) == Correction.ADDED
    assert (
        classify_frame(peaks, frame.model_copy(update={"reviewed": False}), 8)
        == Correction.UNREVIEWED
    )


@pytest.mark.parametrize("radius", [0, -1, float("nan"), float("inf"), True])
def test_invalid_radius_is_rejected(radius: float) -> None:
    with pytest.raises(ValueError, match="radius"):
        classify_frame([], _frame(), radius)


@dataclass(frozen=True)
class Inputs:
    root: Path
    campaign: Path
    video: Path
    manifest_path: Path
    annotation_path: Path
    cache_path: Path


def _save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def inputs(tmp_path: Path) -> Inputs:
    root, campaign = tmp_path / "annotations", tmp_path / "campaign"
    video = root / "videos/source/testclip.mp4"
    video.parent.mkdir(parents=True)
    frames = [
        av.VideoFrame.from_ndarray(
            np.full((90, 160, 3), (30 + i * 10, 60, 90), dtype=np.uint8), format="rgb24"
        )
        for i in range(8)
    ]
    encode_video(
        video,
        width=160,
        height=90,
        time_base=Fraction(1, 1000),
        rate=Fraction(10),
        frames=((frame, i * 100, 100) for i, frame in enumerate(frames)),
        crf=17,
        preset="fast",
    )
    timeline = probe_video(video)
    annotation_frames = [
        _frame(_ball([30, 30]), index=0),
        _frame(_ball([30, 30]), index=1),
        _frame(_ball([90, 60]), index=2),
        _frame(_ball([50, 30], status="occluded"), index=3),
        _frame(index=4),
        _frame(index=5),
        _frame(_ball([30, 30]), reviewed=False, index=6),
        _frame(_ball(None, status="out_of_frame"), index=7),
    ]
    dataset = root / "web"
    clip_id = "chat_annotation/video__testclip"
    shard, index_path = clip_paths(clip_id)
    meta = WebClip(
        dataset="web",
        clip_id=clip_id,
        recording_id="video",
        frame_count=8,
        native_size=(160, 90),
        image_size=(80, 45),
        fps=str(timeline.rate),
        time_base=str(timeline.time_base),
        shard=shard,
        image_index=index_path,
        annotation="annotations/video__testclip.jsonl",
        annotation_sha256="a" * 64,
        media_sha256=sha256_file(video),
        title="fixture",
        annotation_status="partial",
        annotation_issues=("One unreviewed frame",),
        source_time_base=None,
        source_media_sha256=None,
    )
    with dataset_writer(dataset, "web") as writer:
        writer.encode_clip(
            meta,
            (
                (
                    r.model_copy(update={"pts": timeline.pts[i]}),
                    np.full((45, 80, 3), i * 10, np.uint8),
                )
                for i, r in enumerate(annotation_frames)
            ),
        )
        writer.publish([(meta, "train")])
    peaks = [
        [_peak(30, 30)],
        [_peak(10, 10), _peak(30, 30, 0.5)],
        [_peak(10, 10)],
        [],
        [_peak(10, 10)],
        [],
        [_peak(10, 10)],
        [],
    ]
    cache = {
        "schema": "campaign_ball_candidates.v1",
        "proposals_only": True,
        "identity": {
            "video_sha256": meta.media_sha256,
            "checkpoint_sha256": "b" * 64,
            "threshold": 0.05,
            "max_peaks": 3,
        },
        "frames": {
            str(i): {"candidates": [p.model_dump() for p in ps]}
            for i, ps in enumerate(peaks)
        },
    }
    result = Inputs(
        dataset,
        campaign,
        video,
        dataset / "clips.jsonl",
        dataset / meta.annotation,
        campaign / "cache/cands_ball/video__testclip.json",
    )
    _save(result.cache_path, cache)
    return result


def _comparison(inputs: Inputs):
    return load_comparison(
        BallDataset(inputs.root, "web"), inputs.campaign, "video__testclip", radius_px=8
    )


def _config(
    inputs: Inputs, *, mode: str = "rank", overrides: Sequence[str] = ()
) -> DictConfig:
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs"),
    ):
        return compose(
            config_name="visualize_annotation_correction",
            overrides=[
                f"paths.data_root={inputs.root.parent}",
                f"paths.campaign_dir={inputs.campaign}",
                f"paths.output_root={inputs.root.parent / 'runs'}",
                f"mode={mode}",
                "clip_id=null",
                "frames.range=null",
                "dataset_dir=web",
                *overrides,
            ],
        )


def test_selected_material_defaults_are_reproducible(inputs: Inputs) -> None:
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_detection/configs"),
    ):
        config = compose(
            config_name="visualize_annotation_correction",
            overrides=[
                f"paths.campaign_dir={inputs.campaign}",
                f"paths.data_root={inputs.root.parent / 'data'}",
                f"paths.output_root={inputs.root.parent / 'runs'}",
            ],
        )
    runtime = build_runtime_config(config)
    assert runtime.mode == "render"
    assert runtime.clip_id == "csu_MWYHS8k__3b250a3c0ef22d47__f000002998-000003776"
    assert runtime.frame_range == (217, 517)
    assert runtime.frame_source == "dataset"
    assert runtime.dataset_dir == inputs.root.parent / "data/ball_detection/web"
    assert (runtime.width, runtime.height) == (1920, 1080)
    assert runtime.hold_on_change_frames == 0


def test_reader_and_width_scaled_radius(inputs: Inputs) -> None:
    clip = _comparison(inputs)
    assert list(clip.corrections) == [
        "agree",
        "rerank",
        "moved",
        "added",
        "removed",
        "both_none",
        "unreviewed",
        "both_none",
    ]
    assert clip.radius_px == pytest.approx(8 * 160 / 1920)
    info = clip.input_manifest()
    assert info["checkpoint_sha256"] == "b" * 64
    assert info["annotation"]["sha256"] == sha256_file(inputs.annotation_path)
    assert info["candidate_cache"]["sha256"] == sha256_file(inputs.cache_path)


@pytest.mark.parametrize(
    "case,match",
    [
        ("schema", "schema"),
        ("proposals", "proposals_only"),
        ("identity", "identity"),
        ("order", "descending"),
        ("missing", "every manifest frame"),
        ("extra_frame", "every manifest frame"),
        ("outside", "outside image"),
        ("nonfinite", "finite"),
    ],
)
def test_candidate_validation_rejects_bad_inputs(
    inputs: Inputs, case: str, match: str
) -> None:
    data = json.loads(inputs.cache_path.read_text())
    if case == "schema":
        data["schema"] = "unknown.v1"
    elif case == "proposals":
        data["proposals_only"] = False
    elif case == "identity":
        data["identity"]["video_sha256"] = "f" * 64
    elif case == "order":
        data["frames"]["1"]["candidates"].reverse()
    elif case == "missing":
        del data["frames"]["1"]
    elif case == "extra_frame":
        data["frames"]["8"] = {"candidates": []}
    elif case == "outside":
        data["frames"]["0"]["candidates"][0]["center_px"] = [160, 0]
    elif case == "nonfinite":
        data["frames"]["0"]["candidates"][0]["score"] = float("nan")
    _save(inputs.cache_path, data)
    with pytest.raises(ValueError, match=match):
        _comparison(inputs)


@pytest.mark.parametrize(
    "case",
    ["width", "height", "frame_count", "clip_id", "sparse", "track_ids", "schema"],
)
def test_annotation_validation_rejects_bad_inputs(inputs: Inputs, case: str) -> None:
    from tests.unit.tasks.ball_detection.data.datasets.test_dataset import (
        _seal_fixture_change,
    )

    if case in ("width", "height", "frame_count", "clip_id", "schema"):
        path = inputs.manifest_path
        meta = json.loads(path.read_bytes())
        if case in ("width", "height"):
            meta["native_size"][int(case == "height")] = 0
        elif case == "frame_count":
            meta[case] += 1
        elif case == "clip_id":
            meta[case] = "other"
        else:
            meta["schema_version"] = "retired"
        _save(path, meta)
    else:
        path = inputs.annotation_path
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if case == "sparse":
            del rows[1]
        else:
            rows[0]["balls"] *= 2
        path.write_text("\n".join(json.dumps(row) for row in rows))
    _seal_fixture_change(inputs.root, path)
    with pytest.raises(ValueError):
        _comparison(inputs)


def test_ranking_prioritizes_class_coverage_then_ratio(inputs: Inputs) -> None:
    original = _comparison(inputs)
    with dataset_writer(inputs.root, "web", base=original.dataset) as writer:
        records: list[tuple[WebClip, Split]] = [(original.metadata, "train")]
        for name in ("more_changes", "only_moved"):
            clip_id = f"chat_annotation/video__{name}"
            shard, index = clip_paths(clip_id)
            meta = original.metadata.model_copy(
                update=dict(
                    clip_id=clip_id,
                    shard=shard,
                    image_index=index,
                    annotation=f"annotations/video__{name}.jsonl",
                )
            )
            rows = list(original.frames)
            cache = json.loads(inputs.cache_path.read_bytes())
            if name == "more_changes":
                cache["frames"]["5"]["candidates"] = [_peak(10, 10).model_dump()]
                rows[6] = rows[6].model_copy(update={"reviewed": True})
            else:
                for i, row in enumerate(rows):
                    cache["frames"][str(i)]["candidates"] = [_peak(10, 10).model_dump()]
                    rows[i] = row.model_copy(
                        update={"balls": (_ball([90, 60]),), "reviewed": True}
                    )
            _save(inputs.cache_path.with_name(f"video__{name}.json"), cache)
            writer.encode_clip(
                meta, ((row, np.zeros((45, 80, 3), np.uint8)) for row in rows)
            )
            records.append((meta, "train"))
        writer.publish(records)
    rows = rank_clips(BallDataset(inputs.root, "web"), inputs.campaign, radius_px=8)
    assert [row["clip_id"] for row in rows] == [
        "video__more_changes",
        "video__testclip",
        "video__only_moved",
    ]
    assert [row["changed_ratio"] for row in rows] == [0.75, 0.5, 1.0]
    assert rows[0]["class_counts"] == {
        "unreviewed": 0,
        "agree": 1,
        "rerank": 1,
        "moved": 2,
        "added": 1,
        "removed": 2,
        "both_none": 1,
    }


def test_layout_and_strip_are_exact_and_panels_are_synchronized() -> None:
    layout = comparison_layout(1920, 1080)
    assert layout.left == (0, 274, 944, 531)
    assert layout.right == (976, 274, 944, 531)
    assert layout.strip == (0, 837, 1920, 36)
    image: NDArray[np.uint8] = np.full((90, 160, 3), (40, 60, 80), dtype=np.uint8)
    kinds = list(Correction)
    result = draw_comparison_frame(
        image,
        [],
        _frame(),
        kinds,
        source_frame=1,
        event_seconds=1,
        layout=layout,
        source_size=(160, 90),
    )
    assert result.shape == (1080, 1920, 3)
    np.testing.assert_array_equal(result[274:805, :944], result[274:805, 976:])
    # Moved occupies cell 3 in the full-clip strip, regardless of current frame.
    np.testing.assert_array_equal(result[850, 960], [244, 162, 97])
    cursor = int(1.5 * 1920 / len(kinds))
    np.testing.assert_array_equal(result[850, cursor], [255, 255, 255])
    np.testing.assert_array_equal(result[836, 960], [18, 18, 18])
    np.testing.assert_array_equal(result[873, 960], [18, 18, 18])


def test_unreviewed_draws_no_right_annotation_or_proposal() -> None:
    image: NDArray[np.uint8] = np.full((90, 160, 3), 50, dtype=np.uint8)
    layout = comparison_layout(960, 540)
    result = draw_comparison_frame(
        image,
        [_peak(10, 10)],
        _frame(_ball([80, 40]), reviewed=False),
        [Correction.UNREVIEWED],
        source_frame=0,
        event_seconds=1,
        layout=layout,
        source_size=(160, 90),
    )
    x, y, w, h = layout.right
    np.testing.assert_array_equal(result[y : y + h, x : x + w], np.full((h, w, 3), 50))


@pytest.mark.parametrize(
    "status,center_filled",
    [("visible", True), ("occluded", False), ("interpolated", False)],
)
def test_annotation_marker_distinguishes_status(
    status: str, center_filled: bool
) -> None:
    layout = comparison_layout(1920, 1080)
    result = draw_comparison_frame(
        np.zeros((90, 160, 3), dtype=np.uint8),
        [],
        _frame(_ball([80, 40], status=status)),
        [Correction.ADDED],
        source_frame=0,
        event_seconds=1,
        layout=layout,
        source_size=(160, 90),
    )
    point = (976 + round(80 * 944 / 160), 274 + round(40 * 531 / 90))
    assert bool(result[point[1], point[0], 1] > 100) is center_filled
    assert np.any(
        result[point[1] - 12 : point[1] + 12, point[0] - 12 : point[0] + 12, 1] > 100
    )


def test_hold_repeats_only_change_frames() -> None:
    kinds = [
        Correction.AGREE,
        Correction.MOVED,
        Correction.BOTH_NONE,
        Correction.UNREVIEWED,
    ]
    assert playback_frames(kinds, 0, 4, 0) == (0, 1, 2, 3)
    assert playback_frames(kinds, 0, 4, 2) == (0, 1, 1, 1, 2, 3)
    with pytest.raises(ValueError):
        playback_frames(kinds, 0, 5, 0)


def test_arrow_grows_for_point_three_seconds_and_border_expires_at_point_four() -> None:
    layout = comparison_layout(1920, 1080)
    image: NDArray[np.uint8] = np.zeros((90, 160, 3), dtype=np.uint8)

    def draw(seconds: float) -> NDArray[np.uint8]:
        return draw_comparison_frame(
            image,
            [_peak(20, 30)],
            _frame(_ball([120, 30])),
            [Correction.MOVED],
            source_frame=0,
            event_seconds=seconds,
            layout=layout,
            source_size=(160, 90),
        )

    halfway, complete, expired = draw(0.15), draw(0.3), draw(0.4)
    y, x = 274 + round(30 * 531 / 90), 976 + 550
    assert halfway[y, x, 1] == 0
    assert complete[y, x, 1] > 100
    np.testing.assert_array_equal(complete[274, 976], [244, 162, 97])
    np.testing.assert_array_equal(expired[274, 976], [0, 0, 0])


def test_lower_candidate_opacity_tracks_score() -> None:
    layout = comparison_layout(960, 540)
    image: NDArray[np.uint8] = np.zeros((90, 160, 3), dtype=np.uint8)
    result = draw_comparison_frame(
        image,
        [_peak(10, 10), _peak(80, 40, 0.75), _peak(120, 40, 0.25)],
        _frame(),
        [Correction.REMOVED],
        source_frame=0,
        event_seconds=1,
        layout=layout,
        source_size=(160, 90),
    )
    _, y, w, h = layout.left
    high = result[y + round(40 * h / 90), round(80 * w / 160), 0]
    low = result[y + round(40 * h / 90), round(120 * w / 160), 0]
    assert high == pytest.approx(3 * int(low), abs=3)


def test_synthetic_render_exports_native_fps_panels_gif_and_manifest(
    inputs: Inputs,
) -> None:
    config = build_runtime_config(
        _config(
            inputs,
            mode="render",
            overrides=[
                "clip_id=video__testclip",
                "frames.range=0:8",
                "resolution.width=320",
                "resolution.height=180",
                "gif.width=160",
                "gif.fps=5",
                "playback.hold_on_change_frames=2",
            ],
        )
    )
    assert run_visualization(config) == 0
    output = config.run_dir / "presentation"
    timeline = probe_video(output / "annotation_correction.mp4")
    assert (timeline.width, timeline.height, timeline.rate, len(timeline.pts)) == (
        320,
        180,
        Fraction(10),
        16,
    )
    with Image.open(output / "annotation_correction.gif") as gif:
        assert gif.size == (160, 90)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["playback"]["duplicated_frames"] == 8
    assert manifest["playback"]["output_to_source_frame"] == [
        0,
        1,
        1,
        1,
        2,
        2,
        2,
        3,
        3,
        3,
        4,
        4,
        4,
        5,
        6,
        7,
    ]
    assert manifest["inputs"]["checkpoint_sha256"] == "b" * 64
    assert manifest["provenance"]["right_codex_annotations"] == "measured"
    assert manifest["provenance"]["arrows_and_borders"] == "schematic"
    assert manifest["config"]["dataset_dir"] == "web"
    assert len(manifest["git_commit"]) == 40
    assert (output / "stills/moved.png").is_file()
    with pytest.raises(FileExistsError):
        run_visualization(config)


@pytest.mark.parametrize("fault", ["media", "pts", "fps", "width", "shard", "missing"])
def test_rgb_and_timing_checks(inputs: Inputs, fault: str) -> None:
    clip = _comparison(inputs)
    if fault == "shard":
        path = inputs.root / clip.metadata.shard
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        with pytest.raises(ValueError, match="SHA-256"):
            open_frame_input(clip, source="dataset", video=None)
        return
    if fault == "media":
        inputs.video.write_bytes(b"wrong")
    elif fault == "missing":
        inputs.video.unlink()
    elif fault == "pts":
        rows = list(clip.clip.rows)
        rows[1] = rows[1].model_copy(update={"pts": rows[1].pts + 1})
        clip.clip.rows = tuple(rows)
    elif fault == "fps":
        clip.clip.fps = Fraction(12)
    else:
        clip = replace(
            clip, metadata=clip.metadata.model_copy(update={"native_size": (320, 180)})
        )
    with pytest.raises((ValueError, FileNotFoundError)):
        open_frame_input(clip, source="video", video=inputs.video)


@pytest.mark.parametrize(
    "overrides",
    [
        ["radius_px=0"],
        ["radius_px=.nan"],
        ["playback.hold_on_change_frames=-1"],
        ["mode=bad"],
        ["resolution.width=961"],
        ["gif.fps=0"],
        ["mode=render", "clip_id=video__testclip", "frames.range=8:8"],
        ["mode=render", "clip_id=../escape", "frames.range=0:8"],
        ["clip_id=video__testclip"],
        ["dataset_dir=/absolute"],
        ["frames.source=video"],
        ["frames.video=path.mp4"],
        ["frames.source=unknown"],
        ["+playback.unknown=1"],
    ],
)
def test_configuration_rejects_invalid_or_ignored_options(
    inputs: Inputs, overrides: list[str]
) -> None:
    with pytest.raises(ValueError):
        build_runtime_config(_config(inputs, overrides=overrides))


def test_input_paths_are_required_and_rank_output_is_immutable(inputs: Inputs) -> None:
    config = _config(inputs)
    del config.dataset_dir
    with pytest.raises(ValueError):
        build_runtime_config(config)
    runtime = build_runtime_config(_config(inputs))
    assert run_visualization(runtime) == 0
    output = runtime.run_dir / "presentation"
    ranking = json.loads((output / "ranking.json").read_text())
    assert ranking["clips"][0]["clip_id"] == "video__testclip"
    with pytest.raises(FileExistsError):
        run_visualization(runtime)


def test_video_source_uses_the_pinned_media(inputs: Inputs) -> None:
    clip = _comparison(inputs)
    frames = open_frame_input(clip, source="video", video=inputs.video)
    assert frames.rate == Fraction(10)
    assert list(frames.decode(2, 3))[0].shape == (90, 160, 3)


def test_dataset_rgb_without_original_video_and_original_coordinate_geometry(
    inputs: Inputs,
) -> None:
    inputs.video.unlink()
    clip = _comparison(inputs)
    frames = open_frame_input(clip, source="dataset", video=None)
    assert list(frames.decode(2, 3))[0].shape == (45, 80, 3)
    assert frames.metadata["coordinate_scale"] == [0.5, 0.5]
    config = build_runtime_config(
        _config(
            inputs,
            mode="render",
            overrides=[
                "clip_id=video__testclip",
                "frames.range=0:8",
                "resolution.width=320",
                "resolution.height=180",
                "gif.width=160",
                "gif.fps=5",
            ],
        )
    )
    assert run_visualization(config) == 0
    output = config.run_dir / "presentation"
    with Image.open(output / "stills/moved.png") as image:
        pixels = np.array(image)
    layout = comparison_layout(320, 180)
    x, y, w, h = layout.right
    # Source center (90,60) maps using 160x90, not the saved 80x45.
    center = (x + round(90 * w / 160), y + round(60 * h / 90))
    np.testing.assert_array_equal(pixels[center[1], center[0]], [138, 201, 38])
    manifest = json.loads((output / "manifest.json").read_text())
    info = manifest["frame_input"]
    assert info["source"] == "dataset"
    assert info["dataset_digest"] == clip.dataset.digest
    assert info["image_payload"]["sha256"] == sha256_file(
        inputs.root / clip.metadata.shard
    )
    assert info["index"]["sha256"] == sha256_file(
        inputs.root / clip.metadata.image_index
    )
    assert info["saved_resolution"] == [80, 45]
    assert info["source_resolution"] == [160, 90]
