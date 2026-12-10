from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pytest

from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.visualization.annotation_comparison import (
    __main__ as comparison_cli,
)
from src.tennis_scene.visualization.annotation_comparison import load_annotations
from src.tennis_scene.visualization.annotation_comparison.__main__ import main
from src.tennis_scene.visualization.annotation_comparison.render import (
    MAX_VIDEO_BYTES,
    FrameRenderer,
    _zoom_view,
)
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from src.utils.video.writer import save_video_rgb
from tests.support.tennis_scene.video_dataset import write_clip_metadata

_CLIP = "clip_007"
_NAMES = ("legacy", "sol-1", "sol-2", "tera")
_POSITIONS = (
    ((52.0, 40.0), (72.0, 50.0), (41.0, 35.0), (40.0, 40.0), None),
    ((55.0, 44.0), (72.0, 50.0), None, (52.0, 49.0), (49.0, 37.0)),
    ((65.0, 47.0), (72.0, 50.0), None, None, (50.0, 40.0)),
    ((70.0, 54.0), (72.0, 50.0), None, (170.0, 21.0), (160.5, 22.0)),
)
_EVENTS = (
    ((0, "shot", "serve_overhead"), (4, "bounce", "bounce")),
    ((1, "shot", "smash"), (4, "net", "net_fault")),
    (),
    ((2, "bounce", "bounce"), (2, "net", "net_fault")),
)


@pytest.fixture
def match_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]]:
    monkeypatch.setattr(comparison_cli, "PROJECT_ROOT", tmp_path)
    match = MatchLayout(tmp_path / "match_001")
    write_clip_metadata(
        match.root,
        match.clip_id(_CLIP),
        frames=5,
        cameras=1,
        width=160,
        height=120,
        fps=7.5,
    )
    video = match.clip_video(_CLIP, "cam0")
    frames = np.stack(
        [np.full((120, 160, 3), 28 * index, np.uint8) for index in range(5)]
    )
    save_video_rgb(frames, video, fps=7.5)
    digest = dual_sha256(video)

    sources = []
    for index, (name, coords, events) in enumerate(
        zip(_NAMES, _POSITIONS, _EVENTS, strict=True)
    ):
        layout = MatchLayout(tmp_path / name / "match_001")
        rows = []
        missing_state = ("unknown", "no_active_ball", "in_frame", "out_of_frame")[index]
        for frame, point in enumerate(coords):
            rows.append(
                {
                    "frame": frame,
                    "xy": point,
                    "state": "observed" if point is not None else missing_state,
                    "occlusion": "occluded" if point is None and index == 2 else None,
                    "confidence": None,
                    "reported_visibility": "out_of_frame"
                    if (index, frame) == (0, 4)
                    else None,
                    "support_frames": None,
                    "time_seconds": None,
                    "pts": None,
                    "break_before": None,
                    "notes": None,
                }
            )
        write_json_atomic(
            layout.ball_positions_json(_CLIP),
            {
                "schema_version": 1,
                "clip_id": match.clip_id(_CLIP),
                "created_by": "fixture",
                "width": 160,
                "height": 120,
                "fps": 7.5,
                "num_frames": 5,
                "metadata": None,
                "coordinate_system": "native_pixels_top_left",
                "cameras": {
                    "cam0": {
                        "input_file": "cam0.mp4",
                        "source": None,
                        "target": None,
                        "metadata": None,
                        "frames": rows,
                    }
                },
            },
        )
        write_json_atomic(
            layout.ball_events_json(_CLIP),
            {
                "schema_version": 1,
                "clip_id": match.clip_id(_CLIP),
                "created_by": "fixture",
                "fps": 7.5,
                "num_frames": 5,
                "media_sha256": {"cam0": digest},
                "player_hint_camera": None,
                "events": [
                    {
                        "id": str(i),
                        "kind": kind,
                        "subtype": subtype,
                        "frame": frame,
                        "frame_uncertainty": 0,
                        "status": "certain",
                        "cameras": ["cam0"],
                        "evidence": "fixture",
                    }
                    for i, (frame, kind, subtype) in enumerate(events)
                ],
                "excluded_events": [],
                "unlabelable": [],
                "point_outcome": {
                    "created_by": "fixture",
                    "terminal_cause": "net_error",
                    "terminal_frame": 4,
                    "cause_detail": None,
                    "winner_side": -1,
                    "winner_team": "fixture-private-team",
                    "serve_attempts": [],
                },
            },
        )
        sources.append((name, layout))
    return match, tuple(sources)


def _cli_args(
    match: MatchLayout,
    sources: tuple[tuple[str, MatchLayout], ...],
    output: Path,
) -> list[str]:
    args = ["--media-match", str(match.root), "--output", str(output), "--clip", _CLIP]
    for name, layout in sources:
        args += ["--source", f"{name}={layout.root}"]
    return args


def test_native_zoom_positions_and_separate_event_and_missing_lanes(
    match_inputs: tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    match, layouts = match_inputs
    clip = ClipManifest.load(match.clip_dir(_CLIP))
    renderer = FrameRenderer(clip, "cam0", load_annotations(clip, layouts))
    image: np.ndarray = np.zeros((120, 160, 3), np.uint8)
    image[50, 88] = (31, 172, 109)
    colors = ((66, 228, 240), (233, 180, 86), (0, 159, 230), (167, 121, 204))
    positions = ((179.5, 196.5), (191.5, 212.5), (231.5, 224.5), (251.5, 252.5))
    for frame, centers in ((0, positions), (1, ((215.5, 224.5),) * 4)):
        zoom = renderer.draw(image, frame)[44:494, 832:1264]
        for color, center in zip(colors, centers, strict=True):
            ys, xs = np.nonzero((zoom == color).all(axis=-1))
            assert len(xs) > 10
            assert (
                (xs.max() + xs.min()) / 2,
                (ys.max() + ys.min()) / 2,
            ) == pytest.approx(center, abs=2)
    assert zoom[224, 280].tolist() == [31, 172, 109]

    text: dict[str, int] = {}
    put_text = cv2.putText

    def capture_text(
        image: np.ndarray, label: str, origin: tuple[int, int], *args: Any
    ) -> np.ndarray:
        text[label] = origin[1]
        put_text(image, label, origin, *args)
        return image

    monkeypatch.setattr(cv2, "putText", capture_text)
    renderer.draw(image, 2)
    assert "Frame 2 / 4" in text
    assert (
        text["observed"]
        < text["no_active_ball"]
        < text["in_frame / occluded"]
        < text["out_of_frame"]
    )
    assert (
        text["shot / serve_overhead  @ 0"]
        < text["shot / smash  @ 1"]
        < text["No events"]
        < text["bounce / bounce  @ 2"]
    )
    assert text["bounce / bounce  @ 2"] < text["net / net_fault  @ 2"]
    renderer.draw(image, 4)
    assert "outside_image / observed" in text
    assert "unknown / out_of_frame" in text


def test_shared_zoom_keeps_each_stroke_with_nearby_centers() -> None:
    image: np.ndarray = np.zeros((140, 160, 3), np.uint8)
    positions = ((100, 100), (100, 98.25), (97, 96.75), (97, 105.5))
    canvas, label = _zoom_view(
        image, [(i, np.array(xy, dtype=np.float64)) for i, xy in enumerate(positions)]
    )
    assert label == "Ball detail / 4.0x"
    for color in ((66, 228, 240), (233, 180, 86), (0, 159, 230), (167, 121, 204)):
        assert np.count_nonzero((canvas == color).all(axis=-1)) > 30


def test_reused_marker_has_a_numbered_native_crop_for_each_source(
    match_inputs: tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    match, layouts = match_inputs
    clip = ClipManifest.load(match.clip_dir(_CLIP))
    (source,) = load_annotations(clip, layouts[:1])
    labels: dict[str, int] = {}
    put_text = cv2.putText

    def capture_text(
        image: np.ndarray, label: str, origin: tuple[int, int], *args: Any
    ) -> np.ndarray:
        labels[label] = origin[1]
        put_text(image, label, origin, *args)
        return image

    monkeypatch.setattr(cv2, "putText", capture_text)
    sources = [replace(source, name=f"source-{i}") for i in range(1, 18)]
    renderer = FrameRenderer(clip, "cam0", sources)
    image: np.ndarray = np.zeros((120, 160, 3), np.uint8)
    image[52, 80] = (31, 172, 109)
    frame = renderer.draw(image, 1)
    first, last = labels["1. source-1"] - 16, labels["17. source-17"] - 16
    assert first < last
    for y in (first, last):
        crop = frame[y : y + 38, 244:326]
        assert crop[26, 72].tolist() == [31, 172, 109]
        assert np.count_nonzero((crop == (66, 228, 240)).all(axis=-1)) > 10


def test_cli_writes_all_frames_and_comparison_from_four_sources(
    tmp_path: Path,
    match_inputs: tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]],
) -> None:
    storage = tmp_path / "worktree-output-storage"
    storage.mkdir()
    (tmp_path / "outputs").symlink_to(storage, target_is_directory=True)
    output = tmp_path / "outputs" / "comparison"
    main(_cli_args(*match_inputs, output))

    raw = (output / "comparison.json").read_text(encoding="utf-8")
    assert "fixture-private-team" not in raw
    report = json.loads(raw)
    assert report["sources"] == list(_NAMES)
    clip_report = report["clips"][_CLIP]
    camera = clip_report["cameras"]["cam0"]
    assert len(camera["position_pairs"]) == len(clip_report["event_pairs"]) == 6
    assert camera["position_pairs"][0] == {
        "sources": ["legacy", "sol-1"],
        "both": 3,
        "left_only": 1,
        "right_only": 1,
        "one_sided": 2,
        "median_px": 5.0,
        "p95_px": 14.0,
        "fraction_over_10_px": pytest.approx(1 / 3),
    }
    assert clip_report["event_pairs"][0]["events"] == [
        {
            "left": [{"kind": "shot", "subtype": "serve_overhead", "frame": 0}],
            "right": [{"kind": "shot", "subtype": "smash", "frame": 1}],
            "frame_delta": 1,
        },
        {
            "left": [{"kind": "bounce", "subtype": "bounce", "frame": 4}],
            "right": [{"kind": "net", "subtype": "net_fault", "frame": 4}],
            "frame_delta": 0,
        },
    ]
    assert clip_report["event_pairs"][2]["events"][1] == {
        "left": [],
        "right": [
            {"kind": "bounce", "subtype": "bounce", "frame": 2},
            {"kind": "net", "subtype": "net_fault", "frame": 2},
        ],
        "frame_delta": None,
    }
    assert clip_report["sources"]["legacy"]["point_outcome"] == {
        "terminal_cause": "net_error",
        "cause_detail": None,
        "terminal_frame": 4,
        "winner_side": -1,
    }
    path = output / camera["video"]["path"]
    assert path.stat().st_size == camera["video"]["size_bytes"] <= MAX_VIDEO_BYTES
    mp4 = path.read_bytes()
    assert 0 < mp4.index(b"moov") < mp4.index(b"mdat")
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        assert (stream.codec.name, stream.pix_fmt, stream.average_rate) == (
            "h264",
            "yuv420p",
            Fraction(15, 2),
        )
        frames = list(video.decode(stream))
    assert len(frames) == camera["video"]["num_frames"] == 5
    assert [frame.pts * frame.time_base for frame in frames] == [
        Fraction(2 * i, 15) for i in range(5)
    ]
    with av.open(str(match_inputs[0].clip_video(_CLIP, "cam0"))) as original:
        original_levels = [
            int(frame.to_ndarray(format="bgr24")[40, 20, 0])
            for frame in original.decode(video=0)
        ]
    levels = [int(frame.to_ndarray(format="bgr24")[100, 200, 0]) for frame in frames]
    assert levels == pytest.approx(original_levels, abs=4)


@pytest.mark.parametrize(("field", "value"), [("width", 161), ("num_frames", 4)])
def test_cli_refuses_incompatible_source_grid(
    field: str,
    value: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    match_inputs: tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]],
) -> None:
    match, sources = match_inputs
    path = sources[-1][1].ball_positions_json(_CLIP)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    if field == "num_frames":
        payload["cameras"]["cam0"]["frames"].pop()
    write_json_atomic(path, payload)
    output = tmp_path / "outputs" / "should-not-exist"
    with pytest.raises(SystemExit) as error:
        main(_cli_args(match, sources, output))
    assert error.value.code == 1
    assert (
        f"{_CLIP} / tera: Ball positions disagree with the clip ID, camera set or frame grid"
        in capsys.readouterr().err
    )
    assert not output.exists()


@pytest.mark.parametrize("route", ["outside", "symlink", "parent"])
def test_cli_rejects_output_outside_the_checkout_outputs(
    route: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    match_inputs: tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]],
) -> None:
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    public = tmp_path / "knowledge" / "runs"
    public.mkdir(parents=True)
    (outputs / "link").symlink_to(public, target_is_directory=True)
    targets = {
        "outside": public,
        "symlink": outputs / "link",
        "parent": outputs / ".." / "knowledge" / "runs",
    }
    with pytest.raises(SystemExit) as error:
        main(_cli_args(*match_inputs, targets[route] / "annotation-comparison"))
    assert error.value.code == 1
    assert "Resolved output path is outside its root" in capsys.readouterr().err
    assert not list(public.iterdir())
