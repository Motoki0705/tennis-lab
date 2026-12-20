from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import av
import pytest

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.visualization.annotation_comparison.__main__ import main
from src.tennis_scene.visualization.annotation_comparison.render import (
    MAX_VIDEO_BYTES,
)
from src.utils.io import write_json_atomic
from tests.support.tennis_scene.annotation_comparison import (
    _CLIP,
    _NAMES,
    _cli_args,
)
from tests.support.tennis_scene.annotation_comparison import (
    match_inputs as match_inputs,
)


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
