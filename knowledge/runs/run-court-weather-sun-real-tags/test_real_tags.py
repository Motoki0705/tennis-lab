from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from real_tags import (
    Frame,
    assemble,
    canonical_sha256,
    evenly_spaced,
    group_videos,
    registry_frames,
    validate,
)

CSV_HEADER = ("sample_id", "video_id", "split", "tags", "evidence")
ROWS = [
    ("test_a_50", "test_a", "test", "backlight|strong_shadow", "glare and hard shadow"),
    (
        "test_a_100",
        "test_a",
        "test",
        "strong_shadow|backlight",
        "glare and hard shadow",
    ),
    ("test_a_150", "test_a", "test", "normal", "clear"),
    ("test_b_200", "test_b", "test", "strong_shadow", "dark edge across court"),
    ("val_a_400", "val_a", "val", "unknown", "dissolve"),
]


def write_csv(
    path: Path, header: tuple[str, ...], rows: Sequence[tuple[str, ...]]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def test_registry_order_and_numeric_time_are_both_preserved(tmp_path: Path) -> None:
    path = tmp_path / "registry.json"
    registry = {
        "schema": "court_real_video_evaluation_v1",
        "version": "real-video-v1",
        "seed": 42,
        "splits": {"test": ["video_a_100", "video_a_50"], "val": ["z_50"]},
    }
    path.write_text(
        json.dumps({**registry, "sha256": canonical_sha256(registry)}),
        encoding="utf-8",
    )

    frames = registry_frames(path)
    assert [(f.sample_id, f.split) for f in frames] == [
        ("video_a_100", "test"),
        ("video_a_50", "test"),
        ("z_50", "val"),
    ]
    assert [f.time for f in group_videos(frames)["video_a"]] == [50, 100]
    assert evenly_spaced([10, 11, 12, 36, 45, 60, 63, 70, 95, 110], 6) == [
        0,
        3,
        4,
        7,
        8,
        9,
    ]
    assert evenly_spaced([9, 200], 6) == [0, 1]


def test_validate_counts_images_and_distinct_videos_with_overlap(
    tmp_path: Path,
) -> None:
    path = tmp_path / "tags.csv"
    write_csv(path, CSV_HEADER, ROWS)
    frames = [Frame(*row[:3]) for row in ROWS]

    stats = validate(frames, path)
    assert stats["test"] == {
        "counts": {
            "total": {"images": 4, "videos": 2},
            "normal": {"images": 1, "videos": 1},
            "strong_shadow": {"images": 3, "videos": 2},
            "backlight": {"images": 2, "videos": 1},
            "rain": {"images": 0, "videos": 0},
            "fog": {"images": 0, "videos": 0},
            "unknown": {"images": 0, "videos": 0},
            "multi_tag": {"images": 2, "videos": 1},
        },
        "pairwise_overlap": {"strong_shadow|backlight": {"images": 2, "videos": 1}},
    }
    val = stats["val"]
    assert isinstance(val, dict)
    assert val["counts"]["unknown"] == {"images": 1, "videos": 1}
    assert val["pairwise_overlap"] == {}


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        (ROWS[::-1], "identity or order"),
        (ROWS[:-1], "shorter"),
        ([*ROWS, ROWS[-1]], "longer"),
        (
            [("test_a_50", "test_a", "val", *ROWS[0][3:]), *ROWS[1:]],
            "identity or order",
        ),
        (
            [("test_a_50", "test_b", "test", *ROWS[0][3:]), *ROWS[1:]],
            "identity or order",
        ),
        ([(*ROWS[0][:3], "night", "cue"), *ROWS[1:]], "Invalid tag"),
        ([(*ROWS[0][:3], "rain|rain", "cue"), *ROWS[1:]], "Invalid tag"),
        ([(*ROWS[0][:3], "normal|rain", "cue"), *ROWS[1:]], "Invalid tag"),
        ([(*ROWS[0][:3], "fog|unknown", "cue"), *ROWS[1:]], "Invalid tag"),
    ],
)
def test_validate_rejects_changed_registry_rows_and_invalid_tags(
    tmp_path: Path, rows: list[tuple[str, ...]], reason: str
) -> None:
    path = tmp_path / "tags.csv"
    write_csv(path, CSV_HEADER, rows)
    with pytest.raises(ValueError, match=reason):
        validate([Frame(*row[:3]) for row in ROWS], path)


def test_assemble_marks_provenance_and_rejects_partial_video(tmp_path: Path) -> None:
    video_path = tmp_path / "videos.csv"
    frame_path = tmp_path / "frames.csv"
    output = tmp_path / "tags.csv"
    fields = ("id", "tags", "evidence")
    uniform = [Frame(f"uniform_{i}", "uniform", "test") for i in range(7)]
    frames = [Frame("varied_100", "varied", "val"), Frame("varied_50", "varied", "val")]
    write_csv(video_path, fields, [("uniform", "normal", "clear in representatives")])
    decisions = [("varied_50", "strong_shadow", "cast shadow crosses lines")]
    write_csv(frame_path, fields, decisions)
    with pytest.raises(ValueError, match="Missing frame decisions for varied"):
        assemble([*frames, *uniform], [video_path, frame_path], output)
    assert not output.exists()

    write_csv(frame_path, fields, [*decisions, ("varied_100", "unknown", "dissolve")])
    assemble([*frames, *uniform], [video_path, frame_path], output)
    assert output.read_text(encoding="utf-8").splitlines()[:4] == [
        ",".join(CSV_HEADER),
        "varied_100,varied,val,unknown,all_frames: dissolve",
        "varied_50,varied,val,strong_shadow,all_frames: cast shadow crosses lines",
        "uniform_0,uniform,test,normal,representatives_expanded: clear in representatives",
    ]
    validate([*frames, *uniform], output)


def test_assemble_rejects_unknown_expansion(tmp_path: Path) -> None:
    path = tmp_path / "review.csv"
    write_csv(path, ("id", "tags", "evidence"), [("v", "unknown", "unclear")])
    with pytest.raises(ValueError, match="Unknown requires all-frame decisions"):
        assemble(
            [Frame(f"v_{i}", "v", "test") for i in range(7)],
            [path],
            tmp_path / "output.csv",
        )
