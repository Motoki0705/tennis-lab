"""Only single-view facts enter a row, and the shares of a match cover it once."""

from typing import Any

import pytest

from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs, convert, of_part


def adopted(clip: str, role: str) -> dict[str, Any]:
    return dict(
        clip=clip,
        camera="cam1",
        role=role,
        file=f"{clip}-cam1.npz",
        frames=5,
        num_frames=9,
        media="/mnt/somewhere/cam1.mp4",
        media_sha256="a" * 64,
        input=dict(path="inputs/x.npz", sha256="b" * 64),
        # What several cameras know about the clip.
        player_slots=[True, False, True, False],
        order=[1, 0],
        ball_frames=4,
        eval_ball=3,
    )


def test_a_row_keeps_nothing_that_needs_another_camera() -> None:
    assert convert(adopted("video_002-clip_007", "val_match")) == dict(
        clip="video_002-clip_007",
        camera="cam1",
        file="video_002-clip_007-cam1.npz",
        frames=5,
        num_frames=9,
        media_sha256="a" * 64,
        match="match_006",
        split="val",
        players_per_side=1,
        media="media/video_002-clip_007/cam1.mp4",
        sha256="b" * 64,
    )
    doubles = convert(adopted("match_003-clip_007", "train"))
    assert (doubles["match"], doubles["split"]) == ("match_003", "train")
    assert doubles["players_per_side"] == 2
    # Practice has no format of a match and no split.
    with pytest.raises(KeyError):
        convert(adopted("match_008-clip_001", "practice"))


def test_shares_are_whole_clips_and_cover_the_match_once() -> None:
    lengths = [900, 100, 100, 300, 500, 100]
    rows = [
        dict(clip=f"match_003-clip_{i:03d}", camera=f"cam{c}", num_frames=n)
        for i, n in enumerate(lengths)
        for c in range(4)
    ]
    others = [
        dict(clip=f"{name}-clip_000", camera="cam0", num_frames=50)
        for name in ("match_002", "video_002", "match_006")
    ]
    found = [of_part([*others, *rows], f"match_003-{k}of2") for k in (1, 2)]
    # Half of the 2000 frames ends inside clip_001, whose middle is frame 950.
    assert [sorted({r["clip"][-1] for r in part}) for part in found] == [
        ["0", "1"],
        ["2", "3", "4", "5"],
    ]
    assert found[0] + found[1] == rows == of_part([*others, *rows], "match_003")
    # The first clips of match_006 have their features under the name of the recording.
    assert of_part([*others, *rows], "match_006") == [others[2]]


@pytest.mark.parametrize(
    "part", ["match_001", "match_008", "video_002", "match_003-3of2", "match_003-0of2"]
)
def test_other_matches_and_empty_shares_are_refused(part: str) -> None:
    rows = [dict(clip=f"{part[:9]}-clip_000", camera="cam0", num_frames=10)]
    with pytest.raises(ValueError, match="Expected one of|no clips"):
        of_part(rows, part)


def source_of(*clips: str) -> AllMatchInputs:
    source = AllMatchInputs.__new__(AllMatchInputs)
    source.rows = [dict(clip=clip, file=f"{clip}-cam0.npz") for clip in clips]
    return source


def test_only_listed_recordings_can_be_chosen() -> None:
    source = source_of("match_001-clip_000", "video_000-clip_001", "match_004-clip_001")
    found = source.select(["match_004", "match_001-clip_000"])
    assert [r["clip"] for r in found] == ["match_001-clip_000", "match_004-clip_001"]
    # Practice, a test clip of match_001, a typing error, and nothing at all.
    for names in (["match_008"], ["match_001", "match_001-clip_003"], ["match_1"], []):
        with pytest.raises(ValueError, match="test clips of match_001 stay closed"):
            source.select(names)


def test_all_views_or_none() -> None:
    source = source_of("match_002-clip_000", "match_002-clip_001")
    names = [r["file"] for r in source.rows]
    source.require(names, "teacher")
    with pytest.raises(ValueError, match="teacher: 1 of 2 .* match_002-clip_001-cam0"):
        source.require(names[:1], "teacher")
    for other in (names[::-1], [*names, "match_008-clip_000-cam0.npz"]):
        with pytest.raises(ValueError, match="other views, or another order"):
            source.require(other, "teacher")
