"""Divide the clips of a GPU stage among processes."""

from __future__ import annotations

from typing import Any

import pytest

from src.tennis_scene.match_pipeline.gpu_worker import divide_clips


def _clips(*lengths: int) -> list[dict[str, Any]]:
    return [
        {"inputs": {"record": {"clip_name": f"clip_{n}", "num_frames": length}}}
        for n, length in enumerate(lengths)
    ]


def _lengths(share: list[dict[str, Any]]) -> list[int]:
    return [clip["inputs"]["record"]["num_frames"] for clip in share]


def test_every_process_gets_about_the_same_number_of_frames() -> None:
    clips = _clips(100, 900, 200, 300, 2000, 400, 500)
    shares = divide_clips(clips, 2)
    assert [_lengths(share) for share in shares] == [
        [200, 2000],
        [100, 900, 300, 400, 500],
    ]
    # No clip is lost or computed twice, and each keeps its data.
    assert sorted(
        (clip for share in shares for clip in share), key=clips.index
    ) == clips


@pytest.mark.parametrize("processes", [2, 3, 8])
def test_no_process_is_left_without_a_clip(processes: int) -> None:
    clips = _clips(250, 250)
    assert divide_clips(clips, processes) == [[clips[0]], [clips[1]]]
