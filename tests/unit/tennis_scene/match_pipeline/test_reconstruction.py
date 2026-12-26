"""The memory limit of the processes that assemble and export the scenes."""

from types import SimpleNamespace
from typing import Any

import pytest

from src.tennis_scene.match_pipeline.reconstruction import scene_working_bytes

GIB = 1024**3
# What clip_017 of match_008 (4,506 frames, 3 players) needed when it met the standard limit.
MEASURED_FRAMES, MEASURED_PLAYERS, MEASURED_BYTES = 4506, 3, 3_438_390_700


def _clip(name: str, frames: int) -> Any:
    return SimpleNamespace(
        inputs=SimpleNamespace(record=SimpleNamespace(clip_name=name)),
        media=SimpleNamespace(source=SimpleNamespace(num_frames=frames)),
    )


def test_the_standard_limit_does_not_depend_on_the_clips() -> None:
    players = {"clip_000": 2, "clip_001": 1}
    clips = [_clip("clip_000", 4096), _clip("clip_001", 30)]
    assert scene_working_bytes(clips, players, long_clips=False) == 3 * GIB


@pytest.mark.parametrize(
    "lengths",
    [
        # The longest clip is not always the one with the most bodies.
        {"clip_000": (5000, 1), "clip_001": (MEASURED_FRAMES, [1, 2])},
        {"clip_000": (6000, 1), "clip_001": (3500, 2)},
        {"clip_000": (6144, 2)},
    ],
)
def test_long_clips_get_room_for_their_bodies(lengths: dict[str, Any]) -> None:
    clips = [_clip(name, frames) for name, (frames, _) in lengths.items()]
    players = {name: count for name, (_, count) in lengths.items()}
    limit = scene_working_bytes(clips, players, long_clips=True)
    most_bodies = max(
        frames * (2 * count if isinstance(count, int) else sum(count))
        for frames, count in lengths.values()
    )
    needed = MEASURED_BYTES / (MEASURED_FRAMES * MEASURED_PLAYERS) * most_bodies
    # Enough for the clip, with a reserve, but still a limit.
    assert 1.2 * needed < limit < 1.5 * needed


def test_long_clips_never_lower_the_limit() -> None:
    clips = [_clip("clip_000", 2100)]
    assert scene_working_bytes(clips, {"clip_000": 1}, long_clips=True) == 3 * GIB
