"""E030 hidden 2D segments: drawn by seed, spread evenly, and equal to missing input."""

import random

import torch

from src.tasks.mono_scene_fm.skeleton.store import Skeleton
from src.tasks.mono_scene_fm.training.occlusion import (
    LONGEST,
    SHORTEST,
    Hidden,
    detection_counts,
    draw_hidden,
    hide,
)

SLOTS = (True, False, True, False)


def runs(mask: torch.Tensor) -> list[int]:
    """Lengths of the hidden segments that touch neither end of the clip."""
    padded = torch.cat((torch.zeros(1), mask.float(), torch.zeros(1))).diff()
    starts, ends = (padded == 1).nonzero()[:, 0], (padded == -1).nonzero()[:, 0]
    return [
        int(b - a) for a, b in zip(starts, ends, strict=True) if a > 0 and b < len(mask)
    ]


def test_draws_depend_only_on_their_own_seed() -> None:
    python, tensors = random.getstate(), torch.get_rng_state()
    first, again, other = (
        draw_hidden(0.15, 400, SLOTS, random.Random(key))
        for key in ("detections:42:7", "detections:42:7", "detections:43:7")
    )
    assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))
    assert not torch.equal(first.ball, other.ball)
    assert python == random.getstate() and torch.equal(tensors, torch.get_rng_state())


def test_coverage_is_even_over_the_clip_and_segments_have_the_fixed_lengths() -> None:
    frames, clips = 120, 4000
    ball = torch.zeros(frames)
    players = torch.zeros(frames, 4)
    everything = torch.zeros(frames)
    lengths: list[int] = []
    for i in range(clips):
        hidden = draw_hidden(0.15, frames, SLOTS, random.Random(i))
        assert hidden.ball.shape == (frames,) and hidden.players.shape == (frames, 4)
        # Only a segment that hides everything reaches an empty slot.
        empty = hidden.players[:, 1] | hidden.players[:, 3]
        assert hidden.players[empty].all() and hidden.ball[empty].all()
        ball += hidden.ball
        players += hidden.players
        everything += hidden.players[:, 0] & hidden.players[:, 2] & hidden.ball
        lengths.extend(runs(hidden.ball))
    # Every time, including the first and last, has the same Poisson coverage.
    # Three quarters of the segments hide the ball, and five eighths each player.
    for found, share in ((ball, 3 / 4), (players[:, 0], 5 / 8), (players[:, 2], 5 / 8)):
        expected = 1 - torch.exp(torch.tensor(-0.15 * share))
        assert (found / clips - expected).abs().max() < 0.02
        assert abs(found.mean() / clips - expected) < 0.004
    assert 0.06 < everything.mean() / clips < 0.09
    # Overlaps are rare. Alone, a segment has 5 to 30 times.
    alone = [n for n in lengths if n <= LONGEST]
    assert min(lengths) == SHORTEST and len(alone) > 0.93 * len(lengths)
    assert set(range(SHORTEST, LONGEST + 1)) <= set(alone)


def test_a_clip_without_players_still_hides_the_ball() -> None:
    hidden = draw_hidden(0.9, 500, (False,) * 4, random.Random(0))
    assert hidden.ball.any() and not hidden.ball.all()


def test_hidden_detections_equal_missing_ones_and_keep_the_input() -> None:
    joints = torch.rand(6, 4, 17, 4) + 0.1
    camera = torch.rand(3, 7)
    points = torch.rand(6, 4) + 0.1
    before = joints.clone(), points.clone()
    hidden = Hidden(torch.zeros(6, 4, dtype=torch.bool), torch.zeros(6).bool())
    hidden.players[1:3, 2] = True
    hidden.ball[4] = True
    pose, ball = hide(Skeleton(joints, camera), points, hidden)
    assert torch.equal(pose.camera, camera)
    assert not pose.joints[1:3, 2].any() and not ball[4].any()
    assert torch.equal(pose.joints[~hidden.players], joints[~hidden.players])
    assert torch.equal(ball[~hidden.ball], points[~hidden.ball])
    assert torch.equal(joints, before[0]) and torch.equal(points, before[1])


def test_detections_missing_already_are_not_counted_as_hidden() -> None:
    joints, points = torch.zeros(6, 4, 17, 4), torch.zeros(6, 4)
    joints[:, 0, :, 3] = 1  # player 0: all 17 joints at all times
    joints[2:4, 2, 5:, 3] = 1  # player 2: 12 joints at times 2 and 3
    points[[0, 3, 4], 3] = 1
    hidden = Hidden(torch.zeros(6, 4, dtype=torch.bool), torch.zeros(6).bool())
    hidden.players[3:, 2] = True
    hidden.players[5, :] = True
    hidden.ball[1:4] = True
    counts = detection_counts(Skeleton(joints, torch.zeros(3, 7)), points, hidden)
    assert counts == dict(
        valid_detections=dict(players=[102, 0, 24, 0], ball=3),
        hidden_detections=dict(players=[17, 0, 12, 0], ball=1),
    )
