"""The window of a frame, and what one drawn row of the buffer holds."""

import numpy as np
import pytest
import torch

from src.tasks.ball_detection.data.windows.all_frames import owner_starts
from src.tasks.ball_detection.vjepa.fusion.cnn import plan_windows
from src.tasks.ball_detection.vjepa.fusion.data import FusionBuffer
from src.tasks.ball_detection.vjepa.mixing import Pairs

VIDEO, LENGTH = 85, 32


def nearest_window(frame: int) -> int:
    """The scene pipeline's rule in words: nearest centre, then the earlier window."""
    starts = [*range(0, VIDEO - LENGTH + 1, 16), VIDEO - LENGTH]
    return min((s for s in starts if s <= frame < s + LENGTH), key=lambda s: (abs(frame - (s + 15.5)), s))


def test_every_wanted_frame_is_found_in_the_window_of_scene_inference():
    wanted = np.array([0, 2, 23, 24, 25, 39, 41, 57, 84])
    plan = plan_windows(wanted, owner_starts(0, VIDEO, LENGTH), LENGTH)
    window = plan.frames[plan.windows]
    assert window[plan.window, plan.time].tolist() == wanted.tolist()
    assert window[plan.window, 0].tolist() == [nearest_window(frame) for frame in wanted]
    assert (np.diff(window, axis=1) == 1).all()  # native frame rate, not the 30 Hz table
    assert plan.frames.tolist() == sorted(set(window.ravel().tolist()))


def test_a_drawn_row_joins_the_features_and_the_point_of_one_taught_frame():
    """Rows carry their frame number in every array, also after the ring has wrapped."""
    buffer, taught = FusionBuffer(5, (1, 1, 1), [(1, 1, 1), (2, 1, 1)]), {}
    valid = torch.tensor([[True, True], [False, True], [True, False]])
    for round_ in range(3):
        pair = torch.arange(3) + 3 * round_
        frame = 2 * pair[:, None] + torch.arange(2)
        uv = torch.where(valid[..., None], frame[..., None].expand(-1, -1, 2).float(), torch.nan)
        rows = frame[valid].to(torch.bfloat16)[:, None, None, None]
        buffer.insert(Pairs(pair.to(torch.bfloat16)[:, None, None, None], uv, valid), (rows, rows.expand(-1, 2, 1, 1)))
        taught.update({int(p): v.nonzero().flatten().tolist() for p, v in zip(pair, valid, strict=True)})
    held = {2 * pair + second for pair in range(4, 9) for second in taught[pair]}
    batch = buffer.allocate(len(held), pin=False)
    seen = buffer.take(42, 0, batch)
    frames = seen.uv[:, 0].long()
    assert set(frames.tolist()) == held and len(frames) == len(held)
    assert torch.equal(seen.saved.flatten().long(), frames // 2) and torch.equal(seen.second, frames % 2)
    for level in seen.levels:
        assert torch.equal(level.long(), frames[:, None, None, None].expand_as(level))
    first = frames.tolist()
    assert buffer.take(42, 0, batch).uv[:, 0].long().tolist() == first
    assert buffer.take(42, 1, batch).uv[:, 0].long().tolist() != first
    assert buffer.take(43, 0, batch).uv[:, 0].long().tolist() != first


def test_an_unfilled_buffer_is_not_drawn_from():
    buffer = FusionBuffer(2, (1, 1, 1), [(1, 1, 1)])
    with pytest.raises(ValueError, match="Fill the mixing buffer"):
        buffer.take(42, 0, buffer.allocate(1, pin=False))
