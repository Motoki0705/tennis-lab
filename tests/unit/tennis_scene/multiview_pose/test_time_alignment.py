import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_pose.time_alignment import align_keypoints

# Two people walk apart. The detector lists them in a different order in frame 2,
# and misses the second person in frame 3.
_FRAMES = (
    (("a", 0), ("b", 0)),
    (("a", 1), ("b", 1)),
    (("b", 2), ("a", 2)),
    (("a", 3),),
)
_ROWS = [row for frame in _FRAMES for row in frame]
_OFFSETS = np.cumsum([0, *map(len, _FRAMES)])
_SIZE = (640, 480)


def _x(person: str, time: float) -> float:
    return 100 + 8 * time if person == "a" else 400 - 6 * time


def _views():
    x = np.array([_x(*row) for row in _ROWS])
    boxes = np.stack([x - 20, x * 0 + 50, x + 20, x * 0 + 150], 1).astype(np.float32)
    keypoints: NDArray[np.float32] = np.zeros((len(x), 17, 3), np.float32)
    keypoints[..., 0] = x[:, None] + np.arange(17)
    keypoints[..., 1] = 60
    keypoints[..., 2] = 0.9
    return keypoints, boxes


def test_joints_follow_the_same_person_across_reordered_rows():
    keypoints, boxes = _views()
    keypoints[_ROWS.index(("a", 2)), 9, 2] = 0.1  # The wrist is hidden in frame 2.
    before = keypoints.copy()
    for delay in (1.25, -0.5):
        positions = np.arange(4) + delay
        positions[(positions < 0) | (positions > 3)] = np.nan
        aligned = align_keypoints(keypoints, boxes, _OFFSETS, positions, _SIZE)
        for row, (person, frame) in enumerate(_ROWS):
            time = frame + delay
            # The second person is absent from frame 3, so nobody replaces them.
            known = 0 <= time <= (3 if person == "a" else 2)
            assert (aligned[row, 0, 2] > 0) == known
            if known:
                np.testing.assert_allclose(
                    aligned[row, :, 0], _x(person, time) + np.arange(17), atol=1e-4
                )
        np.testing.assert_array_equal(keypoints, before)
        # A hidden joint stays hidden wherever its frame contributes.
        wrist = aligned[[_ROWS.index(("a", f)) for f in range(4)], 9, 2]
        expected = [0.1, 0.1, 0, 0] if delay > 0 else [0, 0.9, 0.1, 0.1]
        np.testing.assert_allclose(wrist, expected, atol=1e-6)


def test_the_reference_view_is_unchanged():
    keypoints, boxes = _views()
    aligned = align_keypoints(keypoints, boxes, _OFFSETS, np.arange(4.0), _SIZE)
    np.testing.assert_array_equal(aligned, keypoints)


def test_a_joint_outside_the_image_is_not_moved_back_into_it():
    # Person a walks right: joint 16 leaves a 126 px wide image after frame 1.
    keypoints, boxes = _views()
    size = (126, 480)
    inside = [keypoints[_ROWS.index(("a", f)), 16, 0] < size[0] for f in range(4)]
    assert inside == [True, True, False, False]
    for delay in (-0.75, 0.25):
        positions = np.arange(4) + delay
        positions[(positions < 0) | (positions > 3)] = np.nan
        aligned = align_keypoints(keypoints, boxes, _OFFSETS, positions, size)
        used = [aligned[_ROWS.index(("a", f)), 16, 2] > 0 for f in range(4)]
        # Frame 2 seen 0.75 frames earlier lands inside, but frame 2 itself is not.
        assert used == ([False, True, False, False] if delay < 0 else [True, False, False, False])
