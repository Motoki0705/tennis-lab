"""The runtime check: which people are the same, and when the difference is too large."""

import copy

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.compare import (
    accepted,
    compare_skeletons,
    compare_view,
)
from src.tasks.mono_scene_fm.multiview.people import essential
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)

A, B, C = [0.0, 0, 100, 200], [50.0, 0, 150, 200], [800.0, 0, 900, 200]


def run(boxes: list[list[list[float]]], shift: float):
    offsets = np.cumsum([0, *map(len, boxes)]).astype(np.int64)
    flat = np.array([b for frame in boxes for b in frame], np.float32)
    rows = np.arange(len(flat))
    keypoints: np.ndarray = np.zeros((len(flat), 17, 3), np.float32)
    keypoints[..., 0] = flat[:, :1] + shift
    keypoints[..., 2] = 0.9
    keypoints[:, 16, 2] = 0.1  # never visible
    score: np.ndarray = np.full(len(flat), 0.8, np.float32)
    digest = "0" * 64
    return (
        PersonDetectionOutput("cam0", offsets, flat, score, rows),
        PersonPoseFeaturesOutput("cam0", offsets, rows, keypoints, digest, digest),
    )


def test_people_are_paired_by_overlap_and_not_by_order() -> None:
    moved = [x + 2 for x in A]
    found = compare_view(run([[A, C], [B]], 0), run([[C, moved], []], 1.5))
    assert (found["saved"], found["new"], found["paired"]) == (3, 2, 2)
    assert found["box_px"]["max"] == 2
    # C moved by the shift alone, A by the box and the shift.
    assert found["keypoint_px"]["count"] == 32
    assert found["keypoint_px"]["max"] == pytest.approx(3.5)
    assert found["keypoint_px"]["median"] == pytest.approx(2.5)


def test_skeleton_difference_and_its_limits() -> None:
    old: np.ndarray = np.zeros((10, 4, 17, 4), np.float32)
    old[:, 1:3, :, 3] = 1
    new = dict(uv=np.zeros((10, 4, 17, 2), np.float32), valid=old[..., 3] > 0)
    new["uv"][:, 1, :8, 0] = 1.9  # 80 of 340 joints: the median stays 0
    report = compare_skeletons(old, new)
    assert report["joints"]["count"] == 340
    assert report["joints"]["p95"] == pytest.approx(1.9)
    assert report["validity_changed"] == 0
    assert accepted([report])
    assert not accepted([report, dict(report, validity_changed=0.04)])
    new["uv"][:, 1, :8, 0] = 2.1
    assert not accepted([compare_skeletons(old, new)])
    new["valid"] = new["valid"].copy()
    new["valid"][:, 2] = False
    assert compare_skeletons(old, new)["validity_changed"] == 0.5


def test_model_identity_ignores_the_runtime_but_not_the_weights() -> None:
    saved = dict(
        assets=dict(checkpoint=dict(path="ckpt/a.pth", sha256="1"), engine_0="x"),
        settings=dict(backend="tensorrt", precision="fp16", short_side=800),
    )
    server = dict(
        assets=dict(checkpoint=dict(path="/srv/a.pth", sha256="1"), extension="y"),
        settings=dict(precision="fp32", short_side=800),
    )
    assert essential(saved) == essential(server)
    for group, key, value in (
        ("assets", "checkpoint", dict(sha256="2")),
        ("settings", "short_side", 640),
    ):
        other: dict = copy.deepcopy(server)
        other[group][key] = value
        assert essential(saved) != essential(other)
