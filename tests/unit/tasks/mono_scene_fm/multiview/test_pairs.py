"""Two methods are compared on the same clips, and never over both uses at once."""

import json
from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.multiview.pairs import compare

CLIPS = ("video_000-clip_001", "video_002-clip_001", "video_002-clip_002")


def run(
    root: Path,
    name: str,
    offset: float,
    *,
    trained: bool = False,
    teacher: str = "t",
    unseen: str | None = None,
) -> Path:
    """Scores 1, 2, 3 for the clips. cam1 is 0.2 worse than cam0."""
    drawn, sides = [], []
    for i, clip in enumerate(CLIPS):
        for camera, extra in (("cam0", 0.0), ("cam1", 0.2)):
            value = None if clip == unseen else i + 1 + extra + offset
            row = dict(clip=clip, camera=camera)
            drawn.append(
                row | dict(metrics=dict(ball_m=value, pelvis_m=1.0, mpjpe_mm=5.0))
            )
            # One view has no far player.
            far = {} if (i, extra) == (1, 0.2) else dict(far_pelvis_m=3 + offset)
            near = dict(near_pelvis_m=1.0, near_mpjpe_mm=5.0)
            sides.append(row | dict(metrics=near | far))
    digests = dict(inputs_sha256="i", skeletons_sha256="s", teacher_sha256=teacher)
    report = dict(
        dataset=digests, trained_on=["video_000"] * trained, sides=dict(examples=sides)
    )
    summary = dict(experiment=name, body_sha256={}, meiji_val=report)
    (root / name / "meiji3").mkdir(parents=True)
    (root / name / "summary.json").write_text(json.dumps(summary))
    path = root / name / "meiji3/seed0.json"
    path.write_text(json.dumps(dict(examples=drawn)))
    return root / name


def test_views_then_seeds_are_averaged_before_the_clips_are_paired(
    tmp_path: Path,
) -> None:
    new = [run(tmp_path, n, x) for n, x in (("new", -0.5), ("new-43", 0.1))]
    old = [run(tmp_path, n, x) for n, x in (("old", 0.0), ("old-43", 0.0))]
    report = compare(new, old)
    ball = report["val"]["ball_m"]
    assert ball["right"] == pytest.approx(2.6)  # clips 2 and 3, over two cameras
    assert ball["difference"] == pytest.approx(-0.2)
    assert ball["by_seed"] == pytest.approx([-0.5, 0.1])
    assert ball["clips"] == pytest.approx({CLIPS[1]: -0.2, CLIPS[2]: -0.2})
    assert ball["ci95"] == pytest.approx([-0.2, -0.2])
    assert set(report["train"]["ball_m"]["clips"]) == {CLIPS[0]}
    assert set(report["all"]["ball_m"]["clips"]) == set(CLIPS)
    assert report["val"]["far_pelvis_m"]["difference"] == pytest.approx(-0.2)
    # No view has this score, so there is nothing to report.
    assert "far_mpjpe_mm" not in report["val"]


def test_a_model_trained_on_a_recording_gets_no_mean_over_all(tmp_path: Path) -> None:
    pair = run(tmp_path, "new", 0.0, trained=True), run(tmp_path, "old", 0.0)
    assert "all" not in compare([pair[0]], [pair[1]])


def test_clips_without_a_teacher_are_named_and_never_dropped_on_one_side(
    tmp_path: Path,
) -> None:
    new, old, other = (
        run(tmp_path, "new", 0.0, unseen=CLIPS[1]),
        run(tmp_path, "old", 0.0, unseen=CLIPS[1]),
        run(tmp_path, "other", 0.0),
    )
    ball = compare([new], [old])["val"]["ball_m"]
    assert ball["clips_without_teacher"] == [CLIPS[1]]
    assert set(ball["clips"]) == {CLIPS[2]}
    with pytest.raises(ValueError, match="different clips"):
        compare([new], [other])


def test_runs_scored_with_another_teacher_or_another_number_of_seeds_are_refused(
    tmp_path: Path,
) -> None:
    new, old = run(tmp_path, "new", 0.0), run(tmp_path, "old", 0.0, teacher="u")
    with pytest.raises(ValueError, match="Mismatched"):
        compare([new], [old])
    with pytest.raises(ValueError, match="same training seeds"):
        compare([new, old], [old])
    with pytest.raises(ValueError, match="distinct"):
        compare([new], [new])
