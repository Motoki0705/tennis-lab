"""Clip-name scoped, all-or-nothing CSV interchange."""

import pytest

from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipScore,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.score_csv import import_scores
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount
from tests.support.tennis_scene.human_annotation.score_csv_fixtures import HEADER


@pytest.mark.parametrize(
    "second_row,message",
    [
        ("missing,auto,,,0,0,1,0,A,,", "見つかりません"),
        ("clip_000,auto,,,0,0,1,0,A,,", "重複"),
        ("second,auto,0,0,0,0,1,0,A,,", "空欄"),
        ("second,confirmed,,,0,0,4,1,A,B,", "ゲーム終了後"),
        ("second,auto,,,0,0,1,0,A,", "11 列"),
    ],
)
def test_invalid_late_row_never_applies_earlier_row(
    two_camera_project: HumanAnnotationProject, second_row: str, message: str
) -> None:
    project = two_camera_project
    project.match = MatchSettings("A", "B", ScoringRules.soft_tennis(7), "A")
    project.clips.append(Clip("second", 4, 5))
    with pytest.raises(ValueError, match=f"CSV 3 行目.*{message}"):
        import_scores(
            project, HEADER + "clip_000,auto,,,0,0,1,0,A,,\n" + second_row + "\n"
        )
    assert all(clip.score is None for clip in project.clips)


def test_hard_csv_requires_set_pair_and_leaves_omitted_clips_untouched(
    two_camera_project: HumanAnnotationProject,
) -> None:
    project = two_camera_project
    project.match = MatchSettings("A", "B", ScoringRules.tennis(3, False, "tie_break"), "A")
    omitted = ClipScore(
        "unknown", ScoreCount(sets=(0, 0)), "anchor", "A", "manual", None, "見えず"
    )
    project.clips.append(Clip("omitted", 4, 5, omitted))
    with pytest.raises(ValueError, match="ヘッダー"):
        import_scores(project, HEADER.replace("sets_a,sets_b", "sets_b,sets_a"))
    with pytest.raises(ValueError, match="sets_a / sets_b"):
        import_scores(project, HEADER + "clip_000,confirmed,,,5,3,3,2,A,A,\n")
    import_scores(project, HEADER + "clip_000,confirmed,1,0,5,3,3,2,B,A,\n")
    assert project.clips[0].score is not None
    assert project.clips[0].score.before == ScoreCount(
        sets=(1, 0), games=(5, 3), points=(3, 2)
    )
    assert project.clips[1].score == omitted
