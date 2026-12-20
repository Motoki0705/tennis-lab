from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipScore,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.score_csv import export_scores, import_scores
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount
from tests.support.tennis_scene.human_annotation.score_csv_fixtures import HEADER
from tests.unit.tennis_scene.human_annotation.conftest import (
    match_layout as match_layout,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    path_resolver as path_resolver,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    two_camera_project as two_camera_project,
)


def test_csv_round_trip_preserves_values_and_defines_import_sources(
    two_camera_project: HumanAnnotationProject,
) -> None:
    project = two_camera_project
    project.match = MatchSettings("青", "赤", ScoringRules.soft_tennis(7), "A")
    clip = project.clips[0]
    clip.score = ClipScore(
        "confirmed",
        ScoreCount(games=(1, 0), points=(3, 1)),
        "chain",
        "B",
        "auto",
        "A",
        '映像,「確認」\n"note"',
    )
    project.clips.insert(
        0,
        Clip(
            "first",
            1,
            2,
            ClipScore(
                "confirmed",
                ScoreCount(games=(1, 0), points=(2, 1)),
                "anchor",
                "B",
                "auto",
                "A",
                "",
            ),
        ),
    )
    project.clips.extend(
        [
            Clip(
                "gap",
                4,
                5,
                ClipScore("not_point", None, "chain", "A", "manual", None, "中断"),
            ),
            Clip("blank", 5, 6),
        ]
    )
    text = export_scores(project)
    assert text.splitlines()[0] + "\n" == HEADER
    assert "clip_000,confirmed,,,1,0,3,1,B,A," in text
    assert "gap,not_point,,,,,,,A,,中断" in text
    assert "blank" not in text
    import_scores(project, "\ufeff" + text)
    assert export_scores(project) == text
    assert clip.score.note == '映像,「確認」\n"note"'
    assert (clip.score.before_source, clip.score.server_source) == ("anchor", "manual")
    assert project.clips[2].score is not None and project.clips[2].score.before is None
    assert project.clips[3].score is None
