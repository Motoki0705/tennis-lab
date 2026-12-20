from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipScore,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.storage import load_annotation, save_annotation
from src.tennis_scene.match_layout import MatchLayout
from src.utils.io import load_json
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount
from tests.unit.tennis_scene.human_annotation.conftest import (
    match_layout as match_layout,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    path_resolver as path_resolver,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    two_camera_project as two_camera_project,
)


class TestPersistence:
    def test_round_trip(
        self, two_camera_project: HumanAnnotationProject, match_layout: MatchLayout
    ) -> None:
        project = two_camera_project
        project.match = MatchSettings("青ペア", "赤ペア", ScoringRules.soft_tennis(7), "B")
        project.recorded_on = "2026-09-11"
        project.clips[0].score = ClipScore(
            "confirmed", ScoreCount(games=(1, 2), points=(2, 1)), "anchor",
            "A", "auto", "B", "映像で確認",
        )
        project.clips.append(
            Clip("pause", 4, 5, ClipScore("not_point", None, "anchor", "A", "manual", None, "中断"), "clip_001")
        )
        digest = save_annotation(match_layout, project)
        loaded, read_digest = load_annotation(match_layout)
        assert read_digest == digest
        assert loaded.match == project.match
        assert loaded.recorded_on == "2026-09-11"
        assert loaded.sources == project.sources
        assert [clip.to_dict() for clip in loaded.clips] == [clip.to_dict() for clip in project.clips]
        registration = load_json(match_layout.match_json)
        assert registration["cameras"][1] == {"camera_id": "cam1", "path": "raw/cam1.mp4"}
        ledger = load_json(match_layout.score_json)["scores"]
        assert ledger["clip_000"]["before"] == {"games": [1, 2], "points": [2, 1]}
        assert "before" not in ledger["clip_001"]
        assert load_json(match_layout.sync_json)["offsets_sec"] == {"cam0": 0, "cam1": -1}
        assert all(load_json(path)["created_by"] == "human" for path in match_layout.annotation_files)
