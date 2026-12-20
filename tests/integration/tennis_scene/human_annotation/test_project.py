from typing import Any

import pytest

from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipScore,
    ClipSource,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.storage import load_annotation, save_annotation
from src.tennis_scene.match_layout import MatchLayout
from src.utils.io import load_json, save_json_atomic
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


@pytest.mark.parametrize(
    "score_change,message",
    [
        ({"before": {"games": [4, 0], "points": [0, 0]}}, "試合終了後"),
        ({"before": {"games": [0, 0], "points": [True, 0]}}, "非負整数"),
        ({"before": {"games": [0, 0], "points": [1, 0], "sets": [0, 0]}}, "セットマッチでのみ"),
        ({"status": "confirmed"}, "得点側"),
        ({"status": "unknown", "note": "  "}, "理由"),
        ({"status": "multiple_points", "winner": "A"}, "得点側"),
        ({"status": "not_point"}, "keys must be exactly"),
        ({"unexpected": 1}, "keys must be exactly"),
    ],
)
def test_saved_annotation_rejects_invalid_scores_with_clip_name(
    two_camera_project: HumanAnnotationProject,
    match_layout: MatchLayout,
    score_change: dict[str, Any],
    message: str,
) -> None:
    two_camera_project.match = MatchSettings("A", "B", ScoringRules.soft_tennis(7), "A")
    save_annotation(match_layout, two_camera_project)
    ledger = load_json(match_layout.score_json)
    ledger["scores"]["clip_000"] = {
        "status": "auto",
        "before": {"games": [0, 0], "points": [0, 0]},
        "before_source": "anchor",
        "server": "A",
        "server_source": "auto",
        "winner": None,
        "note": "",
        **score_change,
    }
    save_json_atomic(ledger, match_layout.score_json)
    with pytest.raises(ValueError, match=f"clip 'clip_000'.*{message}"):
        load_annotation(match_layout)


@pytest.mark.parametrize("file", ["match_json", "clips_json"])
def test_documents_require_their_schema_keys(two_camera_project, match_layout, file):
    save_annotation(match_layout, two_camera_project)
    path = getattr(match_layout, file)
    document = load_json(path)
    del document["rules" if file == "match_json" else "clips"]
    save_json_atomic(document, path)
    with pytest.raises(ValueError, match="keys must be exactly"):
        load_annotation(match_layout)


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

    @pytest.mark.parametrize("path", ["/capture/cam0.mp4", "../raw/cam0.mp4", "raw/cam1.mp4"])
    def test_noncanonical_source_path_is_rejected(self, two_camera_project, match_layout, path):
        save_annotation(match_layout, two_camera_project)
        document = load_json(match_layout.match_json)
        document["cameras"][0]["path"] = path
        save_json_atomic(document, match_layout.match_json)
        with pytest.raises(ValueError, match="invalid raw camera path"):
            load_annotation(match_layout)


    def test_version_mismatch_raises(self, match_layout, two_camera_project) -> None:
        save_annotation(match_layout, two_camera_project)
        document = load_json(match_layout.score_json)
        document["schema_version"] = 2
        save_json_atomic(document, match_layout.score_json)
        with pytest.raises(ValueError, match="unsupported annotation schema"):
            load_annotation(match_layout)

    def test_saving_another_match_preserves_existing_project(
        self, match_layout, two_camera_project
    ) -> None:
        save_annotation(match_layout, two_camera_project)
        before = {path: path.read_bytes() for path in match_layout.annotation_files}
        other = MatchLayout(match_layout.root.with_name("match_002"))
        other.raw_dir.mkdir(parents=True)
        save_annotation(other, HumanAnnotationProject(
            match_id=other.match_id, sources=[ClipSource(other.raw_video("cam0"), "cam0")]
        ))
        assert load_annotation(other)[0].clips == []
        assert all(path.read_bytes() == content for path, content in before.items())
