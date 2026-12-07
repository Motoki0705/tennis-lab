"""Tests for src/tennis_scene/human_annotation/project.py."""

from pathlib import Path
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


class TestValidate:
    def test_valid_project(self, two_camera_project: HumanAnnotationProject) -> None:
        assert two_camera_project.validate() == []

    def test_empty_sources(self) -> None:
        errors = HumanAnnotationProject().validate()
        assert any("at least one source" in error for error in errors)

    def test_match_id_is_required(self) -> None:
        errors = HumanAnnotationProject(
            sources=[ClipSource(path=Path("a.mp4"), camera_id="cam0")]
        ).validate()
        assert any("match_id" in error for error in errors)

    @pytest.mark.parametrize(
        "match_id", ["../match_001", "video_001", "match_01", "match_١٢٣"]
    )
    def test_match_id_must_be_safe_path_component(
        self, two_camera_project: HumanAnnotationProject, match_id: str
    ) -> None:
        two_camera_project.match_id = match_id
        assert any("match_id" in error for error in two_camera_project.validate())

    def test_duplicate_camera_ids(self) -> None:
        project = HumanAnnotationProject(
            sources=[
                ClipSource(path=Path("a.mp4"), camera_id="cam0"),
                ClipSource(path=Path("b.mp4"), camera_id="cam0"),
            ]
        )
        assert any("unique" in error for error in project.validate())

    def test_non_finite_offset(self) -> None:
        project = HumanAnnotationProject(
            sources=[
                ClipSource(
                    path=Path("a.mp4"), camera_id="cam0", offset_sec=float("nan")
                )
            ]
        )
        assert any("finite" in error for error in project.validate())

    def test_bad_clip_bounds(self, two_camera_project: HumanAnnotationProject) -> None:
        two_camera_project.clips.append(Clip(name="bad", start_sec=5.0, end_sec=5.0))
        assert any(
            "end_sec > start_sec" in error for error in two_camera_project.validate()
        )

    def test_duplicate_clip_names(self, two_camera_project: HumanAnnotationProject) -> None:
        two_camera_project.clips.append(
            Clip(name="clip_000", start_sec=5.0, end_sec=6.0)
        )
        assert any("unique" in error for error in two_camera_project.validate())

    def test_clip_name_must_be_safe_path_component(
        self, two_camera_project: HumanAnnotationProject
    ) -> None:
        two_camera_project.clips[0].name = "../escape"
        assert any("clip name" in error for error in two_camera_project.validate())


class TestNaming:
    def test_next_clip_name_skips_used(
        self, two_camera_project: HumanAnnotationProject, match_layout: MatchLayout
    ) -> None:
        assert two_camera_project.next_clip_name(match_layout.clip_names()) == "clip_001"
        two_camera_project.clips.append(
            Clip(name="clip_001", start_sec=5.0, end_sec=6.0)
        )
        match_layout.clip_dir("clip_002").mkdir(parents=True)
        assert two_camera_project.next_clip_name(match_layout.clip_names()) == "clip_003"

    def test_clip_index_by_name(self, two_camera_project: HumanAnnotationProject) -> None:
        assert two_camera_project.clip_index_by_name("clip_000") == 0
        with pytest.raises(KeyError, match="not found"):
            two_camera_project.clip_index_by_name("nope")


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

    def test_save_invalid_raises(self, match_layout: MatchLayout) -> None:
        with pytest.raises(ValueError, match="Invalid annotation"):
            save_annotation(match_layout, HumanAnnotationProject())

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


@pytest.mark.parametrize(
    "rules",
    [
        {"type": "soft_tennis"},
        {"type": "soft_tennis", "match_games": 6},
        {"type": "tennis", "best_of": 3, "no_ad": "false", "final_set": "tie_break"},
        {"type": "tennis", "best_of": 3, "no_ad": False, "final_set": "unknown"},
        {"type": "unknown"},
    ],
)
def test_match_rejects_invalid_rule_settings(rules: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        MatchSettings.from_dict(
            {"sides": {"A": "A", "B": "B"}, "first_server": "A", "rules": rules}
        )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"unexpected": True}, "keys must be exactly"),
        ({"version": "jsta-2099.v1"}, "Unknown competition rules version"),
        ({"version": "itf-2026.v1"}, "does not match sport"),
    ],
)
def test_match_rejects_unknown_fields_and_incompatible_versions(
    extra: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        MatchSettings.from_dict(
            {
                "sides": {"A": "Alpha", "B": "Beta"},
                "first_server": "A",
                "rules": {"type": "soft_tennis", "match_games": 9, **extra},
            }
        )


@pytest.mark.parametrize(
    ("rules", "version"),
    [
        ({"type": "soft_tennis", "match_games": 9}, "jsta-2021.v1"),
        (
            {"type": "tennis", "best_of": 3, "no_ad": False, "final_set": "tie_break"},
            "itf-2026.v1",
        ),
    ],
)
def test_legacy_rules_resolve_to_the_pinned_version_and_roundtrip(
    rules: dict[str, Any], version: str
) -> None:
    legacy = {"sides": {"A": "Alpha", "B": "Beta"}, "first_server": "A", "rules": rules}
    explicit = {**legacy, "rules": {**rules, "version": version}}

    legacy_match = MatchSettings.from_dict(legacy)
    explicit_match = MatchSettings.from_dict(explicit)

    assert legacy_match.rules == explicit_match.rules
    assert legacy_match.rules.profile.version == version
    assert legacy_match.to_dict() == legacy
    assert explicit_match.to_dict() == explicit
