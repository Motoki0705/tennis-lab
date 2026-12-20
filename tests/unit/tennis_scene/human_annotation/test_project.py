"""Tests for src/tennis_scene/human_annotation/project.py."""

from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipSource,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.storage import save_annotation
from src.tennis_scene.match_layout import MatchLayout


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
    def test_save_invalid_raises(self, match_layout: MatchLayout) -> None:
        with pytest.raises(ValueError, match="Invalid annotation"):
            save_annotation(match_layout, HumanAnnotationProject())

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
