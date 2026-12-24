"""Truthful, read-only comparison of saved intervals with exported clips."""

import threading
from copy import deepcopy
from time import sleep

import pytest

from src.tennis_scene.human_annotation.export import (
    ExportSettings,
    build_clip_manifest,
    plan_clip_export,
)
from src.tennis_scene.human_annotation.project import Clip
from src.tennis_scene.human_annotation.storage import save_annotation
from src.tennis_scene.human_annotation.web import review
from src.tennis_scene.human_annotation.web.review import review_catalog
from src.tennis_scene.human_annotation.web.service import Edit, Editor
from src.utils.io import save_json_atomic


@pytest.fixture
def review_data(two_camera_project, two_camera_infos, match_layout):
    project = two_camera_project
    infos = two_camera_infos
    digest = save_annotation(match_layout, project)
    directory = match_layout.clip_dir("clip_000")
    settings = ExportSettings(match_layout.root, 30, 64, 36, 17, False)
    plan = plan_clip_export(project, infos, project.clips[0], settings)
    save_json_atomic(build_clip_manifest(plan), match_layout.clip_json("clip_000"))
    for source in project.sources:
        path = match_layout.clip_video("clip_000", source.camera_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"catalog only checks file existence")
    return project, infos, match_layout, digest, directory


def test_registered_export_and_pending_clip_are_distinct_without_writes(review_data):
    project, infos, layout, digest, directory = review_data
    project.clips.append(Clip("clip_001", 5, 6))
    before = {
        p: p.read_bytes()
        for p in (*layout.annotation_files, directory / "clip.json")
    }
    result = review_catalog(project, infos, layout, digest)
    assert result["counts"] == {"exported": 1, "unexported": 1}
    assert result["clips"][0]["export"]["num_frames"] == 60
    assert all(p.read_bytes() == content for p, content in before.items())
    assert not layout.clip_dir("clip_001").exists()


def test_missing_media_is_not_reported_as_registered(review_data):
    project, infos, layout, digest, directory = review_data
    (directory / "media/cam1.mp4").unlink()
    clip = review_catalog(project, infos, layout, digest)["clips"][0]
    assert clip["state"] == "incomplete"
    assert "cam1" in clip["reason"]


@pytest.mark.parametrize(
    ("change", "named"), [("offset", ["時差"]), ("bounds", ["開始", "長さ"])]
)
def test_what_changed_after_the_export_is_named(review_data, change, named):
    project, infos, layout, digest, directory = review_data
    if change == "offset":
        project.sources[1].offset_sec += 0.1
    else:
        project.clips[0].start_sec += 0.1
    result = review_catalog(project, infos, layout, digest)["clips"][0]
    assert result["state"] == "conflict"
    assert all(name in result["reason"] for name in named)
    assert "終了" not in result["reason"]


def test_partial_export_directory_is_reported(review_data):
    project, infos, layout, digest, directory = review_data
    (directory / "clip.json").unlink()
    assert review_catalog(project, infos, layout, digest)["clips"][0]["state"] == "incomplete"


def test_old_or_malformed_manifests_have_explicit_failure(review_data):
    project, infos, layout, digest, directory = review_data
    (directory / "clip.json").write_text('{"version": 1}')
    result = review_catalog(project, infos, layout, digest)["clips"][0]
    assert result["state"] == "invalid"
    assert "読めません" in result["reason"]


@pytest.mark.parametrize(
    "action", ["create", "update", "delete", "offsets", "undo", "redo"]
)
def test_read_only_editor_rejects_all_edits_before_state_or_file_changes(
    review_data, path_resolver, action
):
    project, infos, layout, digest, directory = review_data
    editor = Editor(project, infos, layout, read_only=True)
    original = layout.match_json.read_bytes()
    state = deepcopy(editor.snapshot())
    with pytest.raises(PermissionError, match="読取専用"):
        editor.edit(Edit(revision=0, action=action))
    assert editor.snapshot() == state
    assert layout.match_json.read_bytes() == original


def test_a_save_does_not_wait_until_every_clip_has_been_compared(review_data, monkeypatch):
    project, infos, layout, digest, _ = review_data
    project.clips = [Clip(f"clip_{i:03d}", i / 10, i / 10 + 0.05) for i in range(40)]
    digest = save_annotation(layout, project, expected_digest=digest)
    compared: list[str] = []

    def on_a_busy_disk(project, infos, clip, layout):
        compared.append(clip.name)
        sleep(0.02)
        return {"state": "unexported"}

    monkeypatch.setattr(review, "_inspect_clip", on_a_busy_disk)
    comparison = threading.Thread(target=review_catalog, args=(project, infos, layout, digest))
    comparison.start()
    while not compared:
        sleep(0.001)
    changed = deepcopy(project)
    changed.clips.pop()
    save_annotation(layout, changed, expected_digest=digest)
    already = len(compared)
    comparison.join()
    assert already < len(compared) == 40
