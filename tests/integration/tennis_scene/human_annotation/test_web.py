import pytest

from src.tennis_scene.human_annotation import storage
from src.tennis_scene.human_annotation.storage import load_annotation
from src.tennis_scene.human_annotation.web.service import Edit, Editor, RevisionConflict
from tests.support.tennis_scene.human_annotation.web_fixtures import (
    _anchor_winner,
    _match_payload,
)
from tests.support.tennis_scene.human_annotation.web_fixtures import editor as editor
from tests.unit.tennis_scene.human_annotation.conftest import (
    match_layout as match_layout,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    path_resolver as path_resolver,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    two_camera_infos as two_camera_infos,
)
from tests.unit.tennis_scene.human_annotation.conftest import (
    two_camera_project as two_camera_project,
)


def test_edit_undo_redo_survives_reload(editor):
    editor.edit(Edit(revision=0, action="create", start_sec=5, end_sec=7))
    editor.edit(
        Edit(
            revision=1,
            action="update",
            name="clip_001",
            new_name="rally",
            start_sec=5.5,
            end_sec=7.5,
        )
    )
    editor.edit(Edit(revision=2, action="delete", name="clip_000"))
    assert [c.name for c in editor.project.clips] == ["rally"]
    editor.edit(Edit(revision=3, action="undo"))
    assert len(editor.project.clips) == 2
    editor.edit(Edit(revision=4, action="redo"))
    loaded, _ = load_annotation(editor.layout)
    assert loaded.clips[0].clip_key == "clip_001"
    assert loaded.clips[0].name == "rally"
    assert loaded.clips[0].start_sec == 5.5


def test_stale_browser_cannot_overwrite_new_revision(editor):
    editor.edit(Edit(revision=0, action="offsets", offsets_sec=[1, 2]))
    with pytest.raises(RevisionConflict):
        editor.edit(Edit(revision=0, action="delete", name="clip_000"))
    assert len(editor.project.clips) == 1
    assert editor.revision == 1


def test_failed_save_keeps_project_and_history(editor, monkeypatch):
    interval_file = editor.layout.clips_json
    interval_file.write_bytes(interval_file.read_bytes() + b"\n")
    editor = Editor(editor.project, editor.infos, editor.layout)
    editor.edit(Edit(revision=0, action="set_match", match=_match_payload()))
    editor.edit(
        Edit(
            revision=1,
            action="set_score",
            name="clip_000",
            score=_anchor_winner(
                before={"sets": [0, 0], "games": [0, 0], "points": [0, 0]},
                winner="A",
            ),
        )
    )
    before = {path: path.read_bytes() for path in editor.layout.annotation_files}
    original = storage.write_json_atomic

    def fail_once(path, document):
        if path == editor.layout.score_json and not document["scores"]:
            raise OSError("disk full")
        original(path, document)

    with monkeypatch.context() as scoped:
        scoped.setattr(storage, "write_json_atomic", fail_once)
        with pytest.raises(OSError, match="disk full"):
            editor.edit(Edit(revision=2, action="delete", name="clip_000"))
    assert editor.revision == 2
    assert editor.project.clips[0].score is not None
    assert all(path.read_bytes() == value for path, value in before.items())
    assert editor.edit(Edit(revision=2, action="undo"))["clips"][0]["score"] is None


def test_interrupted_save_is_recovered_on_edit_start(editor, monkeypatch):
    editor.edit(Edit(revision=0, action="set_match", match=_match_payload()))
    editor.edit(
        Edit(
            revision=1,
            action="set_score",
            name="clip_000",
            score=_anchor_winner(
                before={"sets": [0, 0], "games": [0, 0], "points": [0, 0]},
                winner="A",
            ),
        )
    )
    original = storage.write_json_atomic

    def interrupt_before_score(path, document):
        if path == editor.layout.score_json:
            raise KeyboardInterrupt
        original(path, document)

    with monkeypatch.context() as scoped:
        scoped.setattr(storage, "write_json_atomic", interrupt_before_score)
        with pytest.raises(KeyboardInterrupt):
            editor.edit(Edit(revision=2, action="delete", name="clip_000"))
    with pytest.raises(ValueError, match="interrupted"):
        load_annotation(editor.layout)

    recovered, digest = load_annotation(editor.layout, recover=True)
    assert digest == editor.digest
    assert recovered.clips[0].score is not None
    assert recovered.clips[0].clip_key == "clip_000"


@pytest.mark.parametrize("interrupt", [False, True], ids=["commit", "recover"])
def test_match_and_score_are_synced_before_clearing_rollback_record(
    editor, monkeypatch, interrupt
):
    editor.edit(Edit(revision=0, action="set_match", match=_match_payload()))
    editor.edit(Edit(
        revision=1, action="set_score", name="clip_000",
        score=_anchor_winner(
            before={"sets": [0, 0], "games": [0, 0], "points": [0, 0]}, winner="A",
        ),
    ))
    layout = editor.layout
    pending = layout.annotation_dir / ".pending.json"
    write_json = storage.write_json_atomic
    sync_directory = storage.sync_directory
    calls = []

    def write(path, document):
        if interrupt and path == layout.score_json:
            raise KeyboardInterrupt
        write_json(path, document)
        calls.append(("write", path, pending.exists()))

    def sync(path):
        sync_directory(path)
        calls.append(("sync", path, pending.exists()))

    monkeypatch.setattr(storage, "write_json_atomic", write)
    monkeypatch.setattr(storage, "sync_directory", sync)
    edit = Edit(
        revision=2, action="set_match", match={**_match_payload(), "first_server": "B"}
    )
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            editor.edit(edit)
        with pytest.raises(ValueError, match="interrupted"):
            load_annotation(layout)
        project, digest = load_annotation(layout, recover=True)
        assert digest == editor.digest
        server = "A"
        writes = [("write", layout.match_json, True)]
    else:
        editor.edit(edit)
        project, digest = load_annotation(layout)
        assert digest == editor.digest
        server = "B"
        writes = [("write", layout.match_json, True), ("write", layout.score_json, True)]
    assert project.match.first_server == project.clips[0].score.server == server
    assert calls == [
        ("sync", layout.root, False),
        ("write", pending, True),
        ("sync", layout.annotation_dir, True),
        *writes,
        ("sync", layout.root, True),
        ("sync", layout.annotation_dir, True),
        ("sync", layout.annotation_dir, False),
    ]


def test_another_editor_cannot_overwrite_a_saved_revision(editor):
    stale = Editor(editor.project, editor.infos, editor.layout)
    editor.edit(Edit(revision=0, action="offsets", offsets_sec=[0, 0.25]))
    with pytest.raises(RevisionConflict):
        stale.edit(Edit(revision=0, action="delete", name="clip_000"))
    assert load_annotation(editor.layout)[0].sources[1].offset_sec == 0.25


def test_new_edit_after_undo_discards_redo(editor):
    editor.edit(Edit(revision=0, action="delete", name="clip_000"))
    editor.edit(Edit(revision=1, action="undo"))
    editor.edit(Edit(revision=2, action="offsets", offsets_sec=[0.5, -1]))
    assert not editor.snapshot()["can_redo"]
    assert editor.snapshot()["common"] == (1, 9)
