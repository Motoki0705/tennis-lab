"""Editing transactions, stale clients and persistence errors in the browser API."""

import threading
from typing import cast

import pytest
from fastapi import Request
from pydantic import ValidationError

from src.tennis_scene.human_annotation.audio_sync import build_sound_track
from src.tennis_scene.human_annotation.export import ExportSettings
from src.tennis_scene.human_annotation.score_csv import export_scores
from src.tennis_scene.human_annotation.storage import load_annotation
from src.tennis_scene.human_annotation.web.app import _RepeatedRequests
from src.tennis_scene.human_annotation.web.audio import AudioLibrary
from src.tennis_scene.human_annotation.web.jobs import JobRequest, Jobs
from src.tennis_scene.human_annotation.web.service import Edit, RevisionConflict
from tests.support.tennis_scene.human_annotation.audio_sync_inputs import (
    SAMPLE_RATE,
    record_hits,
)
from tests.support.tennis_scene.human_annotation.web_fixtures import (
    _anchor_winner,
    _match_payload,
)
from tests.support.tennis_scene.human_annotation.web_fixtures import editor as editor
from tests.support.time_limit import time_limit


def test_invalid_edits_do_not_mutate_or_save(editor):
    for operation in [
        Edit(revision=0, action="create", start_sec=4, end_sec=2),
        Edit(revision=0, action="offsets", offsets_sec=[1]),
    ]:
        with pytest.raises(ValueError):
            editor.edit(operation)
    assert editor.revision == 0
    assert load_annotation(editor.layout)[1] == editor.digest


@pytest.mark.parametrize(
    ("name", "message"),
    [("../escape", "半角の英数字"), ("ラリー", "半角の英数字"), ("clip_001", "すでに")],
)
def test_a_name_that_cannot_be_used_is_explained(editor, name, message):
    editor.edit(Edit(revision=0, action="create", start_sec=5, end_sec=7))
    saved = editor.digest
    with pytest.raises(ValueError, match=message):
        editor.edit(
            Edit(
                revision=1,
                action="update",
                name="clip_000",
                new_name=name,
                start_sec=2,
                end_sec=4,
            )
        )
    assert editor.revision == 1
    assert load_annotation(editor.layout)[1] == saved


def _loaded(editor):
    return load_annotation(editor.layout)[0]


def test_score_and_rules_preview_save_and_undo_as_single_operations(editor):
    editor.edit(Edit(revision=0, action="create", start_sec=5, end_sec=7))
    editor.edit(Edit(revision=1, action="set_match", match=_match_payload()))
    score = _anchor_winner(
        before={"sets": [0, 0], "games": [0, 0], "points": [3, 3]}, winner="B"
    )
    operation = Edit(revision=2, action="set_score", name="clip_000", score=score)
    before = editor.layout.score_json.read_bytes()
    # Filling in the next clip is the normal result, not something to confirm.
    assert editor.preview(operation) == {
        "revision": 2,
        "changed_clips": [],
        "broken_chain_clips": [],
    }
    assert editor.layout.score_json.read_bytes() == before
    assert all(clip.score is None for clip in editor.project.clips)
    scored = editor.edit(operation)
    assert scored["clips"][1]["score"]["before"]["points"] == [3, 4]
    assert scored["score_views"]["clip_000"]["after"]["points_label"] == "AD B"
    with pytest.raises(RevisionConflict):
        editor.edit(operation)
    with pytest.raises(RevisionConflict):
        editor.preview(operation)

    rule_edit = Edit(revision=3, action="set_match", match=_match_payload(no_ad=True))
    updated = editor.edit(rule_edit)
    assert updated["clips"][1]["score"]["before"] == {
        "sets": [0, 0],
        "games": [0, 1],
        "points": [0, 0],
    }
    assert updated["clips"][1]["score"]["server"] == "B"
    assert _loaded(editor).clips == editor.project.clips
    undone = editor.edit(Edit(revision=4, action="undo"))
    assert undone["clips"] == scored["clips"] and undone["match"] == scored["match"]
    redone = editor.edit(Edit(revision=5, action="redo"))
    assert redone["clips"] == updated["clips"] and redone["match"] == updated["match"]


def test_preview_names_only_the_entered_counts_that_change(editor):
    for revision, start in enumerate((5, 7, 8)):
        editor.edit(
            Edit(revision=revision, action="create", start_sec=start, end_sec=start + 1)
        )
    editor.edit(Edit(revision=3, action="set_match", match=_match_payload()))
    first = _anchor_winner(
        before={"sets": [0, 0], "games": [0, 0], "points": [1, 0]}, winner="A"
    )
    editor.edit(Edit(revision=4, action="set_score", name="clip_000", score=first))
    follow = {**first, "before": None, "before_source": "chain"}
    editor.edit(Edit(revision=5, action="set_score", name="clip_001", score=follow))
    skipped = {
        key: value
        for key, value in {**follow, "status": "not_point", "winner": None, "note": "練習"}.items()
        if key != "before"
    }
    editor.edit(Edit(revision=6, action="set_score", name="clip_002", score=skipped))
    # clip_001 was entered, clip_002 is not a point and clip_003 is only filled in.
    corrected = Edit(
        revision=7, action="set_score", name="clip_000", score={**first, "winner": "B"}
    )
    assert editor.preview(corrected) == {
        "revision": 7,
        "changed_clips": ["clip_001"],
        "broken_chain_clips": [],
    }
    clips = {clip["name"]: clip for clip in editor.edit(corrected)["clips"]}
    assert clips["clip_001"]["score"]["before"]["points"] == [1, 1]
    assert clips["clip_003"]["score"]["before"]["points"] == [2, 1]


def test_match_end_in_existing_chain_refuses_preview_and_apply(editor):
    editor.edit(Edit(revision=0, action="create", start_sec=5, end_sec=7))
    editor.edit(
        Edit(
            revision=1,
            action="set_match",
            match={
                "sides": {"A": "A", "B": "B"},
                "rules": {"type": "soft_tennis", "match_games": 7},
                "first_server": "A",
            },
        )
    )
    before = {"games": [3, 0], "points": [3, 1]}
    editor.edit(
        Edit(
            revision=2,
            action="set_score",
            name="clip_000",
            score=_anchor_winner(before=before, winner="B"),
        )
    )
    edit = Edit(
        revision=3,
        action="set_score",
        name="clip_000",
        score=_anchor_winner(before=before, winner="A"),
    )
    saved = editor.layout.score_json.read_bytes()
    for apply in (editor.preview, editor.edit):
        with pytest.raises(ValueError, match="clip 'clip_001'.*試合終了後"):
            apply(edit)
        assert editor.layout.score_json.read_bytes() == saved and editor.revision == 3
    editor.edit(Edit(revision=3, action="set_score", name="clip_001", score=None))
    terminal = editor.edit(edit.model_copy(update={"revision": 4}))
    assert terminal["clips"][1]["score"] is None
    assert terminal["score_views"]["clip_000"]["after"]["points_label"] == "試合終了"


@pytest.mark.parametrize("stop", ["unknown", "multiple_points", None])
def test_breaking_confirmed_chain_requires_a_new_anchor_before_export(editor, stop):
    editor.edit(Edit(revision=0, action="create", start_sec=5, end_sec=7))
    editor.edit(Edit(revision=1, action="set_match", match=_match_payload()))
    before = {"sets": [0, 0], "games": [0, 0], "points": [2, 1]}
    first = _anchor_winner(before=before, winner="A")
    editor.edit(Edit(revision=2, action="set_score", name="clip_000", score=first))
    second = {
        **first,
        "before": None,
        "before_source": "chain",
        "winner": "B",
        "note": "映像で確認",
    }
    editor.edit(Edit(revision=3, action="set_score", name="clip_001", score=second))
    linked = editor.edit(Edit(revision=4, action="create", start_sec=7, end_sec=8))
    assert linked["score_views"]["clip_001"]["after"]["points"] == [3, 2]
    assert linked["score_views"]["clip_002"]["chain_available"]
    saved = editor.layout.score_json.read_bytes()

    replacement = (
        {**first, "status": stop, "winner": None, "note": "判定保留"} if stop else None
    )
    edit = Edit(revision=5, action="set_score", name="clip_000", score=replacement)
    assert editor.preview(edit) == {
        "revision": 5,
        "changed_clips": [],
        "broken_chain_clips": ["clip_001"],
    }
    assert editor.layout.score_json.read_bytes() == saved and editor.revision == 5
    broken = editor.edit(edit)
    assert broken["clips"][1]["score"] == linked["clips"][1]["score"]
    assert broken["score_views"]["clip_001"]["chain_broken"]
    assert broken["score_views"]["clip_001"]["after"] is None
    assert broken["score_views"]["clip_001"]["before_points"] is None
    assert not broken["score_views"]["clip_002"]["chain_available"]
    reloaded = _loaded(editor)
    assert reloaded.clips[1].score.before_source == "chain"
    with pytest.raises(ValueError, match="つながりが切れた.*clip_001"):
        export_scores(reloaded)
    with pytest.raises(ValueError, match="手入力"):
        editor.edit(Edit(revision=6, action="set_score", name="clip_001", score=second))

    fixed = editor.edit(
        Edit(
            revision=6,
            action="set_score",
            name="clip_001",
            score={
                **second,
                "before_source": "anchor",
                "before": {**before, "points": [3, 1]},
            },
        )
    )
    assert not fixed["score_views"]["clip_001"]["chain_broken"]
    assert fixed["score_views"]["clip_001"]["after"]["points"] == [3, 2]
    assert fixed["clips"][1]["score"]["note"] == "映像で確認"
    assert fixed["clips"][2]["score"]["before"]["points"] == [3, 2]
    assert "clip_001,confirmed," in export_scores(_loaded(editor))
    assert editor.edit(Edit(revision=7, action="undo"))["score_views"]["clip_001"][
        "chain_broken"
    ]
    restored = editor.edit(Edit(revision=8, action="undo"))
    assert restored["score_views"]["clip_001"] == linked["score_views"]["clip_001"]
    assert "clip_001,confirmed," in export_scores(_loaded(editor))


def test_csv_import_undo_and_rename_move_delete_keep_clip_identity(editor):
    editor.edit(Edit(revision=0, action="create", start_sec=5, end_sec=7))
    editor.edit(Edit(revision=1, action="set_match", match=_match_payload()))
    csv_text = export_scores(editor.project) + (
        "clip_000,confirmed,0,0,0,0,1,0,A,A,first\r\n"
        "clip_001,confirmed,0,0,0,0,2,0,A,B,second\r\n"
    )
    imported = editor.edit(Edit(revision=2, action="import_scores", csv_text=csv_text))
    assert editor.edit(Edit(revision=3, action="undo"))["clips"][0]["score"] is None
    assert all(clip.score is None for clip in editor.project.clips)
    assert editor.edit(Edit(revision=4, action="redo"))["clips"] == imported["clips"]
    renamed = editor.edit(
        Edit(
            revision=5,
            action="update",
            name="clip_000",
            new_name="moved",
            start_sec=7,
            end_sec=9,
        )
    )
    assert renamed["clips"][0]["score"] == imported["clips"][0]["score"]
    assert renamed["clips"][1] == imported["clips"][1]
    assert [clip.score.note for clip in _loaded(editor).clips] == ["first", "second"]
    editor.edit(Edit(revision=6, action="delete", name="moved"))
    assert editor.snapshot()["clips"] == [imported["clips"][1]]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_time_and_offsets_rejected(value):
    with pytest.raises(ValidationError):
        Edit(revision=0, action="create", start_sec=value, end_sec=3)
    with pytest.raises(ValidationError):
        Edit(revision=0, action="offsets", offsets_sec=[value])


class _Sound:
    """Tracks that become available when the test says so."""

    def __init__(self, tracks):
        self.tracks = tracks
        self.waiting = threading.Event()
        self.ready = threading.Event()

    def wait(self, cancel, on_progress):
        on_progress("cam1", 0.5)
        self.waiting.set()
        while not self.ready.wait(0.01):
            if cancel.is_set():
                return None
        return self.tracks


@pytest.fixture
def sync_jobs(editor, rng):
    # cam1 was started 2.5 s before cam0, so its sound comes 2.5 s later.
    sound = _Sound(
        [
            build_sound_track(
                record_hits(rng, start_sec=start),
                sample_rate=SAMPLE_RATE,
                envelope_rate=100.0,
            )
            for start in (2.5, 0.0)
        ]
    )
    settings = ExportSettings(editor.layout.root, 30, 64, 36, 17, False)
    jobs = Jobs(editor, settings, cast(AudioLibrary, sound))
    yield jobs, sound
    jobs.close()


def _finished(jobs):
    with time_limit(20):
        while jobs.snapshot()["status"] == "running":
            threading.Event().wait(0.005)
    return jobs.snapshot()


def test_sync_is_a_proposal_and_cancel_discards_it(editor, sync_jobs):
    jobs, sound = sync_jobs
    jobs.start(JobRequest(revision=0, kind="sync"))
    assert sound.waiting.wait(5)
    running = jobs.snapshot()
    assert running["fraction"] == 0.5 and "cam1" in running["message"]
    with pytest.raises(ValueError, match="処理中"):
        jobs.start(JobRequest(revision=0, kind="sync"))
    jobs.cancel()
    cancelled = _finished(jobs)
    assert cancelled["status"] == "cancelled" and "offsets_sec" not in cancelled

    sound.ready.set()
    jobs.start(JobRequest(revision=0, kind="sync", reference=1))
    done = _finished(jobs)
    assert done["status"] == "done"
    assert done["qualities"] == ["clear", "reference"]
    # A clip already refers to the shared clock, so the reference must not move.
    assert done["offsets_sec"] == pytest.approx([-3.5, -1.0], abs=0.01)
    assert [source.offset_sec for source in editor.project.sources] == [0.0, -1.0]
    assert editor.revision == 0


def test_sync_before_the_first_clip_starts_the_clock_with_the_last_camera(
    editor, sync_jobs
):
    jobs, sound = sync_jobs
    sound.ready.set()
    editor.edit(Edit(revision=0, action="delete", name="clip_000"))
    jobs.start(JobRequest(revision=1, kind="sync", reference=1))
    done = _finished(jobs)
    assert done["qualities"] == ["clear", "reference"]
    assert done["offsets_sec"] == pytest.approx([0.0, 2.5], abs=0.01)


@pytest.mark.parametrize(
    ("request_fields", "message"),
    [
        ({"kind": "sync", "reference": 2}, "基準カメラ"),
        ({"kind": "export", "overwrite": True}, "置き換えるクリップ"),
        ({"kind": "export", "overwrite": True, "clip_names": []}, "置き換えるクリップ"),
    ],
)
def test_jobs_refuse_what_they_cannot_do_exactly(sync_jobs, request_fields, message):
    jobs, _ = sync_jobs
    with pytest.raises(ValueError, match=message):
        jobs.start(JobRequest(revision=0, **request_fields))
    assert jobs.snapshot() == {"status": "idle"}


def test_a_change_sent_again_waits_for_the_first_one_and_gets_its_answer():
    """The page cannot know whether the first request got lost or is still being saved."""
    repeated = _RepeatedRequests()
    carried_out: list[None] = []
    saving, saved, twice = threading.Event(), threading.Event(), threading.Event()

    def save():
        carried_out.append(None)
        (twice if saving.is_set() else saving).set()
        assert saved.wait(10)
        return {"revision": len(carried_out)}

    def named(name: str) -> Request:
        return Request({"type": "http", "headers": [(b"x-annotation-request", name.encode())]})

    answers = []
    first, again = (
        threading.Thread(target=lambda: answers.append(repeated.once(named("one"), save)))
        for _ in range(2)
    )
    first.start()
    assert saving.wait(10)
    again.start()
    assert not twice.wait(0.2)
    saved.set()
    first.join()
    again.join()
    assert answers == [{"revision": 1}, {"revision": 1}]
    assert repeated.once(named("another"), save) == {"revision": 2}
    # Only the latest answers are kept, and a failed change may be tried again.
    for index in range(30):
        repeated.once(named(f"later {index}"), save)
    assert len(repeated._answers) == repeated.KEPT
    with pytest.raises(OSError, match="disk"):
        repeated.once(named("failed"), lambda: (_ for _ in ()).throw(OSError("disk full")))
    assert repeated.once(named("failed"), save)["revision"] == 33
