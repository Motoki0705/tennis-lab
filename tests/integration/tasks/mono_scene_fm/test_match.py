"""Pinned local evidence. No database, raw recordings or test-clip contents."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.tasks.mono_scene_fm.configuration.generation import TossSettings
from src.tasks.mono_scene_fm.generate_dataset.contacts import (
    OVERRIDES,
    contact_runs,
    read_overrides,
)
from src.tasks.mono_scene_fm.generate_dataset.dataset import Inputs, example_name
from src.tasks.mono_scene_fm.generate_dataset.inputs import (
    CAMERAS,
    STEP,
    calibration,
    timetable,
)
from src.tasks.mono_scene_fm.generate_dataset.scene import Scene, read_scene
from src.tasks.mono_scene_fm.generate_dataset.smoke import _test_releases
from src.tasks.mono_scene_fm.generate_dataset.source import Match
from src.tasks.mono_scene_fm.generate_dataset.tasks import (
    TASKS,
    TaskList,
    generate_tasks,
)
from src.tasks.mono_scene_fm.generate_dataset.teacher import generate_teacher
from src.tasks.mono_scene_fm.toss import pipeline
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.match_layout import MatchLayout
from src.utils.paths import PROJECT_ROOT


@pytest.mark.local_data
def test_frozen_split_selected_before_any_clip_read_and_serves_agree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = MatchLayout.under(PROJECT_ROOT / "data", "match_001").root.resolve()
    splits, _ = read_match_splits(MatchLayout(root))
    forbidden = set(splits.test) | {"clip_013", "clip_054", "clip_062"}
    original = Path.open

    def check_path(path: Path, *args: Any, **kwargs: Any) -> object:
        assert forbidden.isdisjoint(path.parts), path
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", check_path)
    match = Match.open(root)
    assert len(match.selected) == 55 and set(match.selected).isdisjoint(forbidden)
    for name in forbidden:
        with pytest.raises(ValueError, match="Forbidden"):
            match.clip(name)
    for name, expected in (
        ("clip_000", [(132, 326)]),
        ("clip_002", [(78, 124), (659, 1465)]),
    ):
        scene = read_scene(match.clip(name))
        assert [
            (r.first.frame, r.end) for r in contact_runs(name, scene.events)
        ] == expected


def _check_prepare(
    directory: Path, match: Match, inputs: Inputs, scene: Scene, source: TaskList
) -> None:
    # Exercise A2's end_frame checks without decoding media or making an AI request.
    with (
        patch.object(pipeline, "read_scene", return_value=scene),
        patch.object(pipeline, "render", return_value={"bytes": 1}),
    ):
        summary = pipeline._prepare(directory, match, inputs, source, TossSettings())
        assert summary["tasks"] == 2


@pytest.mark.local_data
def test_clip_058_other_ball_preserved_in_teacher_and_skipped_only_for_runs(
    tmp_path: Path,
) -> None:
    name = "clip_058"
    full = Match.open(MatchLayout.under(PROJECT_ROOT / "data", "match_001").root)
    match = replace(full, selected={name: full.selected[name]})
    clip = match.clip(name)
    scene = read_scene(clip)
    table = timetable(np.arange(clip.count, dtype=np.int64) * STEP)
    inputs = MagicMock(spec=Inputs)
    inputs.sha256 = "synthetic"
    inputs.rows = {(name, camera): {} for camera in CAMERAS}
    inputs.load.side_effect = lambda c, camera: {
        **table,
        **calibration(c.camera(camera)),
    }
    item = dict(
        clip=name,
        event_id="e016",
        frame=480,
        action="ignore_for_runs",
        reason="別球のバウンド",
        decided_by="本人",
        timestamp="2026-12-21T00:00:00Z",
    )
    raw = json.dumps(
        dict(schema_version=1, version="v1", created_by="test", items=[item])
    ).encode()
    (tmp_path / OVERRIDES).write_bytes(raw)
    overrides, _ = read_overrides(tmp_path, match.selected)
    ignored = overrides.ignored_for(name, scene.events)
    runs = contact_runs(name, scene.events, ignored)
    assert [(r.first.frame, r.end) for r in runs] == [(145, 193), (479, 707)]

    # New task lists pin the file and reconstruct the same two spans for A2.
    inputs.root = tmp_path / "inputs"
    with patch(
        "src.tasks.mono_scene_fm.generate_dataset.tasks.read_scene", return_value=scene
    ):
        audit = generate_tasks(match, tmp_path, inputs)
    assert audit["tasks_count"] == 2 and not audit["invalid_runs"]
    source = TaskList.read(match, tmp_path, inputs)
    assert source.document["schema_version"] == 2 and source.spans(scene) == runs
    assert source.document["tasks"][1]["end_frame"] == 707
    with pytest.raises(FileExistsError):
        generate_tasks(match, tmp_path, inputs)
    _check_prepare(tmp_path, match, inputs, scene, source)
    (tmp_path / OVERRIDES).write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="differ"):
        TaskList.read(match, tmp_path, inputs)

    # A1 v1 still has a 479 end. A2 can replay it, the teacher must recompute.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    inputs.root = legacy / "inputs"
    (legacy / OVERRIDES).write_bytes(raw)
    first, second = json.loads((tmp_path / TASKS).read_bytes())["tasks"]
    old = dict(
        schema_version=1,
        version=legacy.name,
        inputs_sha256=inputs.sha256,
        source_sha256=scene.hashes,
        tasks_count=2,
        tasks=[first, dict(second, end_frame=479)],
    )
    (legacy / TASKS).write_text(json.dumps(old))
    original = TaskList.read(match, legacy, inputs)
    assert [r.end for r in original.spans(scene)] == [193, 479, 707]
    _check_prepare(legacy, match, inputs, scene, original)
    release = legacy / "test-only.json"
    _test_releases({name: runs}, release)
    sample = json.loads(release.read_bytes())
    sample["items"][1].update(release_frame=450, ai_proposal=450)
    release.write_text(json.dumps(sample))
    generate_teacher(
        [scene], legacy, inputs, release, allow_unreviewed_release=True, test_only=True
    )
    assert (legacy / TASKS).read_text() == json.dumps(old)
    teacher = legacy / "teacher"
    manifest = json.loads((teacher / "manifest.json").read_bytes())
    for doc in (source.document, manifest):
        assert doc["contact_overrides_sha256"] == sha256(raw).hexdigest()
        assert doc["contact_overrides_version"] == "v1"
    for camera in CAMERAS:
        with np.load(
            teacher / example_name(name, camera), allow_pickle=False
        ) as archive:
            mask = archive["event_ignored_for_runs"]
            assert mask.dtype == np.bool_ and mask.shape == (len(scene.events),)
            assert archive["event_id"][mask].tolist() == ["e016"]
            assert archive["event_frame"][mask].tolist() == [480]
            assert archive["event_kind"][mask].tolist() == ["bounce"]
            assert archive["event_in_point"].tolist() == [
                e.in_point for e in scene.events
            ]
            assert archive["ball_intervals"].tolist() == [[145, 193], [450, 707]]
            f = archive["frame"]
            expected = ((f >= 145) & (f <= 193)) | ((f >= 450) & (f <= 707))
            np.testing.assert_array_equal(archive["ball_weight"], expected)


@pytest.mark.local_data
def test_frozen_a2_and_decisions_cover_all_reviewed_runs() -> None:
    from collections import Counter

    from src.tasks.mono_scene_fm.toss.review import reviewed_releases

    dataset = PROJECT_ROOT / "data/mono_scene_fm/match001-v1"
    root = PROJECT_ROOT / "outputs/mono_scene_fm/annotate/match001-v1/a2-v1"
    match = Match.open(MatchLayout.under(PROJECT_ROOT / "data", "match_001").root)
    doc = reviewed_releases(dataset, root, match, Inputs(match, dataset))
    assert doc.version == "match001-releases-v1" and not doc.test_only
    assert Counter(r.provenance for r in doc.items) == {
        "human_reviewed": 68,
        "human_annotated": 7,
    }
    assert [
        (r.clip, r.serve_id, r.release_frame, r.ai_proposal, r.confidence)
        for r in doc.items
        if r.release_before_clip
    ] == [("clip_008", "e001", 0, None, 0), ("clip_039", "e001", 0, 0, 0)]
    assert [r.release_frame for r in doc.items if r.ai_proposal is None] == [
        0,
        591,
        42,
        44,
        404,
        20,
        44,
    ]
