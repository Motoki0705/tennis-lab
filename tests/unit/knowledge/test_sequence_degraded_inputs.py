from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from runpy import run_path
from subprocess import run
from sys import executable

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.comparison.contact_alignment import AlignedContact
from src.tennis_scene.analytics.events import StreamEvent
from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip, V4Event
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.utils.paths import PROJECT_ROOT


@pytest.fixture
def edits(monkeypatch: pytest.MonkeyPatch) -> dict:
    pytest.importorskip("sqlalchemy")
    root = PROJECT_ROOT / "knowledge/runs"
    monkeypatch.syspath_prepend(str(root / "run-meiji-v6-error-propagation-pilot"))
    monkeypatch.syspath_prepend(str(root / "run-meiji-v6-error-propagation"))
    return run_path(str(root / "run-i3449-sequence-error-propagation/degraded.py"))


def test_e4_carries_only_the_original_label_to_a_supported_destination(
    edits: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    labels = (
        V4Event(
            "serve",
            10,
            "shot",
            "serve_underhand",
            "probable",
            2,
            -1,
            True,
            True,
            None,
            {},
        ),
        V4Event(
            "volley",
            28,
            "shot",
            "volley_backhand",
            "certain",
            1,
            1,
            True,
            True,
            None,
            {},
        ),
        V4Event("smash", 45, "shot", "smash", "uncertain", 3, -1, True, True, None, {}),
    )
    info = ClipManifest(
        tmp_path,
        "meiji",
        "video_000/clip_000",
        "video_000",
        "clip_000",
        30.0,
        60,
        640,
        360,
        (),
        (),
        (),
    )
    clip = V4Clip(info, "test", 0.0, 2.0, labels, np.ones(60, dtype=np.bool_), {})
    aligned = (
        AlignedContact(10, "shot", 11, None, "a" * 64),
        AlignedContact(28, "shot", 29, None, "b" * 64),
        AlignedContact(45, "shot", None, "no_observed_support", "c" * 64),
    )

    def check(_session, edit):
        assert edit.selection == ((12, "shot"), (30, "shot"), (44, "shot"))
        return ((12, "shot"), (44, "shot")), tuple(
            StreamEvent(
                GeometryEvent(f"coarse/{frame}", frame, kind),
                frame != 30,
                evidence={"flags": []},
            )
            for frame, kind in edit.selection
        )

    edit_labels = edits["edit_labels"]
    monkeypatch.setitem(edit_labels.__globals__, "check_edited_contacts", check)
    edited, ledger = edit_labels(
        clip,
        ObservationClip(clip.clip_id, 60, 30.0, "d" * 64, {}),
        aligned,
        edits["Condition"]("E4", 1, 42),
        0,
        frozenset(),
    )

    assert [
        (
            row.source_event_id,
            row.frame,
            row.subtype,
            row.status,
            row.frame_uncertainty,
            row.court_side,
        )
        for row in edited.events
    ] == [
        ("serve", 12, "serve_underhand", "probable", 2, -1),
        ("smash", 44, "smash", "uncertain", 3, -1),
    ]
    assert [
        (row["source_event_id"], row["supported"]) for row in ledger["destinations"]
    ] == [("serve", True), ("volley", False), ("smash", True)]
    assert [row["offset_frames"] for row in ledger["destinations"]] == [2, 2, -1]
    assert clip.events == labels


def test_b5_uses_the_registered_valid_population_and_clip_seed(edits: dict) -> None:
    positions: NDArray[np.float32] = np.arange(207 * 3, dtype=np.float32).reshape(
        (207, 3)
    )
    valid: NDArray[np.bool_] = np.ones(207, dtype=np.bool_)
    valid[4] = False
    coverage = valid.copy()
    case = edits["Condition"]("B5", 0.005, 42)
    before = BallTrajectory(positions, valid, 30.0, coverage)
    out, evidence = edits["edit_ball"](None, before, None, case, 3, defaultdict(list))
    assert np.flatnonzero(~out.valid).tolist() == [4, 139]
    assert np.flatnonzero(~before.valid).tolist() == [4]
    assert np.array_equal(out.positions[out.valid], positions[out.valid])
    assert out.event_coverage is coverage
    assert evidence["lost_frames"] == 1


def test_c23_keeps_the_registered_levels_and_excludes_e2(edits: dict) -> None:
    cases = edits["development_conditions"]()
    assert len(cases) == 78
    assert {case.seed for case in cases} == {42, 43, 44}
    assert {case.strength for case in cases if case.axis == "E4"} == {1, 2, 3, 5}
    assert "E2" not in {case.axis for case in cases}
    with pytest.raises(ValueError, match="no observed detailed subtype"):
        edits["prepare_condition"](None, edits["Condition"]("E2", 0.05, 42))


def test_development_guard_rejects_opening_the_held_out_reference(
    tmp_path: Path,
) -> None:
    development = tmp_path / "development-reference.json"
    held_out = tmp_path / "test-reference.json"
    development.write_text("development", encoding="utf-8")
    held_out.write_text("held out", encoding="utf-8")
    bundle = PROJECT_ROOT / "knowledge/runs/run-i3449-sequence-error-propagation"
    script = """
from pathlib import Path
from sys import argv
from execution import guard_reference_files

development, held_out = map(Path, argv[1:])
guard_reference_files(allowed=development)
assert development.read_text() == 'development'
held_out.read_bytes()
"""
    result = run(
        [executable, "-c", script, str(development), str(held_out)],
        cwd=bundle,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert (
        "PermissionError: Scoring reference opened in an isolated job: test-reference.json"
        in result.stderr
    )
