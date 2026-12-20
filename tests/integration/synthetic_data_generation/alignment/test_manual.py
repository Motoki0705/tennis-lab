from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.synthetic_data_generation.alignment.contracts import (
    ALIGNMENT_SCHEMA,
    AlignmentResult,
)
from src.synthetic_data_generation.alignment.manual.geometry import build_manual_result
from src.synthetic_data_generation.alignment.manual.service import AlignmentEditor
from src.synthetic_data_generation.alignment.manual.source import (
    owner_digest,
)
from src.synthetic_data_generation.alignment.validation import (
    load_accepted_layout,
    validate_alignment_outputs,
)
from src.synthetic_data_generation.pipeline.contracts import StageName, StageStatus
from src.synthetic_data_generation.pipeline.run_manifest import (
    MutableRunManifest,
)
from tests.support.manual_alignment import apply_request, edit_layout
from tests.support.manual_alignment import editor as editor
from tests.unit.synthetic_data_generation.alignment.conftest import (
    alignment_evidence as alignment_evidence,
)
from tests.unit.synthetic_data_generation.alignment.conftest import (
    alignment_policy as alignment_policy,
)


def test_human_confirmation_keeps_rejected_metrics_and_round_trips(
    editor: AlignmentEditor,
) -> None:
    result = build_manual_result(editor.source, editor.heatmaps, edit_layout())
    assert all(
        candidate.human_confirmed and candidate.accepted
        for candidate in result.candidates
    )
    assert all(
        candidate.fit.status.value == "rejected" for candidate in result.candidates
    )
    assert all(
        not all(candidate.fit.threshold_checks.values())
        for candidate in result.candidates
    )
    assert all(court.fit_status == "human_confirmed" for court in result.layout.courts)
    assert AlignmentResult.from_dict(result.to_dict()).to_dict() == result.to_dict()
    forged = result.to_dict()
    forged["schema"] = ALIGNMENT_SCHEMA
    with pytest.raises(ValueError):
        AlignmentResult.from_dict(forged)
    with pytest.raises(ValueError, match="cannot be mixed"):
        replace(
            result,
            candidates=(
                result.candidates[0],
                replace(result.candidates[1], human_confirmed=False),
            ),
        )


def test_apply_publishes_canonical_owner_invalidates_descendants_and_retains_history(
    editor: AlignmentEditor,
) -> None:
    old_owner = owner_digest(editor.owner)
    old_revision = editor.revision
    response = editor.apply(apply_request(editor))
    assert editor.revision != old_revision
    assert owner_digest(Path(response["history"]) / "alignment") == old_owner
    assert len(validate_alignment_outputs(editor.owner).layout.courts) == 3
    assert load_accepted_layout(editor.owner).primary_court_instance_id == "court-2"
    manifest = MutableRunManifest.load(editor.root / "run.json")
    assert manifest.stages[StageName.ALIGNMENT].status is StageStatus.COMPLETED
    for stage in (StageName.COURT_DATASET, StageName.REPORT):
        assert manifest.stages[stage].status is StageStatus.INVALIDATED
    assert not (editor.root / "datasets/court").exists()
    assert not (editor.root / "publication").exists()
    reopened = AlignmentEditor(editor.root)
    assert reopened.layout == edit_layout()
    assert reopened.revision == editor.revision
    # Subsequent edits retain the ORIGINAL source frame rather than compounding scale.
    reopened.apply(apply_request(reopened))
    assert (
        validate_alignment_outputs(editor.owner).metric_adapter
        == build_manual_result(
            editor.source, editor.heatmaps, edit_layout()
        ).metric_adapter
    )


def test_failed_exchange_rolls_back_manifest_and_every_owner(
    editor: AlignmentEditor, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_owner = owner_digest(editor.owner)
    run = (editor.root / "run.json").read_bytes()

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("simulated exchange failure")

    monkeypatch.setattr(
        "src.synthetic_data_generation.alignment.manual.service.exchange_owner_directories",
        fail,
    )
    with pytest.raises(OSError, match="simulated"):
        editor.apply(apply_request(editor))
    assert owner_digest(editor.owner) == old_owner
    assert (editor.root / "run.json").read_bytes() == run
    for name in (
        "datasets/court",
        "datasets/blcs",
        "datasets/plcs",
        "report",
        "publication",
    ):
        assert (editor.root / name / "old.txt").read_text() == name


def test_changed_reconstruction_rejects_old_browser_and_reopen(
    editor: AlignmentEditor,
) -> None:
    request = apply_request(editor)
    (editor.camera_export / "scene.json").write_text('{"scene_id":"changed"}')
    with pytest.raises(RuntimeError, match="changed"):
        editor.apply(request)


def test_final_manifest_failure_rolls_back_exchanged_alignment(
    editor: AlignmentEditor, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_owner = owner_digest(editor.owner)
    old_manifest = (editor.root / "run.json").read_bytes()
    original_save = MutableRunManifest.save

    def save(manifest: MutableRunManifest, path: Path) -> None:
        if (
            manifest.stages[StageName.ALIGNMENT].summary.get("authority")
            == "human_confirmed"
        ):
            raise OSError("simulated final manifest failure")
        original_save(manifest, path)

    monkeypatch.setattr(MutableRunManifest, "save", save)
    with pytest.raises(OSError, match="simulated final"):
        editor.apply(apply_request(editor))
    assert owner_digest(editor.owner) == old_owner
    assert (editor.root / "run.json").read_bytes() == old_manifest
    assert (editor.root / "datasets/court/old.txt").exists()


def test_another_editor_apply_is_visible_after_browser_reload(
    editor: AlignmentEditor,
) -> None:
    old_request = apply_request(editor)
    second = AlignmentEditor(editor.root)
    second.apply(apply_request(second))
    with pytest.raises(RuntimeError, match="changed"):
        editor.apply(old_request)
    state = editor.state()
    assert state["revision"] == second.revision
    assert state["layout"] == edit_layout().model_dump()
