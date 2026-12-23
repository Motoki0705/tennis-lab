from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src.tasks.annotation import scene_workflow
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.generate_dataset.publishing.publisher import (
    published_web,
)
from src.tasks.base.annotation.artifacts import read_document
from src.tasks.base.annotation.contracts import ArtifactRef, PublicationReceipt
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.provenance import source_identity
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.utils.configuration import PathRole
from src.utils.paths import PROJECT_ROOT
from tests.support.module_process import isolated_module_command
from tests.support.tennis_scene.direct_workflow import (
    complete_annotations,
    direct_fixture,
)


def test_direct_pipeline_selects_the_saved_observations_in_camera_order(tmp_path: Path) -> None:
    fixture = direct_fixture(tmp_path, publish=False)
    nodes = standard_definition(fixture.config, fixture.fixed.source, code_identity="test")
    inputs = [
        (node.name, node.settings) for node in nodes if node.name.startswith("ball_detection/")
    ]
    assert inputs == [
        (f"ball_detection/{camera}", {"input": "saved_video_ball_annotation"})
        for camera in fixture.config.camera_ids
    ]


@pytest.mark.parametrize("publish", [False, True])
def test_optional_publication_and_receipt_interruption_resume_only_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publish: bool
) -> None:
    first_commit = checkout_commit = "a" * 40
    monkeypatch.setattr(
        source_identity, "subprocess",
        SimpleNamespace(check_output=lambda *args, **kw: checkout_commit),
    )
    checkout = tmp_path / "checkout"
    rules = Path("src/tennis_scene/ball_events/rules.py")
    rules_source = checkout / rules
    rules_source.parent.mkdir(parents=True)
    original_rules = (PROJECT_ROOT / rules).read_bytes()
    rules_source.write_bytes(original_rules)
    monkeypatch.setattr("src.tennis_scene.pipeline.orchestration.orchestrator.PROJECT_ROOT", checkout)

    fixture = direct_fixture(tmp_path, publish=publish, registered=not publish)
    # Use valid CUDA settings without constructing a model for empty pose inputs.
    fixture.hydra_config.device = "cuda"
    empty_pose = Mock()
    empty_pose.predict.side_effect = AssertionError("Empty pose stage requested inference")
    monkeypatch.setattr(
        "src.tennis_scene.pipeline.components.people.pose_estimation.ViTPosePose2D",
        Mock(return_value=empty_pose),
    )
    person_runtime = fixture.hydra_config.people_models.runtime
    precision = (
        {"rfdetr_l": "fp32", "rtmpose_x": "fp32"}
        if publish
        else {"rfdetr_l": "fp16", "rtmpose_x": "fp16"}
    )
    for model, value in precision.items():
        person_runtime[model].precision = value
    fixture.config = PipelineRuntimeConfig.from_config(fixture.hydra_config)
    workflow = complete_annotations(fixture)
    before = {
        ref: fixture.layout.artifact_path(ref).read_bytes()
        for ref in workflow.saved().completions
    }
    # These integration cases begin with saved model judgments. The E2E owns
    # actual workers/services and timeout continuation; no need to repeat them.
    forbidden = Mock(
        side_effect=AssertionError("Completed annotation restarted a worker")
    )
    def application(config: PipelineRuntimeConfig) -> TennisSceneOrchestrator:
        return TennisSceneOrchestrator(
            config, annotation_layout=fixture.layout, annotation_controller_factory=forbidden,
        )

    orchestrator = application(fixture.config)
    store = fixture.store / "people-models/rfdetr-l+rtmpose-x"
    args = dict(
        video_paths=fixture.config.video_paths,
        camera_ids=fixture.config.camera_ids,
        video_role=PathRole.DATA,
        store_root=fixture.store,
    )
    writer = scene_workflow.write_document
    if publish:

        def interrupted(layout, path, document):
            if path.name == "publication.json":
                raise InterruptedError(
                    "After publisher commit, before workflow receipt"
                )
            return writer(layout, path, document)

        with monkeypatch.context() as patch:
            patch.setattr(scene_workflow, "write_document", interrupted)
            with pytest.raises(InterruptedError, match="publisher commit"):
                orchestrator.run(**args)
        status = json.loads((store / "run.json").read_text())
        assert status["annotation"]["status"] == status["scene"]["status"] == "complete"
        assert status["dataset"]["status"] == "failed"
        assert not (workflow.directory / "publication.json").exists()
        committed = BallDataset(fixture.layout.repository / "data/ball_detection/web", "web")
        assert len(committed.clips) == 3
        shards = [(committed.root / clip.shard).stat().st_ino for clip in committed.clips]
    else:
        orchestrator.run(**args)
        assert orchestrator.last_receipt["dataset"]["status"] == "not_requested"
        match = MatchLayout.under(tmp_path, "match_001")
        positions = match.ball_positions_json("clip_012")
        document = json.loads(positions.read_bytes())
        assert document["clip_id"] == "match_001/clip_012"
        assert tuple(document["cameras"]) == ("cam0", "cam1", "cam2")
        assert orchestrator.last_receipt["annotation"]["ball_positions"] == match.relative(positions)
        clip_store = orchestrator.last_store
        assert clip_store is not None
        for camera in document["cameras"]:
            reference = clip_store.references()[f"ball_detection/{camera}"]
            assert clip_store.descriptor(reference)["provenance"]["importer"] == "match_ball_positions"

    completion = store / "scene-completion.json"
    original_completion = completion.read_text()
    saved = json.loads(original_completion)
    assert saved["person_precision"] == precision
    fixture.hydra_config.direct_annotation.resume = "publication"
    resumed = PipelineRuntimeConfig.from_config(fixture.hydra_config)
    checkout_commit = "b" * 40
    orchestrator = application(resumed)
    monkeypatch.setattr(
        "src.tennis_scene.pipeline.orchestration.orchestrator.standard_definition",
        Mock(side_effect=AssertionError("Publication recovery rebuilt scene")),
    )
    if publish:
        for model in ("rfdetr_l", "rtmpose_x"):
            with monkeypatch.context() as patch:
                patch.setitem(person_runtime[model], "precision", "fp16")
                orchestrator.config = PipelineRuntimeConfig.from_config(fixture.hydra_config)
                with pytest.raises(ValueError, match="Saved scene person precision differs"):
                    orchestrator.run(**args)
        # A changed scene setting needs a new scene, not the publication of the saved one.
        for section, limit in (("ball_reconstruction", 7.5), ("player_reconstruction", 35.0)):
            with monkeypatch.context() as patch:
                patch.setitem(fixture.hydra_config[section], "reprojection_px", limit)
                orchestrator.config = PipelineRuntimeConfig.from_config(fixture.hydra_config)
                with pytest.raises(ValueError, match=rf"Saved scene settings differ.*\['{section}'\]"):
                    orchestrator.run(**args)
        association = resumed.player_association
        orchestrator.config = replace(resumed, player_association=replace(association, min_margin=association.min_margin + 1))
        with pytest.raises(ValueError, match=r"Saved scene settings differ.*\['player_association'\]"):
            orchestrator.run(**args)
        assert json.loads(completion.read_text()) == saved
        orchestrator.config = resumed
        without_precision = {key: value for key, value in saved.items() if key != "person_precision"}
        completion.write_text(json.dumps(without_precision))
        with pytest.raises(ValueError, match="Saved scene person precision differs"):
            orchestrator.run(**args)
        completion.write_text(json.dumps({key: value for key, value in saved.items() if key != "settings"}))
        with pytest.raises(ValueError, match="no settings record"):
            orchestrator.run(**args)
        assert not (workflow.directory / "publication.json").exists()
        completion.write_text(original_completion)

        rules_source.write_bytes(original_rules + b"\n# simulate a new rule source revision\n")
        changed = application(resumed)
        assert changed.code_identity != orchestrator.code_identity
        with pytest.raises(ValueError, match="Saved event_detection implementation differs"):
            changed.run(**args)
        assert not (workflow.directory / "publication.json").exists()
        assert json.loads(completion.read_text()) == saved
        rules_source.write_bytes(original_rules)

        legacy_receipt = {**saved, "event_detection": {**saved["event_detection"], "code_commit": first_commit}}
        completion.write_text(json.dumps(legacy_receipt))
        with pytest.raises(ValueError, match="Saved scene completion differs"):
            orchestrator.run(**args)
        assert not (workflow.directory / "publication.json").exists()
        completion.write_text(json.dumps(saved))

    scene = orchestrator.run(**args)
    assert scene.ball_3d_valid.tolist() == [True, True, True, False]
    assert scene.metadata["ball_events"]["provenance"]["code_commit"] == first_commit
    status = orchestrator.last_receipt
    assert status["dataset"]["status"] == ("complete" if publish else "not_requested")
    assert status["learning"]["status"] == "not_requested"
    if publish:
        receipt = ArtifactRef.model_validate(status["dataset"]["receipt"])
        publication = read_document(fixture.layout, receipt, PublicationReceipt)
        dataset = published_web(fixture.layout, publication.snapshot)
        assert dataset.digest == committed.digest
        assert [(dataset.root / clip.shard).stat().st_ino for clip in dataset.clips] == shards
        assert len(dataset.clips) == 3 and sum(c.frame_count for c in dataset.clips) == 12
        assert json.loads(completion.read_text()) == saved
        completion.write_text(original_completion)
        orchestrator.run(**args)
        assert orchestrator.last_receipt["dataset"]["receipt"] == receipt.model_dump(
            mode="json"
        )
    else:
        assert not (
            fixture.layout.repository / "data/ball_detection/web"
        ).exists()
    forbidden.assert_not_called()
    for ref, payload in before.items():
        assert fixture.layout.artifact_path(ref).read_bytes() == payload


def test_blank_cli_pins_policy_runs_isolated_condition_and_reports_without_publication(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    # ResourceManager observes its controller PID. Full-suite xdist workers
    # retain unrelated model/rendering memory, which is not this campaign's
    # baseline. Match the clean CPU process in test_automatic_continuation,
    # retaining the real scheduler and the fixed 1536 MiB budget.
    parent_pss = _process_pss()
    result = subprocess.run(
        isolated_module_command(
            "tests.integration.tasks.annotation.test_scene_workflow",
            str(tmp_path),
        ),
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
        capture_output=True,
        text=True,
        timeout=180,
        start_new_session=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    request.node.user_properties.append(
        (
            "resource_controller",
            json.dumps(
                {"pytest_pid": os.getpid(), "pytest_pss_bytes": parent_pss, **report}
            ),
        )
    )
    assert report["controller_pid"] != os.getpid()
    assert os.getpid() not in report["measured_pids"]
    assert report["controller_pss_bytes"] < report["pss_limit_bytes"]


def _process_pss() -> int:
    return next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines()
        if line.startswith("Pss:")
    )


def _exercise_blank_cli(tmp_path: Path) -> dict[str, object]:
    import time

    from src.tasks.annotation.__main__ import main
    from src.tasks.annotation.benchmark.blank import (
        BlankComparison,
        BlankComparisonRequest,
        BlankCondition,
        BlankConditionRegistration,
    )
    from src.tasks.annotation.configuration import configure_local_videos
    from src.tasks.annotation.contracts import LocalAnnotationRuntime
    from src.tasks.annotation.local_controller import LocalAnnotationController
    from src.tasks.annotation.local_videos import LocalVideoConfigurationReceipt
    from src.tasks.ball_detection.annotation.video.agent.contracts import (
        AnnotationPolicy,
    )
    from src.tasks.base.annotation.artifacts import write_document
    from src.tasks.base.annotation.paths import AnnotationLayout
    from tests.support.tasks.annotation_events import AnnotationEvents
    from tests.support.tasks.blank_agent import fake_worker
    from tests.support.tasks.local_annotation import local_configuration

    layout = AnnotationLayout.testing(tmp_path / "annotation")
    cfg = local_configuration(layout, review_timeout=5400)
    cfg = cfg.model_copy(
        update={
            "videos": cfg.videos[:1],
            "campaign": cfg.campaign.model_copy(
                update={
                    "resources": cfg.campaign.resources.model_copy(
                        update={"total_pss_bytes": 1536 * 1024**2}
                    )
                }
            ),
        }
    )
    registration = read_document(
        layout, configure_local_videos(layout, cfg), LocalVideoConfigurationReceipt
    )

    def cli(arguments: list[str]) -> str:
        output = StringIO()
        with (
            patch.object(sys, "argv", ["annotation", *arguments]),
            redirect_stdout(output),
        ):
            main()
        return output.getvalue()

    def call(command, document, name):
        ref = write_document(
            layout, layout.path("campaigns", "cli-inputs", name + ".json"), document
        )
        return ArtifactRef.model_validate_json(
            cli(
                [
                    command,
                    "--operation",
                    str(layout.artifact_path(ref)),
                    "--sha256",
                    ref.digest,
                    "--test-root",
                    str(layout.root),
                ]
            ).strip()
        )

    conditions = tuple(
        call(
            "blank-register",
            BlankConditionRegistration(
                source_plan=registration.plan,
                condition_id=name,
                policy=AnnotationPolicy(
                    policy_id=name,
                    version="1",
                    instructions="Choose camera anchors and revise judgments.",
                ),
            ),
            name,
        )
        for name in ("chronological", "adaptive")
    )
    condition = read_document(layout, conditions[0], BlankCondition)
    local = layout.for_benchmark("chronological")
    runtime = read_document(local, condition.runtime, LocalAnnotationRuntime)
    controller = LocalAnnotationController(
        local, runtime, annotation_policy=condition.policy, test_command=fake_worker()
    )
    baseline = controller.resources.sample()
    proc_pss = _process_pss()
    events = AnnotationEvents(layout.path("campaigns"))
    deadline = time.monotonic() + 90
    try:
        while True:
            status = controller.cycle()
            if status["state"] == "complete":
                break
            assert status["state"] != "blocked" and time.monotonic() < deadline, status
            events.refresh()
            events.wait(
                [
                    *controller.pool.children.values(),
                    *controller.jobs.stages.children.values(),
                ],
                30,
            )
        result = call(
            "blank-compare", BlankComparisonRequest(conditions=conditions), "comparison"
        )
        comparison = read_document(layout, result, BlankComparison)
        assert comparison.results[0][0].worker_kind == "synthetic"
        assert comparison.results[1][0].worker_kind == "not_started"
        assert comparison.acceptance == "unverified"
        status_output = cli(
            [
                "status",
                "--runtime",
                str(layout.artifact_path(condition.runtime)),
                "--sha256",
                condition.runtime.digest,
                "--test-root",
                str(layout.root),
            ],
        )
        assert json.loads(status_output)["state"] == "complete"
        assert not (layout.repository / "data/ball_detection").exists()
        with pytest.raises(ValueError, match="comparison runs"):
            scene_workflow.SceneAnnotationWorkflow(local, Mock())
    finally:
        from src.tasks.base.annotation.workers.contracts import WorkRequest

        for ref in controller.production.requests:
            request = read_document(local, ref, WorkRequest)
            if controller.pool.ledger.task(request.work_id)["state"] in {
                "running",
                "exited",
            }:
                controller.pool.stop(request, reason="comparison test teardown")
        for child in (
            *controller.pool.children.values(),
            *controller.jobs.stages.children.values(),
        ):
            child.wait(timeout=120)
        events.close()
    return {
        "controller_pid": os.getpid(),
        "controller_pss_bytes": baseline.pss_bytes,
        "controller_proc_pss_bytes": proc_pss,
        "measured_pids": [process.pid for process in baseline.processes],
        "pss_limit_bytes": cfg.campaign.resources.total_pss_bytes,
    }


if __name__ == "__main__":
    print(json.dumps(_exercise_blank_cli(Path(sys.argv[1]))))
