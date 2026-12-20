from __future__ import annotations

from typing import Any

import pytest

from src.tasks.ball_detection.annotation.video.agent.contracts import (
    AnnotationPolicy,
)
from src.tasks.ball_detection.annotation.video.agent.worker import BallVideoWorker
from src.tasks.base.annotation.artifacts import read_document
from tests.support.tasks.ball_detection.annotation_cases.video.agent_fixtures import (
    session as session,
)
from tests.support.tasks.blank_agent import BlankSession


@pytest.mark.parametrize("operation", ["video_handoff", "video_rows", "video_image"])
def test_read_service_requires_explicit_identity_when_bypassing_client(
    session: BlankSession, operation: str
) -> None:
    from src.tasks.ball_detection.annotation.video.agent.services import execute_service
    from src.tasks.base.annotation.artifacts import write_document
    from src.tasks.base.annotation.workers.services import ServiceRequest

    parameters: dict[str, Any] = {"camera_id": session.camera}
    if operation == "video_rows":
        parameters["frames"] = [1]
    elif operation == "video_image":
        parameters.update(
            tiles=[dict(frame_index=1, crop=dict(left=0, top=0, right=32, bottom=32))],
            columns=1,
            tile_width=64,
            tile_height=48,
            reason="same assigned frame",
        )
    request = ServiceRequest(
        task_request=session.task_ref, operation=operation, parameters=parameters
    )
    reference = write_document(
        session.layout,
        session.directory / "work/service-requests" / (request.sha256 + ".json"),
        request,
    )
    with pytest.raises(ValueError, match="read_id"):
        execute_service(session.layout, session.plan, reference)
    assert not list((session.directory / "services").glob("*/event.json"))


def test_final_result_cannot_hide_unprocessed_or_change_pinned_policy(
    session: BlankSession,
) -> None:
    with pytest.raises(ValueError, match="unprocessed"):
        session.worker.validate(
            session.layout,
            session.plan,
            session.request,
            session.directory,
            session.decide(),
            session.execution(),
            None,
        )
    other = BallVideoWorker(
        AnnotationPolicy(
            policy_id="sparse", version="2", instructions="choose sparse anchors"
        )
    )
    with pytest.raises((ValueError, FileExistsError)):
        other.prepare(
            session.layout,
            session.plan,
            session.request,
            session.directory.parent / "attempt-0002",
            timeout_seconds=10,
        )
    with pytest.raises(ValueError, match="timeout"):
        session.worker.prepare(
            session.layout,
            session.plan,
            session.request,
            session.directory,
            timeout_seconds=1,
        )


@pytest.mark.parametrize(
    "change",
    [
        "camera",
        "frame",
        "crop",
        "path",
        "overlay",
        "prediction",
        "reference",
        "image_id",
        "oversized",
        "handoff",
    ],
)
def test_parameters_cannot_inject_other_camera_paths_overlays_or_unbounded_inputs(
    session: BlankSession, change: str
) -> None:
    parameters: dict[str, Any] = dict(
        camera_id=session.camera,
        tiles=[dict(frame_index=1, crop=dict(left=0, top=0, right=32, bottom=32))],
        columns=1,
        tile_width=64,
        tile_height=48,
        reason="native crop",
    )
    if change == "camera":
        parameters["camera_id"] = "cam2"
    elif change == "frame":
        parameters["tiles"][0]["frame_index"] = 4
    elif change == "crop":
        parameters["tiles"][0]["crop"]["right"] = 65
    elif change == "oversized":
        parameters["tiles"] *= 17
    elif change == "handoff":
        with pytest.raises(ValueError, match="camera"):
            session.call("video_handoff", {"camera_id": "cam2"})
        return
    else:
        parameters[{"overlay": "drawing"}.get(change, change)] = (
            "../cam2/reference.json"
        )
    with pytest.raises(ValueError):
        session.call("video_image", parameters)


def test_services_reject_foreign_task_reference_and_inactive_attempt(
    session: BlankSession,
) -> None:
    import copy

    from src.tasks.ball_detection.annotation.video.agent.services import execute_service
    from src.tasks.base.annotation.artifacts import write_document
    from src.tasks.base.annotation.workers.contracts import WorkRequest
    from src.tasks.base.annotation.workers.services import ServiceRequest

    other = copy.copy(session)
    other.request = read_document(
        session.layout, session.receipt.registrations[1].request, WorkRequest
    )
    other.prepare(1)
    forged = ServiceRequest(
        task_request=other.task_ref,
        operation="video_handoff",
        parameters={"camera_id": other.camera},
    )
    reference = write_document(
        session.layout,
        session.directory / "work/service-requests" / (forged.sha256 + ".json"),
        forged,
    )
    with pytest.raises(ValueError, match="inbox"):
        execute_service(session.layout, session.plan, reference)
    old_ref = session.service_ref("video_handoff", {"camera_id": session.camera})
    session.prepare(2)
    with pytest.raises(ValueError, match="running worker attempt"):
        execute_service(session.layout, session.plan, old_ref)
