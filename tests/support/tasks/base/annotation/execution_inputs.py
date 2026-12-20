from __future__ import annotations

import hashlib
from pathlib import Path

from src.tasks.base.annotation.artifacts import (
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.execution.contracts import (
    QueueConfiguration,
    StageLaunch,
)
from src.tasks.base.annotation.execution.runner import (
    stage_directory,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from tests.support.tasks.annotation_execution import queue_config
from tests.support.tasks.annotation_execution import setup as setup
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)


def registered_queue(
    layout: AnnotationLayout, launch: StageLaunch
) -> tuple[QueueConfiguration, ArtifactRef]:
    config = queue_config(layout)
    ref = write_document(
        layout, stage_directory(layout, launch) / "launch.json", launch
    )
    queue = Path(config.directory)
    registration = (
        queue
        / "control/registrations"
        / (
            hashlib.sha256(("annotation-stage:" + ref.digest).encode()).hexdigest()
            + ".receipt"
        )
    )
    registration.parent.mkdir(parents=True)
    registration.write_text("a" * 64 + " moving.job\n")
    for state in ("jobs", "running", "done", "failed", "cancelled"):
        (queue / state).mkdir()
    return config, ref
