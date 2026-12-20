from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan, save_plan
from src.tasks.base.annotation.telemetry.capture import (
    capture,
)
from src.tasks.base.annotation.telemetry.contracts import (
    RenderedImage,
)
from src.tasks.base.annotation.workers.contracts import (
    ExitReceipt,
    Launch,
    PreparedWorker,
    WorkRequest,
)


def event(kind: str, **payload: Any) -> dict[str, Any]:
    return {"type": kind, "timestamp": "2026-10-14T01:00:00Z", "payload": payload}


def usage(response: str | None, **changes: Any) -> dict[str, Any]:
    values = dict(
        input_tokens=100,
        cached_input_tokens=40,
        output_tokens=10,
        reasoning_output_tokens=6,
        total_tokens=110,
    )
    values.update(changes)
    return event("token_usage_record", response_id=response, usage=values)


def picture(color: str = "red") -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (10, 8), color).save(output, "PNG")
    return output.getvalue()


def image_block(data: bytes) -> dict[str, str]:
    return {
        "type": "input_image",
        "detail": "original",
        "image_url": "data:image/png;base64," + base64.b64encode(data).decode(),
    }


@dataclass
class Fixture:
    layout: AnnotationLayout
    launch: ArtifactRef
    execution: ArtifactRef
    rollout: Path
    catalog: tuple[RenderedImage, ...]
    prefix: list[dict[str, Any]]

    def run(self, *items: dict[str, Any], **options: Any) -> ArtifactRef:
        self.rollout.write_text(
            "".join(json.dumps(item) + "\n" for item in [*self.prefix, *items])
        )
        return capture(
            self.layout,
            self.launch,
            self.execution,
            self.catalog,
            rollout=self.rollout,
            **options,
        )

    def tool(
        self, call: str, *, images: tuple[bytes, ...] = ()
    ) -> list[dict[str, Any]]:
        return [
            event(
                "response_item",
                type="custom_tool_call",
                call_id=call,
                name="exec",
                input="render or edit",
            ),
            event(
                "response_item",
                type="custom_tool_call_output",
                call_id=call,
                output=[
                    {"type": "input_text", "text": "表示済"},
                    *[image_block(data) for data in images],
                ],
            ),
        ]


@pytest.fixture
def fixture(tmp_path: Path) -> Fixture:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    ref = write_asset(
        layout, layout.path("campaigns", "inputs", "input.txt"), b"fixture"
    )
    raw = ref.model_dump()
    plan = CampaignPlan.model_validate_json(
        json.dumps(
            {
                "campaign_id": "fixture",
                "phase": "preview",
                "annotation_root": str(layout.root),
                "counts": {
                    "channels": 1,
                    "videos_per_channel": 1,
                    "max_clips_per_video": 1,
                },
                "selection": raw,
                "preparation": raw,
                "code_commit": "a" * 40,
                "code_diff_digest": "b" * 64,
                "agent_model": "gpt-6.1-sol",
                "agent_effort": "max",
                "resources": {
                    "codex_workers": 1,
                    "additional_storage_bytes": 1024**3,
                    "minimum_free_bytes": 1,
                    "total_pss_bytes": 1024**3,
                    "gpu_seconds": 60,
                    "stages": [
                        {
                            "stage": "review",
                            "kind": "codex",
                            "parallel": 1,
                            "threads_per_process": 1,
                        }
                    ],
                },
                "tasks": [
                    {
                        "task": "fixture",
                        "model": {
                            "task": "fixture",
                            "version": "v1",
                            "training_weights": raw,
                            "inference_weights": raw,
                            "configuration": raw,
                        },
                        "inference": raw,
                        "review": None,
                        "learning": None,
                        "products": [
                            {
                                "product": "fixture",
                                "dataset_task": "fixture",
                                "dataset_version": "v1",
                                "component": "labels",
                                "base_snapshot": None,
                                "generation_policy": raw,
                            }
                        ],
                    }
                ],
            }
        )
    )
    plan_ref = annotation_reference(layout, save_plan(layout, plan))
    directory = layout.path("campaigns", "fixture", "workers", "attempt-1")
    launch = Launch(
        work_id="c" * 64,
        attempt="attempt-1",
        plan=plan_ref,
        request=WorkRequest(
            adapter="fixture",
            adapter_version="v1",
            stage="review",
            subject_id="c" * 64,
            payload=ref,
            inputs=(ref,),
        ),
        prepared=PreparedWorker(prompt=ref),
        directory=str(directory),
        code_root=str(tmp_path),
        codex_binary="codex",
        codex_home=str(tmp_path / "codex"),
        timeout_seconds=60,
    )
    launch_ref = write_document(layout, directory / "launch.json", launch)
    execution = ExitReceipt(
        launch_digest=launch_ref.digest,
        exit_code=0,
        status="succeeded",
        started_at="2026-10-14T00:00:00Z",
        ended_at="2026-10-14T00:01:00Z",
        elapsed_seconds=60.0,
        events=ref,
        errors=ref,
        thread_id="11111111-1111-1111-1111-111111111111",
        reason=None,
    )
    execution_ref = write_document(layout, directory / "exit.json", execution)
    catalog = (
        RenderedImage(
            image=write_asset(layout, directory / "original.png", picture()),
            metadata=write_asset(
                layout,
                directory / "render.json",
                b'{"frame":10,"pts":0.4,"annotation_revision":"v1"}\n',
            ),
        ),
    )
    prefix = [
        event(
            "session_meta",
            id=execution.thread_id,
            cwd=str(directory / "work"),
            cli_version="fixture",
            model_provider="openai",
        ),
        event("turn_context", model=plan.agent_model),
    ]
    return Fixture(
        layout, launch_ref, execution_ref, tmp_path / "rollout.jsonl", catalog, prefix
    )
