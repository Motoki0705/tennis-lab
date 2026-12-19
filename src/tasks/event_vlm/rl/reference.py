"""Frozen LoRA references and round-boundary reset provenance for GRPO."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from src.tasks.ball_refiner_3d.post_training.dataset import verify_file
from src.tasks.event_vlm.evaluation.model_files import directory_files_sha256
from src.tasks.event_vlm.sft.training.checkpoint import (
    ADAPTER_CONFIG,
    ADAPTER_WEIGHTS,
    read_checkpoint,
)
from src.utils.inference_benchmark_inputs import read_pinned_json

from .config import GrpoConfig

REFERENCE_STATE = "reference_state"
# Present in REFERENCE_STATE only while a reset still awaits its first active update.
UNVERIFIED_RESET = "unverified_reset"
REFERENCE_DIR = "reference_adapter"
REFERENCE_FILES = tuple(
    f"{REFERENCE_DIR}/{Path(name).name}" for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS)
)
REFERENCE_NAME = "grpo_reference"
# Different forward mini-batches can introduce small BF16 logprob differences.
MAX_INITIAL_RESET_KL = 0.05
ReferenceContext = Callable[[], AbstractContextManager[None]]


def initial_reference() -> dict[str, Any]:
    return {"source_round": 0, "checkpoint_sha256": None, "adapter_files_sha256": None}


@dataclass(frozen=True)
class RoundReference:
    source: dict[str, Any]
    reset: dict[str, Any] | None
    adapter_dir: Path | None

    def plan_fields(self) -> dict[str, Any]:
        return {"reference": self.source, "reference_reset": self.reset}

    def attachments(self) -> dict[str, Path]:
        if self.adapter_dir is None:
            return {}
        return {name: self.adapter_dir / Path(name).name for name in REFERENCE_FILES}


def reference_checkpoint_files(state: dict[str, Any]) -> tuple[str, ...]:
    reference_state = state.get(REFERENCE_STATE)
    if reference_state is not None and reference_state["reference"]["source_round"] > 0:
        return REFERENCE_FILES
    return ()


def read_round_checkpoint(
    checkpoint: Path, state: dict[str, Any], identity: dict[str, Any]
) -> dict[str, Any]:
    if "latest_checkpoint_sha256" in state:
        verify_file(checkpoint / "checkpoint.json", state["latest_checkpoint_sha256"])
    progress: dict[str, Any] = read_checkpoint(
        checkpoint, identity, extra_files=reference_checkpoint_files(state)
    )
    if progress["step"] != state["latest_step"]:
        raise ValueError("GRPO checkpoint step differs from the saved round state")
    if progress.get(REFERENCE_STATE) != state.get(REFERENCE_STATE):
        raise ValueError("GRPO checkpoint reference state differs from the round state")
    return progress


def round_reference(
    *,
    cfg: GrpoConfig,
    state: dict[str, Any],
    resume: Path | None,
    adapter_sha256: str | None,
) -> RoundReference | None:
    threshold = cfg.reference_reset_kl_threshold
    previous = state.get(REFERENCE_STATE)
    if threshold is None:
        if previous is not None:
            raise ValueError(
                "A checkpoint with reference resets needs its original threshold"
            )
        return None
    if resume is None:
        return RoundReference(initial_reference(), None, None)

    checkpoint = read_pinned_json(
        resume / "checkpoint.json", state["latest_checkpoint_sha256"]
    )
    expected_config = cfg.to_dict()
    if previous is None:
        del expected_config["reference_reset_kl_threshold"]
    if checkpoint["identity"]["config"] != expected_config:
        raise ValueError("GRPO reference reset resume has different training settings")
    if checkpoint["progress"].get(REFERENCE_STATE) != previous:
        raise ValueError("GRPO checkpoint reference state differs from the round state")

    completed = state["completed_rounds"]
    trigger = previous["pending_reset"] if previous is not None else None
    if trigger is not None and (
        trigger["round_number"] != completed
        or not 1 <= trigger["step"] <= state["latest_step"]
        or not math.isfinite(trigger["kl_mean"])
        or trigger["kl_mean"] <= threshold
    ):
        raise ValueError("Invalid saved GRPO reference reset trigger")
    if previous is None or trigger is not None:
        if adapter_sha256 is None:
            raise ValueError("A reference reset requires a pinned rollout adapter")
        return RoundReference(
            {
                "source_round": completed,
                "checkpoint_sha256": state["latest_checkpoint_sha256"],
                "adapter_files_sha256": adapter_sha256,
            },
            {
                "round_number": completed + 1,
                "reason": "legacy_resume" if previous is None else "kl_threshold",
                "trigger": trigger,
            },
            resume / "adapter",
        )

    source = previous["reference"]
    if source["source_round"] == 0:
        if source != initial_reference():
            raise ValueError("Invalid provenance for the initial GRPO reference")
        return RoundReference(source, None, None)
    if not 0 < source["source_round"] < completed:
        raise ValueError(
            "GRPO reference source round must precede the saved checkpoint"
        )
    adapter = resume / REFERENCE_DIR
    if (
        directory_files_sha256(adapter, include_hidden=True)
        != source["adapter_files_sha256"]
    ):
        raise ValueError("GRPO reference adapter digest differs from the round state")
    return RoundReference(source, None, adapter)


@contextmanager
def _active_reference(model: Any) -> Iterator[None]:
    model.set_adapter(REFERENCE_NAME, inference_mode=True)
    try:
        yield
    finally:
        model.set_adapter("default")


@contextmanager
def reference_precompute(
    model: Any, reference: RoundReference | None
) -> Iterator[ReferenceContext | None]:
    if reference is None or reference.adapter_dir is None:
        yield None
        return
    if reference.reset is not None:
        # The rollout adapter is the snapshot taken at the reset boundary.
        yield nullcontext
        return
    model.load_adapter(
        reference.adapter_dir, adapter_name=REFERENCE_NAME, is_trainable=False
    )
    try:
        yield partial(_active_reference, model)
    finally:
        model.delete_adapter(REFERENCE_NAME)
