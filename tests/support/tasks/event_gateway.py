from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.tasks.event_vlm.evaluation.scoring import (
    GenerationSettings,
    RawPrediction,
    SamplingSettings,
)
from src.tasks.event_vlm.schema import ContactLabel
from src.tasks.event_vlm.sft.chat import WEB_SETTINGS
from src.tasks.event_vlm.vlm_inputs import VideoFrames

WEIGHT = "a" * 64
LABEL = ContactLabel(status="resolved", kind="bounce", subtype="bounce")
TOOL = "<tool_call><function=submit_contact><parameter=status>resolved</parameter><parameter=kind>bounce</parameter><parameter=subtype>bounce</parameter></function></tool_call>"


def _video() -> VideoFrames:
    pixels: NDArray[np.uint8] = np.zeros((3, 24, 32, 3), np.uint8)
    pixels[0, :, :, 0] = 220
    pixels[1, :, :, 1] = 190
    pixels[2, :, :, 2] = 150
    return VideoFrames(pixels, 20, (0, 2, 7))


def _raw() -> RawPrediction:
    return RawPrediction(
        dataset_sha256="6" * 64,
        candidate_id="row-1",
        source="web_annotation",
        reference=LABEL,
        label_disputed=False,
        model="M5",
        revision="b" * 40,
        model_files_sha256=WEIGHT,
        checkpoint=None,
        engine="vllm",
        input=WEB_SETTINGS,
        input_sha256="b" * 64,
        question_sha256="c" * 64,
        show_upstream_kind=False,
        generation=GenerationSettings(
            enable_thinking=True,
            do_sample=True,
            seed=0,
            answer_format="tool_call",
            sampling=SamplingSettings(temperature=1, top_p=0.95, top_k=20),
        ),
        text="Visible bounce.</think>" + TOOL,
        thinking_text="Visible bounce.",
        final_answer=TOOL,
        thinking_tokens=1,
        thinking_end_token_id=248049,
        finish_reason="stop",
        prompt_tokens=3,
        visual_tokens=1,
        generated_tokens=3,
        batch_size=1,
        prepare_seconds=0,
        inference_seconds=0,
        peak_vram_mib=None,
    )
