"""Encode a readiness prompt for M2 teacher forcing."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from src.tasks.event_vlm.db_qa.schema import QaRecord
from src.tasks.event_vlm.db_qa.sft_bridge import build_db_qa_messages
from src.tasks.event_vlm.rl.rollout_generation import uses_contact_tool
from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.tasks.event_vlm.sft.chat import Chat
from src.tasks.event_vlm.vlm_inputs import VideoFrames


def encode_prompt(
    adapter: ModelAdapter, content: Chat | QaRecord, videos: Sequence[VideoFrames]
) -> dict[str, Tensor]:
    use_tool = uses_contact_tool(content)
    if isinstance(content, Chat):
        encoded = adapter.encode_payloads(
            content, videos, contact_tool=use_tool, enable_thinking=True
        )
        return dict(encoded.batch)
    encode = (
        adapter.inputs.encode_contact_chat if use_tool else adapter.inputs.encode_chat
    )
    return dict(
        encode(build_db_qa_messages(content), videos=videos, enable_thinking=True)
    )
