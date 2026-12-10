"""The single-call protocol shared by event VLM evaluation and SFT."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .schema import ContactLabel

TOOL_NAME = "submit_contact"
TOOL_OPEN = "<tool_call>"
THINK_OPEN = "<think>"
THINK_END = "</think>"
ARGUMENTS = ("status", "kind", "subtype")
CONTACT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Submit the status, kind, and subtype of the candidate contact.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "kind": {"type": ["string", "null"]},
                "subtype": {"type": ["string", "null"]},
            },
            "required": list(ARGUMENTS),
            "additionalProperties": False,
        },
    },
}
TOOL_CHOICE = {"type": "function", "function": {"name": TOOL_NAME}}
_SYSTEM = "<|im_start|>system\n"
_TURN_END = "<|im_end|>"
_CALL = re.compile(
    r"<tool_call>\s*<function=([^<>\s]+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAMETER = re.compile(
    r"<parameter=([^<>\s]+)>((?:(?!</?parameter[=>]).)*)</parameter>", re.DOTALL
)

ToolParseError = Literal[
    "missing_call",
    "multiple_calls",
    "wrong_name",
    "malformed_call",
    "invalid_arguments",
]


class ContactToolError(ValueError):
    def __init__(self, reason: ToolParseError):
        super().__init__(reason)
        self.reason = reason


def unique_json_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Repeated JSON key: {key}")
        result[key] = value
    return result


def thinking_template_options(
    *, enable_thinking: bool, model: str | None = None
) -> dict[str, Any]:
    options: dict[str, Any] = {"enable_thinking": enable_thinking}
    if enable_thinking and model != "M2":
        options["reasoning_effort"] = "xhigh"
    return options


def split_thinking_completion(
    completion_text: str, *, enable_thinking: bool
) -> tuple[bool, str, str]:
    """Split the completion after the prompt's opening tag into validity, reasoning and answer."""
    if not enable_thinking:
        return True, "", completion_text.strip()
    if THINK_OPEN in completion_text or completion_text.count(THINK_END) != 1:
        return False, "", ""
    reasoning, answer = completion_text.split(THINK_END, 1)
    return True, reasoning.strip(), answer.strip()


def contact_template_options(
    *, enable_thinking: bool, model: str | None = None
) -> dict[str, Any]:
    return {
        "tools": [CONTACT_TOOL],
        **thinking_template_options(enable_thinking=enable_thinking, model=model),
    }


def contact_assistant_turn(
    messages: Sequence[dict[str, Any]],
    *,
    label: ContactLabel | None,
    enable_thinking: bool,
    reasoning: str | None,
) -> dict[str, Any] | None:
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("A contact prompt must end with a user message")
    if reasoning is not None and (label is None or not enable_thinking):
        raise ValueError("Reasoning text requires a supervised thinking chat")
    if label is None:
        return None
    values = label.model_dump(mode="json")
    # Pass the XML wire value explicitly because the M2 template stringifies None.
    arguments = {
        key: "null" if values[key] is None else values[key] for key in ARGUMENTS
    }
    return {
        "role": "assistant",
        "content": "",
        "reasoning_content": reasoning or "",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": TOOL_NAME, "arguments": arguments},
            }
        ],
    }


def verify_contact_target(
    target: str, label: ContactLabel, *, enable_thinking: bool
) -> None:
    call = target.removesuffix(_TURN_END)
    if enable_thinking:
        _, boundary, call = call.partition(THINK_END)
        if not boundary:
            raise ValueError("Thinking target is missing </think>")
    if not target.endswith(_TURN_END) or json.loads(parse_contact_tool(call)) != (
        label.model_dump(mode="json")
    ):
        raise ValueError(
            "The contact target did not preserve its arguments and turn end"
        )


@dataclass(frozen=True)
class RenderedContactChat:
    prompt: str
    transcript: str
    target_end: int | None = None


def _system_turn(rendered: str) -> str:
    content, end, _ = rendered.removeprefix(_SYSTEM).partition(_TURN_END + "\n")
    if not rendered.startswith(_SYSTEM) or not end or not content:
        raise ValueError("Expected the pinned Qwen or OneVision system turn")
    return content


def render_contact_chat(
    apply_template: Callable[..., str],
    messages: Sequence[dict[str, Any]],
    *,
    label: ContactLabel | None = None,
    enable_thinking: bool = False,
    reasoning: str | None = None,
    onevision_tool_template: str | None = None,
) -> RenderedContactChat:
    """Render a named-call prompt and optionally its supervised assistant turn."""
    assistant = contact_assistant_turn(
        messages, label=label, enable_thinking=enable_thinking, reasoning=reasoning
    )
    if onevision_tool_template is not None and enable_thinking:
        raise ValueError("OneVision tool chats support non-thinking only")

    options = contact_template_options(enable_thinking=enable_thinking)
    turns = list(messages)
    if onevision_tool_template is not None:
        # OneVision uses Qwen3.5 text and its own video placeholders. Render
        # the official Qwen3.5 system content around the OneVision instruction.
        original = apply_template(turns, tokenize=False, add_generation_prompt=True)
        system = _system_turn(original)
        if turns[0]["role"] == "system":
            turns = turns[1:]
        turns = [{"role": "system", "content": system}, *turns]
        options["chat_template"] = onevision_tool_template

    prompt = apply_template(
        turns, tokenize=False, add_generation_prompt=True, **options
    )
    if "<tools>" not in prompt or f'"{TOOL_NAME}"' not in prompt:
        raise ValueError("The chat template did not render the contact tool")

    transcript = prompt
    if assistant is not None:
        transcript = apply_template(
            [*turns, assistant], tokenize=False, add_generation_prompt=False, **options
        )
        if not transcript.startswith(prompt):
            raise ValueError("Contact tool training changed the generation prompt")

    if onevision_tool_template is not None:
        # Reapply the checkpoint's own video and assistant prefix rendering.
        qwen_system = _system_turn(prompt)
        suffix = transcript[len(prompt) :]
        prompt = apply_template(
            [{"role": "system", "content": qwen_system}, *turns[1:]],
            tokenize=False,
            add_generation_prompt=True,
        )
        transcript = prompt + suffix

    if label is None:
        return RenderedContactChat(prompt, transcript)
    end = len(transcript.rstrip("\n"))
    verify_contact_target(
        transcript[len(prompt) : end], label, enable_thinking=enable_thinking
    )
    return RenderedContactChat(prompt, transcript, end)


def parse_contact_tool(text: str) -> str:
    """Validate the complete XML call and return its arguments as strict JSON."""
    text = text.strip()
    if TOOL_OPEN not in text:
        raise ContactToolError("missing_call")
    if text.count(TOOL_OPEN) > 1 or text.count("<function=") > 1:
        raise ContactToolError("multiple_calls")
    match = _CALL.fullmatch(text)
    if match is None:
        raise ContactToolError("malformed_call")
    name, body = match.groups()
    if name != TOOL_NAME:
        raise ContactToolError("wrong_name")
    values: dict[str, str | None] = {}
    end = 0
    for parameter in _PARAMETER.finditer(body):
        key, value = parameter.groups()
        if (
            body[end : parameter.start()].strip()
            or key not in ARGUMENTS
            or key in values
        ):
            raise ContactToolError("invalid_arguments")
        value = value.removeprefix("\n").removesuffix("\n")
        # Match qwen3_coder's schema-aware XML coercion for nullable strings.
        values[key] = None if key != "status" and value.lower() == "null" else value
        end = parameter.end()
    if body[end:].strip() or values.keys() != set(ARGUMENTS):
        raise ContactToolError("invalid_arguments")
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))
