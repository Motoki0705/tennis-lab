"""Apply the evaluator's thinking answer prefix to named online tool calls."""

from dataclasses import replace
from typing import Any

from vllm.tool_parsers import ToolParserManager  # type: ignore[import-not-found]

from src.tasks.event_vlm.contact_tool import TOOL_NAME
from src.tasks.event_vlm.evaluation.tool_generation import (
    TOOL_PARSER,
    _thinking_tool_tag,
)

QwenCoder = ToolParserManager.get_tool_parser(TOOL_PARSER)


class ContactToolParser(QwenCoder):  # type: ignore[misc,valid-type]
    def __init__(self, tokenizer: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(tokenizer, *args, **kwargs)
        self.contact_tokenizer = tokenizer

    def adjust_request(self, request: Any) -> Any:
        request = super().adjust_request(request)
        choice = getattr(request, "tool_choice", None)
        if (
            getattr(getattr(choice, "function", None), "name", None) == TOOL_NAME
            and (request.chat_template_kwargs or {}).get("enable_thinking") is True
        ):
            params = request.extract_structured_outputs()
            if params is None or not params.structural_tag:
                raise RuntimeError("Missing the named submit_contact grammar")
            request.structured_outputs = replace(
                params,
                structural_tag=_thinking_tool_tag(
                    params.structural_tag, self.contact_tokenizer, "M2"
                ),
            )
        return request


ToolParserManager.register_module("tennis_lab_qwen3_coder", module=ContactToolParser)
