"""Connect the contact protocol to the pinned decoding libraries."""

from __future__ import annotations

import json
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

from ..contact_tool import (
    ARGUMENTS,
    CONTACT_TOOL,
    TOOL_CHOICE,
    TOOL_NAME,
    ContactToolError,
    parse_contact_tool,
)

TOOL_PARSER = "qwen3_coder"
REASONING_PARSER = "qwen3"
M4_THINKING_TOOL_PREFIX = "\n\n"
_REASONING_PLUGIN = Path(__file__).with_name("qwen3_contact_reasoning.py")


def structured_output_config(enable_thinking: bool) -> dict[str, Any]:
    config: dict[str, Any] = {"backend": "xgrammar", "enable_in_reasoning": False}
    if enable_thinking:
        config.update(
            reasoning_parser=REASONING_PARSER,
            reasoning_parser_plugin=str(_REASONING_PLUGIN),
        )
    return config


class VllmContactTool:
    """Use the same named-call grammar builder and parser as Chat Completions."""

    def __init__(
        self, tokenizer: Any, model: str, *, enable_thinking: bool = False
    ) -> None:
        if version("vllm").partition("+")[0] != "0.34.0":
            raise ValueError("The contact tool requires vLLM 0.34.0")
        from vllm.entrypoints.openai.chat_completion.protocol import (  # type: ignore[import-not-found]
            ChatCompletionRequest,
        )
        from vllm.parser import ParserManager  # type: ignore[import-not-found]

        request = ChatCompletionRequest(
            model=model,
            # The grammar depends only on the tool configuration. Actual video
            # prompts are rendered once in the prefetch path.
            messages=[],
            tools=[CONTACT_TOOL],
            tool_choice=TOOL_CHOICE,
            parallel_tool_calls=False,
            skip_special_tokens=False,
        )
        parser = ParserManager.get_parser(
            tool_parser_name=TOOL_PARSER,
            enable_auto_tools=True,
            tokenizer=tokenizer,
        )
        if parser is None:
            raise RuntimeError(f"vLLM did not resolve {TOOL_PARSER}")
        self.parser = parser(tokenizer, request.tools)
        self.request = self.parser.adjust_request(request)
        self.params = self.request.extract_structured_outputs()
        if self.params is None or not self.params.structural_tag:
            raise RuntimeError("vLLM did not activate the named contact tool grammar")
        if model == "M4" and enable_thinking:
            # The pinned template places this separator after the reasoning end.
            # A token sequence keeps the separator mandatory and fixes its encoding.
            prefix_ids = tokenizer.encode(
                M4_THINKING_TOOL_PREFIX, add_special_tokens=False
            )
            if not prefix_ids:
                raise ValueError("The contact answer prefix must encode to tokens")
            tag = json.loads(self.params.structural_tag)
            tag["format"] = {
                "type": "sequence",
                "elements": [
                    *({"type": "token", "token": token_id} for token_id in prefix_ids),
                    tag["format"],
                ],
            }
            self.params = replace(self.params, structural_tag=json.dumps(tag))

    @property
    def runtime(self) -> dict[str, Any]:
        return {
            "tool_parser": TOOL_PARSER,
            "xgrammar": version("xgrammar"),
            **self.request.model_dump(
                include={"tools", "tool_choice", "parallel_tool_calls"}
            ),
        }

    def agrees_with_protocol(self, text: str) -> bool:
        try:
            expected = json.loads(parse_contact_tool(text))
        except ContactToolError:
            # The strict scorer records the raw XML failure.
            return True
        result = self.parser.extract_tool_calls(text, self.request)
        if (
            not result.tools_called
            or len(result.tool_calls) != 1
            or (result.content or "").strip()
        ):
            return False
        function = result.tool_calls[0].function
        try:
            return bool(
                function.name == TOOL_NAME
                and json.loads(function.arguments) == expected
            )
        except (ValueError, TypeError):
            return False


class OneVisionContactTool:
    """Compile the Qwen3.5 call as an Outlines token mask for Transformers."""

    # XML values are text, with bare null decoded for the two nullable fields.
    # Reserve '<' for markup. Empty or unknown labels reach the strict scorer.
    pattern = (
        f"<tool_call>\n<function={TOOL_NAME}>\n"
        + "".join(f"<parameter={key}>\n[^<]*\n</parameter>\n" for key in ARGUMENTS)
        + "</function>\n</tool_call>"
    )

    def __init__(self, tokenizer: Any) -> None:
        from outlines.backends.outlines_core import (  # type: ignore[import-not-found]
            OutlinesCoreBackend,
        )
        from outlines.models.transformers import (  # type: ignore[import-not-found]
            TransformerTokenizer,
        )
        from outlines_core import Index  # type: ignore[import-not-found]

        outlines_tokenizer = TransformerTokenizer(tokenizer)
        special = set(tokenizer.all_special_ids) - {tokenizer.eos_token_id}
        vocab = {
            piece: token
            for piece, token in tokenizer.get_vocab().items()
            if token not in special
        }
        vocabulary = OutlinesCoreBackend.create_outlines_core_vocabulary(
            vocab,
            tokenizer.eos_token_id,
            tokenizer.eos_token,
            outlines_tokenizer.convert_token_to_string,
        )
        self.index = Index(self.pattern, vocabulary)

    def logits_processor(self) -> Any:
        from outlines.backends.outlines_core import (
            OutlinesCoreLogitsProcessor,
        )

        return OutlinesCoreLogitsProcessor(self.index, "torch")

    @property
    def runtime(self) -> dict[str, Any]:
        return {
            "outlines": version("outlines"),
            "outlines_core": version("outlines-core"),
            "logits_constraint_regex": self.pattern,
            "tool_parser": "contact_xml",
            "tools": [CONTACT_TOOL],
            "tool_choice": TOOL_CHOICE,
            "parallel_tool_calls": False,
        }
