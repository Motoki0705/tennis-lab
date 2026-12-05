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
    THINK_END,
    TOOL_CHOICE,
    TOOL_NAME,
    TOOL_OPEN,
    ContactToolError,
    contact_assistant_turn,
    contact_template_options,
    parse_contact_tool,
    thinking_template_options,
)
from ..schema import ContactLabel

TOOL_PARSER = "qwen3_coder"
REASONING_PARSER = "qwen3"
THINKING_TOOL_PREFIXES = {"M2": "\n\n", "M4": "\n\n", "M5": ""}
_REASONING_PLUGIN = Path(__file__).with_name("qwen3_contact_reasoning.py")
QWEN4_PARSER = "qwen4"
_QWEN4_REASONING_PLUGIN = Path(__file__).with_name("qwen4_contact_reasoning.py")


def structured_output_config(
    enable_thinking: bool, *, model: str = "M4"
) -> dict[str, Any]:
    config: dict[str, Any] = {"backend": "xgrammar", "enable_in_reasoning": False}
    if enable_thinking:
        qwen4 = model == "M5"
        config.update(
            reasoning_parser=QWEN4_PARSER if qwen4 else REASONING_PARSER,
            reasoning_parser_plugin=str(
                _QWEN4_REASONING_PLUGIN if qwen4 else _REASONING_PLUGIN
            ),
        )
    return config


def _m5_thinking_tool_open_id(tokenizer: Any) -> int:
    # Qwen4 renders and tokenizes protocol segments with its native chat encoder.
    messages = [{"role": "user", "content": "Classify the contact."}]
    assistant = contact_assistant_turn(
        messages,
        label=ContactLabel(status="no_event"),
        enable_thinking=True,
        reasoning="There is no visible contact.",
    )
    options = contact_template_options(enable_thinking=True)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, **options
    )
    transcript = tokenizer.apply_chat_template(
        [*messages, assistant], tokenize=True, add_generation_prompt=False, **options
    )
    think_end = tokenizer.convert_tokens_to_ids(THINK_END)
    tool_open = tokenizer.convert_tokens_to_ids(TOOL_OPEN)
    target = transcript[len(prompt) :]
    if (
        transcript[: len(prompt)] != prompt
        or any(type(token) is not int or token < 0 for token in (think_end, tool_open))
        or tokenizer.decode([think_end, tool_open]) != THINK_END + TOOL_OPEN
        or target.count(think_end) != 1
        or target.count(tool_open) != 1
        or target.index(tool_open) != target.index(think_end) + 1
    ):
        raise ValueError(
            "The pinned M5 template must place <tool_call> immediately after </think>"
        )
    return int(tool_open)


def _thinking_tool_tag(structural_tag: str, tokenizer: Any, model: str) -> str:
    tag = json.loads(structural_tag)
    call = tag["format"]
    if model == "M5":
        begin = call.get("begin")
        if (
            call["type"] != "tag"
            or not isinstance(begin, str)
            or not begin.startswith(TOOL_OPEN)
        ):
            raise ValueError("The M5 named tool grammar must begin with <tool_call>")
        # Fix the first answer token to the native opener. No separator is legal.
        first_ids = [_m5_thinking_tool_open_id(tokenizer)]
        call["begin"] = begin.removeprefix(TOOL_OPEN)
    else:
        first_ids = tokenizer.encode(
            THINKING_TOOL_PREFIXES[model], add_special_tokens=False
        )
        if not first_ids:
            raise ValueError("The contact answer prefix must encode to tokens")
    tag["format"] = {
        "type": "sequence",
        "elements": [
            *({"type": "token", "token": token_id} for token_id in first_ids),
            call,
        ],
    }
    return json.dumps(tag)


class VllmContactTool:
    """Use the same named-call grammar builder and parser as Chat Completions."""

    def __init__(
        self, tokenizer: Any, model: str, *, enable_thinking: bool = False
    ) -> None:
        self.parser_name = QWEN4_PARSER if model == "M5" else TOOL_PARSER
        if model != "M5" and version("vllm").partition("+")[0] != "0.34.0":
            raise ValueError("The contact tool requires vLLM 0.34.0")
        from vllm.entrypoints.openai.chat_completion.protocol import (  # type: ignore[import-not-found]
            ChatCompletionRequest,
        )
        from vllm.parser import ParserManager  # type: ignore[import-not-found]

        template_options = (
            {
                "chat_template_kwargs": thinking_template_options(
                    enable_thinking=enable_thinking
                )
            }
            if model == "M5"
            else {}
        )
        request = ChatCompletionRequest(
            model=model,
            # The grammar depends only on the tool configuration. Actual video
            # prompts are rendered once in the prefetch path.
            messages=[],
            tools=[CONTACT_TOOL],
            tool_choice=TOOL_CHOICE,
            parallel_tool_calls=False,
            skip_special_tokens=False,
            **template_options,
        )
        parser = ParserManager.get_parser(
            tool_parser_name=self.parser_name,
            enable_auto_tools=True,
            tokenizer=tokenizer,
        )
        if parser is None:
            raise RuntimeError(f"vLLM did not resolve {self.parser_name}")
        self.parser = parser(tokenizer, request.tools, **template_options)
        self.request = self.parser.adjust_request(request)
        self.params = self.request.extract_structured_outputs()
        if self.params is None or not self.params.structural_tag:
            raise RuntimeError("vLLM did not activate the named contact tool grammar")
        if enable_thinking:
            self.params = replace(
                self.params,
                structural_tag=_thinking_tool_tag(
                    self.params.structural_tag, tokenizer, model
                ),
            )

    @property
    def runtime(self) -> dict[str, Any]:
        return {
            "tool_parser": self.parser_name,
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
