"""Keep the Qwen4 tool grammar inactive until the explicit thinking delimiter."""

from dataclasses import replace
from typing import Any

from vllm.parser.engine.parser_engine_config import (  # type: ignore[import-not-found]
    ParserState,
)
from vllm.parser.qwen4 import (  # type: ignore[import-not-found]
    Qwen4Parser,
    qwen4_config,
)
from vllm.reasoning import ReasoningParserManager  # type: ignore[import-not-found]
from vllm.reasoning.qwen4_engine_reasoning_parser import (  # type: ignore[import-not-found]
    Qwen4ParserReasoningAdapter,
)


class ExplicitEndQwen4Parser(Qwen4Parser):
    def __init__(self, tokenizer: Any, *args: Any, **kwargs: Any) -> None:
        config = qwen4_config(True)
        transitions = dict(config.transitions)
        del transitions[(ParserState.REASONING, "TOOL_START")]
        super().__init__(
            tokenizer,
            *args,
            parser_engine_config=replace(config, transitions=transitions),
            **kwargs,
        )


class ContactReasoningParser(Qwen4ParserReasoningAdapter):
    _parser_engine_cls = ExplicitEndQwen4Parser


ReasoningParserManager.register_module(
    "qwen4", module=ContactReasoningParser, force=True
)
