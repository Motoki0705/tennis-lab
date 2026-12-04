"""vLLM reasoning plugin that requires the explicit Qwen3 thinking terminator."""

from dataclasses import replace
from typing import Any

from vllm.parser.engine.parser_engine_config import (  # type: ignore[import-not-found]
    ParserState,
)
from vllm.parser.qwen3 import (  # type: ignore[import-not-found]
    Qwen3Parser,
    qwen3_config,
)
from vllm.reasoning import ReasoningParserManager  # type: ignore[import-not-found]
from vllm.reasoning.qwen3_engine_reasoning_parser import (  # type: ignore[import-not-found]
    Qwen3ParserReasoningAdapter,
)


class ExplicitEndQwen3Parser(Qwen3Parser):
    def __init__(self, tokenizer: Any, *args: Any, **kwargs: Any) -> None:
        config = qwen3_config(turn_boundary_tokens=self.TURN_BOUNDARIES)
        # qwen3_config is cached. Give each request its own transitions so
        # the structured-output mask starts only after </think>.
        transitions = config.transitions.copy()
        del transitions[(ParserState.REASONING, "TOOL_START")]
        super().__init__(
            tokenizer,
            *args,
            parser_engine_config=replace(config, transitions=transitions),
            **kwargs,
        )


class ContactReasoningParser(Qwen3ParserReasoningAdapter):
    _parser_engine_cls = ExplicitEndQwen3Parser


ReasoningParserManager.register_module(
    "qwen3", module=ContactReasoningParser, force=True
)
