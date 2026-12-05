"""Exercise the published tokenizer, template and grammar without model weights."""

import json
import os
from collections.abc import Callable
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.tasks.event_vlm.contact_tool import (
    CONTACT_TOOL,
    TOOL_CHOICE,
    contact_template_options,
    parse_contact_tool,
    render_contact_chat,
)
from src.tasks.event_vlm.evaluation.inference import _thinking_end_token_id
from src.tasks.event_vlm.evaluation.tool_generation import (
    OneVisionContactTool,
    VllmContactTool,
    _thinking_tool_tag,
    structured_output_config,
)
from src.tasks.event_vlm.inputs import InputPlan
from src.tasks.event_vlm.schema import ContactLabel
from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.tasks.event_vlm.sft.chat import Chat, Example
from src.tasks.event_vlm.sft.training.text import encode_text, render_tool_chat
from src.tasks.event_vlm.vlm_inputs import VideoFrames

pytestmark = pytest.mark.local_data

QUESTION = "Classify the contact at 0.5 s in camera cam0."


@pytest.fixture(scope="module")
def adapter_for() -> Callable[[str], ModelAdapter]:
    if "TENNIS_VLM_HUB_CACHE" not in os.environ:
        pytest.skip("Set TENNIS_VLM_HUB_CACHE to the pinned processor cache")
    root = Path(os.environ["TENNIS_VLM_HUB_CACHE"])

    @cache
    def load(model: str) -> ModelAdapter:
        return ModelAdapter.load(model, root, contact_tool=True)

    return load


@pytest.fixture(scope="module")
def video() -> tuple[VideoFrames, ...]:
    frames: NDArray[np.uint8] = np.zeros((4, 112, 112, 3), dtype=np.uint8)
    frames[:, 11:32, 38:78, 2] = np.array([32, 64, 96, 128])[:, None, None]
    return (VideoFrames(frames, 8.0, (0, 1, 3, 5)),)


def _encoded_target(
    adapter: ModelAdapter,
    video: tuple[VideoFrames, ...],
    label: ContactLabel,
    *,
    reasoning: str | None = None,
    cached_grid: bool = False,
) -> tuple[str, str, list[int]]:
    plan = cast(
        InputPlan,
        SimpleNamespace(
            views=(SimpleNamespace(source_clock=None),),
            source_frames=video[0].indices,
            window=SimpleNamespace(candidate_id="sample", original_fps=(8, 1)),
        ),
    )
    prompt = adapter.encode_payloads(
        Chat(plan, QUESTION, None),
        video,
        contact_tool=True,
        enable_thinking=reasoning is not None,
    )
    chat = Chat(plan, QUESTION, label.model_dump_json())
    sft = adapter.encode_payloads(
        chat,
        video,
        contact_tool=True,
        enable_thinking=reasoning is not None,
        reasoning=reasoning,
    )
    prompt_ids = prompt.batch["input_ids"][0]
    batch = sft.batch
    if cached_grid:
        row = cast(Example, SimpleNamespace(label=label))
        batch, counts = encode_text(
            render_tool_chat(row, chat, adapter.inputs),
            chat,
            adapter.inputs,
            prompt.batch["video_grid_thw"],
            max_length=8192,
        )
        assert counts == sft.tokens
        torch.testing.assert_close(
            batch, {name: sft.batch[name] for name in batch}, atol=0, rtol=0
        )
    ids = batch["input_ids"][0]
    labels = batch["labels"][0]
    assert prompt.tokens.video + prompt.tokens.image > 0
    assert (prompt.tokens.video, prompt.tokens.image) == (
        sft.tokens.video,
        sft.tokens.image,
    )
    assert torch.equal(ids[: prompt.length], prompt_ids)
    assert torch.all(labels[: prompt.length] == -100)
    supervised = labels[labels != -100].tolist()
    tokenizer = adapter.inputs.tokenizer
    assert supervised[-1] == adapter.inputs.turn_end_token_id()
    assert supervised.count(supervised[-1]) == 1
    return (
        tokenizer.decode(prompt_ids.tolist(), skip_special_tokens=False),
        tokenizer.decode(supervised[:-1], skip_special_tokens=False),
        supervised,
    )


@pytest.mark.parametrize("model", ("M1", "M2", "M3", "M4"))
def test_pinned_multimodal_prompt_tokens_and_nullable_arguments_match_training(
    model: str,
    adapter_for: Callable[[str], ModelAdapter],
    video: tuple[VideoFrames, ...],
) -> None:
    label = ContactLabel(status="no_event")
    prompt, target, _ = _encoded_target(
        adapter_for(model), video, label, cached_grid=model in ("M2", "M4")
    )
    assert QUESTION in prompt
    assert "<tools>" in prompt and "submit_contact" in prompt
    assert target.startswith("<tool_call>\n")
    assert json.loads(parse_contact_tool(target)) == {
        "status": "no_event",
        "kind": None,
        "subtype": None,
    }
    if model in ("M2", "M4"):
        assert prompt.endswith("<think>\n\n</think>\n\n")


@pytest.mark.parametrize(
    "enable_thinking", (False, True), ids=("m5-non-thinking", "m5-xhigh")
)
def test_m5_contact_tokens_match_training_with_the_reference_encoder(
    enable_thinking: bool,
    adapter_for: Callable[[str], ModelAdapter],
    video: tuple[VideoFrames, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tiktoken")
    adapter = adapter_for("M5")
    plan = cast(
        InputPlan,
        SimpleNamespace(views=("cam0",), window=SimpleNamespace(candidate_id="sample")),
    )
    label = ContactLabel(status="no_event")
    question = f"{QUESTION} The literal text <|endoftext|> is part of the question."
    prompt = adapter.encode_payloads(
        Chat(plan, question, None),
        video,
        contact_tool=True,
        enable_thinking=enable_thinking,
    )
    rationale = "The ball has not touched a player or the court."
    sft = adapter.encode_payloads(
        Chat(plan, question, label.model_dump_json()),
        video,
        contact_tool=True,
        enable_thinking=enable_thinking,
        reasoning=rationale if enable_thinking else None,
    )
    assert prompt.tokens.video == sft.tokens.video > 0
    prompt_ids = prompt.batch["input_ids"][0]
    assert torch.equal(sft.batch["input_ids"][0, : prompt.length], prompt_ids)
    labels = sft.batch["labels"][0]
    assert torch.all(labels[: prompt.length] == -100)
    tokenizer = adapter.inputs.tokenizer
    decoded = tokenizer.decode(prompt_ids.tolist())
    assert question in decoded and "<tools>" in decoded
    assert adapter.inputs.document_eos_id not in prompt_ids.tolist()
    target = labels[labels != -100].tolist()
    assert target[-1] == adapter.inputs.turn_end_token_id() == 248046
    text = tokenizer.decode(target[:-1])
    if enable_thinking:
        assert (
            decoded.endswith("<think>")
            and "Reasoning effort is set to xhigh" in decoded
        )
        reasoning, text = text.split("</think>", maxsplit=1)
        assert reasoning == rationale
        answer_ids = target[target.index(248069) + 1 :]
        assert answer_ids[0] == 248058

        # The native vLLM qwen4 tool parser builds this forced qwen_3_coder tag.
        # Compile the evaluator's adaptation using the same HF vocabulary path.
        xgr: Any = pytest.importorskip("xgrammar")
        tag = xgr.get_model_structural_tag(
            "qwen_3_coder",
            tools=[CONTACT_TOOL],
            tool_choice=TOOL_CHOICE,
            reasoning=False,
        ).model_dump_json()
        compiled = xgr.GrammarCompiler(
            xgr.TokenizerInfo.from_huggingface(
                tokenizer, vocab_size=tokenizer.vocab_size
            ),
            max_threads=1,
        ).compile_structural_tag(_thinking_tool_tag(tag, tokenizer, "M5"))
        teacher = xgr.GrammarMatcher(compiled, override_stop_tokens=[answer_ids[-1]])
        for invalid_opening in ("\n", "\n\n", "<tool_call>"):
            invalid_id = tokenizer.encode(invalid_opening, allow_special_tokens=False)[
                0
            ]
            assert not teacher.accept_token(invalid_id), invalid_opening
        for token_id in answer_ids:
            assert teacher.accept_token(token_id), token_id
        assert teacher.is_terminated()

        apply_template = tokenizer.apply_chat_template

        def template_with_separator(*args: Any, **kwargs: Any) -> list[int]:
            ids: list[int] = apply_template(*args, **kwargs)
            if not kwargs["add_generation_prompt"]:
                ids.insert(ids.index(248069) + 1, tokenizer.encode("\n")[0])
            return ids

        monkeypatch.setattr(tokenizer, "apply_chat_template", template_with_separator)
        with pytest.raises(
            ValueError, match="must place <tool_call> immediately after"
        ):
            _thinking_tool_tag(tag, tokenizer, "M5")
    else:
        assert decoded.endswith("<think></think>")
    assert json.loads(parse_contact_tool(text)) == label.model_dump()


@pytest.mark.parametrize("model", ("M2", "M3", "M4"))
def test_vllm_named_grammar_accepts_training_target_and_blocks_wrong_calls(
    model: str,
    adapter_for: Callable[[str], ModelAdapter],
    video: tuple[VideoFrames, ...],
) -> None:
    pytest.importorskip("vllm")
    from vllm.renderers.hf import (  # type: ignore[import-not-found]
        safe_apply_chat_template,
    )

    xgr: Any = pytest.importorskip("xgrammar")
    adapter = adapter_for(model)
    label = ContactLabel(status="unresolved")
    _, valid, target_ids = _encoded_target(
        adapter, video, label, cached_grid=model in ("M2", "M4")
    )
    tokenizer = adapter.inputs.tokenizer
    messages = [
        {
            "role": "user",
            "content": [{"type": "video"}, {"type": "text", "text": QUESTION}],
        }
    ]
    sft_prompt = render_contact_chat(
        adapter.inputs.processor.apply_chat_template, messages, label=label
    ).prompt
    vllm_prompt = safe_apply_chat_template(
        None,
        tokenizer,
        messages,
        chat_template=adapter.inputs.processor.chat_template,
        add_generation_prompt=True,
        tokenize=True,
        **contact_template_options(enable_thinking=False),
    )
    assert vllm_prompt == tokenizer.encode(sft_prompt, add_special_tokens=False)
    native = VllmContactTool(tokenizer, model)
    (tool_call,) = native.parser.extract_tool_calls(valid, native.request).tool_calls
    assert tool_call.function.name == "submit_contact"
    assert json.loads(tool_call.function.arguments) == label.model_dump()
    compiled = xgr.GrammarCompiler(
        xgr.TokenizerInfo.from_huggingface(tokenizer)
    ).compile_structural_tag(native.params.structural_tag)
    teacher = xgr.GrammarMatcher(compiled, override_stop_tokens=[target_ids[-1]])
    for token_id in target_ids:
        assert teacher.accept_token(token_id), token_id
    assert teacher.is_terminated()

    def accepts(text: str) -> bool:
        matcher = xgr.GrammarMatcher(compiled)
        return all(
            matcher.accept_token(token)
            for token in tokenizer.encode(text, add_special_tokens=False)
        ) and bool(matcher.is_completed())

    assert accepts(valid)
    assert accepts(valid.replace("\nunresolved\n", "\nNEW LABEL\n"))
    assert not accepts(valid.replace("submit_contact", "classify"))
    assert not accepts(valid.replace("<parameter=kind>", "<parameter=other>"))
    assert not accepts(valid.replace("<parameter=kind>\nnull\n</parameter>\n", ""))
    assert not accepts(valid + "\n" + valid)
    assert not accepts('{"status":"unresolved","kind":null,"subtype":null}')


def test_m2_template_uses_the_pinned_thinking_token_boundary(
    adapter_for: Callable[[str], ModelAdapter],
    video: tuple[VideoFrames, ...],
) -> None:
    adapter = adapter_for("M2")
    tokenizer = adapter.inputs.tokenizer
    prompt, target, ids = _encoded_target(
        adapter,
        video,
        ContactLabel(status="no_event"),
        reasoning="No contact is visible.",
    )
    assert prompt.endswith("<think>\n")
    assert tokenizer.encode(prompt, add_special_tokens=False)[-2:] == [248068, 198]
    boundary = ids.index(248069)
    assert ids[boundary : boundary + 3] == [248069, 271, 248058]
    assert ids[-1] == 248046
    assert "</think>\n\n<tool_call>\n" in target
    options = contact_template_options(enable_thinking=True, model="M2")
    assert options == {"enable_thinking": True, "tools": [CONTACT_TOOL]}
    assert _thinking_end_token_id(tokenizer, "M2", options) == 248069


@pytest.mark.parametrize("model", ("M2", "M4"))
def test_qwen3_thinking_uses_only_the_explicit_token_as_grammar_boundary(
    model: str,
    adapter_for: Callable[[str], ModelAdapter],
    video: tuple[VideoFrames, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm")
    from vllm.parser.engine.parser_engine_config import (  # type: ignore[import-not-found]
        ParserState,
    )
    from vllm.parser.qwen3 import (  # type: ignore[import-not-found]
        Qwen3Parser,
        qwen3_config,
    )
    from vllm.reasoning import ReasoningParserManager  # type: ignore[import-not-found]
    from vllm.v1.structured_output import (  # type: ignore[import-not-found]
        StructuredOutputManager,
    )

    adapter = adapter_for(model)
    rationale = "The ball changes direction immediately after touching the surface."
    label = ContactLabel(status="resolved", kind="bounce", subtype="bounce")
    prompt, target, target_ids = _encoded_target(
        adapter, video, label, reasoning=rationale
    )
    assert prompt.endswith("<think>\n")
    reasoning, answer = target.split("</think>", maxsplit=1)
    assert reasoning.strip() == rationale
    assert json.loads(parse_contact_tool(answer)) == label.model_dump()

    options = structured_output_config(True, model=model)
    assert options["backend"] == "xgrammar" and not options["enable_in_reasoning"]
    monkeypatch.setattr(
        ReasoningParserManager,
        "reasoning_parsers",
        ReasoningParserManager.reasoning_parsers.copy(),
    )
    ReasoningParserManager.import_reasoning_parser(options["reasoning_parser_plugin"])
    tokenizer = adapter.inputs.tokenizer
    upstream = qwen3_config(turn_boundary_tokens=Qwen3Parser.TURN_BOUNDARIES)
    manager = StructuredOutputManager.__new__(StructuredOutputManager)
    manager.reasoner_cls = ReasoningParserManager.get_reasoning_parser(
        options["reasoning_parser"]
    )
    manager.tokenizer = tokenizer
    manager.enable_in_reasoning = options["enable_in_reasoning"]
    think, end, tool = (
        tokenizer.convert_tokens_to_ids(t)
        for t in ("<think>", "</think>", "<tool_call>")
    )
    answer_ids = target_ids[target_ids.index(end) + 1 :]
    assert answer_ids[:2] == [271, tool]
    xgr: Any = pytest.importorskip("xgrammar")
    native = VllmContactTool(tokenizer, model, enable_thinking=True)
    assert native.agrees_with_protocol(answer)
    compiled = xgr.GrammarCompiler(
        xgr.TokenizerInfo.from_huggingface(tokenizer)
    ).compile_structural_tag(native.params.structural_tag)
    teacher = xgr.GrammarMatcher(compiled, override_stop_tokens=[answer_ids[-1]])
    assert not teacher.accept_token(tool)
    (single_newline,) = tokenizer.encode("\n", add_special_tokens=False)
    assert not teacher.accept_token(single_newline)
    for token_id in answer_ids:
        assert teacher.accept_token(token_id), token_id
    assert teacher.is_terminated()
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    requests = [
        SimpleNamespace(
            prompt_token_ids=prompt_ids,
            structured_output_request=SimpleNamespace(
                reasoner=None,
                reasoning_parser_kwargs={
                    "chat_template_kwargs": contact_template_options(
                        enable_thinking=True, model=model
                    )
                },
                reasoning_ended=None,
            ),
        )
        for _ in range(2)
    ]
    for request in requests:
        thinking = manager._get_constraint_bounds(request, [tool, think, tool])
        answer = manager._get_constraint_bounds(request, [tool, end, tool])
        assert tuple(thinking) == (4, 4)
        assert tuple(answer) == (2, 2)
    first, second = (request.structured_output_request.reasoner for request in requests)
    assert first is not second
    assert (ParserState.REASONING, "TOOL_START") in upstream.transitions


def test_m1_token_mask_accepts_the_native_call_after_a_left_padded_prompt(
    adapter_for: Callable[[str], ModelAdapter],
    video: tuple[VideoFrames, ...],
) -> None:
    pytest.importorskip("outlines")
    adapter = adapter_for("M1")
    tokenizer = adapter.inputs.tokenizer
    _, target, _ = _encoded_target(adapter, video, ContactLabel(status="no_event"))
    processor = OneVisionContactTool(tokenizer).logits_processor()
    words = tokenizer.encode(QUESTION, add_special_tokens=False)
    batch = [[tokenizer.pad_token_id, *words], [*words, words[-1]]]
    eos = tokenizer.eos_token_id
    longer = target.replace("\nno_event\n", "\na new status with several words\n")
    outputs = [
        tokenizer.encode(text, add_special_tokens=False) for text in (target, longer)
    ]
    for i in range(max(map(len, outputs)) + 1):
        scores = processor(torch.tensor(batch), torch.zeros((2, len(tokenizer))))
        for row, tokens in enumerate(outputs):
            if i < len(tokens):
                token = tokens[i]
                assert torch.isfinite(scores[row, token])
                assert torch.isneginf(scores[row, eos])
            else:
                token = eos
                assert torch.isfinite(scores[row]).nonzero(as_tuple=True)[
                    0
                ].tolist() == [eos]
            batch[row].append(token)
