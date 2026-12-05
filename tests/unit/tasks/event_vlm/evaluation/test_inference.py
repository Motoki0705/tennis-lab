from __future__ import annotations

import json
import sys
from base64 import b64decode
from collections.abc import Callable
from concurrent.futures import Future
from copy import copy
from pathlib import Path
from threading import Event, Lock
from types import ModuleType, SimpleNamespace
from typing import Any, TypeVar, cast

import numpy as np
import pytest
import torch

from src.tasks.event_vlm.evaluation.inference import (
    Completion,
    PreparedPrompt,
    Prompt,
    TransformersBackend,
    VllmBackend,
    _finish_completion,
    _stop_index,
    _stop_sources,
    _thinking_end_token_id,
    _video_chat,
    candidate_seed,
    collate_chats,
    generation_settings,
)
from src.tasks.event_vlm.evaluation.scoring import (
    AnswerFormat,
    GenerationSettings,
    SamplingSettings,
)
from src.tasks.event_vlm.evaluation.tool_generation import (
    OneVisionContactTool,
    VllmContactTool,
)
from src.tasks.event_vlm.evaluation.vllm_video import PresampledVideoLoader
from src.tasks.event_vlm.inputs import InputPlan
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import Chat
from src.tasks.event_vlm.vlm_inputs import (
    EVALUATION_MODEL_SPECS,
    VideoFrames,
    VlmInputs,
)


def _prompt(name: str) -> Prompt:
    return Prompt(
        Chat(
            cast(InputPlan, SimpleNamespace(window=SimpleNamespace(candidate_id=name))),
            "question",
            None,
        ),
        Path("."),
    )


def test_batch_left_pads_tokens_and_keeps_each_views_patches_in_order() -> None:
    short = EncodedChat(
        "short",
        "revision",
        64,
        {
            "input_ids": torch.tensor([[7, 40]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.int64),
            "mm_token_type_ids": torch.tensor([[0, 2]]),
            "video_grid_thw": torch.tensor([[1, 1, 1]]),
            "pixel_values_videos": torch.tensor([[0.25, 0.5]]),
        },
        ChatTokens(2, 0, 1, 1, 0),
    )
    long = EncodedChat(
        "long",
        "revision",
        64,
        {
            "input_ids": torch.tensor([[7, 40, 4, 40]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.int64),
            "mm_token_type_ids": torch.tensor([[0, 2, 0, 2]]),
            "video_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 1]]),
            "pixel_values_videos": torch.tensor([[1.0, 2.0], [2.0, 3.0], [10.0, 11.0]]),
        },
        ChatTokens(4, 0, 2, 2, 0),
    )
    batch = collate_chats([short, long], pad_id=99)
    assert batch["input_ids"].tolist() == [[99, 99, 7, 40], [7, 40, 4, 40]]
    assert batch["attention_mask"].tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]]
    assert batch["mm_token_type_ids"].tolist() == [[0, 0, 0, 2], [0, 2, 0, 2]]
    assert batch["video_grid_thw"].tolist() == [[1, 1, 1], [1, 1, 2], [1, 1, 1]]
    assert batch["pixel_values_videos"].tolist() == [
        [0.25, 0.5],
        [1.0, 2.0],
        [2.0, 3.0],
        [10.0, 11.0],
    ]


def test_video_chat_preserves_pixels_presentation_ticks_and_view_order() -> None:
    chat = Chat(
        cast(InputPlan, SimpleNamespace(views=("cam3", "cam0"))), "A1 question", None
    )
    cam3 = np.array(
        [[[[33, 1, 3], [67, 5, 7]]], [[[8, 13, 72], [7, 11, 55]]]], dtype=np.uint8
    )
    cam0 = cam3[:, :, ::-1].copy()
    messages = _video_chat(
        chat,
        (VideoFrames(cam3, 90_000, (0, 11249)), VideoFrames(cam0, 90_000, (0, 11249))),
    )
    (message,) = messages
    assert message["role"] == "user"
    assert message["content"][-1] == {"type": "text", "text": "A1 question"}
    for item, expected in zip(message["content"][:-1], (cam3, cam0), strict=True):
        prefix, payload = item["video_url"]["url"].split(",", maxsplit=1)
        assert item["type"] == "video_url"
        assert prefix == "data:video/x-numpy;base64"
        frames, metadata = PresampledVideoLoader.load_bytes(
            b64decode(payload), num_frames=-1
        )
        np.testing.assert_array_equal(frames, expected)
        assert metadata["frames_indices"] == [0, 11249]
        assert metadata["fps"] == 90_000
        assert metadata["do_sample_frames"] is False


@pytest.mark.parametrize("model", tuple(EVALUATION_MODEL_SPECS))
def test_greedy_generation_defaults_to_1024_output_tokens(
    model: str, tmp_path: Path
) -> None:
    settings = generation_settings(
        model,
        tmp_path,
        enable_thinking=False,
        max_new_tokens=None,
        max_length=None,
        seed=None,
    )
    assert settings.max_new_tokens == 1024
    assert settings.max_length == 8192
    assert not settings.do_sample


@pytest.mark.parametrize(
    ("model", "max_new_tokens", "max_length"),
    (("M4", 65536, 73728), ("M5", 65536, 69632)),
)
def test_thinking_uses_sampling_from_the_pinned_snapshot(
    model: str, max_new_tokens: int, max_length: int, tmp_path: Path
) -> None:
    def thinking(model: str) -> GenerationSettings:
        return generation_settings(
            model,
            tmp_path,
            enable_thinking=True,
            max_new_tokens=None,
            max_length=None,
            seed=None,
        )

    with pytest.raises(ValueError, match="only for M2, M4 and M5"):
        thinking("M3")
    spec = EVALUATION_MODEL_SPECS[model]
    snapshot = (
        tmp_path
        / ("models--" + spec.repo_id.replace("/", "--"))
        / "snapshots"
        / spec.revision
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="no generation_config.json for thinking"):
        thinking(model)
    (snapshot / "generation_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="must declare sampling"):
        thinking(model)
    sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    (snapshot / "generation_config.json").write_text(
        json.dumps({"do_sample": True, **sampling}), encoding="utf-8"
    )
    settings = thinking(model)
    assert settings.max_new_tokens == max_new_tokens
    assert settings.max_length == max_length
    assert settings.seed == 0
    assert settings.sampling is not None
    assert settings.sampling.model_dump() == sampling
    assert "sampling_source" not in settings.model_dump()


def test_m2_thinking_uses_all_pinned_model_card_sampling_values(tmp_path: Path) -> None:
    spec = EVALUATION_MODEL_SPECS["M2"]
    snapshot = tmp_path / "models--Qwen--Qwen3.5-4B" / "snapshots" / spec.revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    settings = generation_settings(
        "M2",
        tmp_path,
        enable_thinking=True,
        max_new_tokens=None,
        max_length=None,
        seed=None,
    )
    assert settings.seed == 0
    assert (settings.max_new_tokens, settings.max_length) == (65536, 73728)
    assert settings.sampling is not None
    assert settings.sampling.model_dump() == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }
    assert settings.sampling_source == (
        f"https://huggingface.co/{spec.repo_id}/blob/{spec.revision}/README.md"
    )


@pytest.mark.parametrize("model", ("M2", "M5"))
def test_thinking_rejects_a_smaller_generation_budget(
    model: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="requires --max-new-tokens of at least 65536"):
        generation_settings(
            model,
            tmp_path,
            enable_thinking=True,
            max_new_tokens=65535,
            max_length=69632,
            seed=None,
        )


@pytest.mark.parametrize(
    "reasoning", ["reason", "reason quotes </think> and continues"]
)
def test_thinking_split_uses_delimiter_id(reasoning: str) -> None:
    class Tokenizer:
        def batch_decode(
            self,
            ids: list[list[int]],
            *,
            skip_special_tokens: bool,
            clean_up_tokenization_spaces: bool,
        ) -> list[str]:
            assert ids == [[13, 23], [47]]
            assert not skip_special_tokens and not clean_up_tokenization_spaces
            return [reasoning, "\nanswer"]

    raw = f"{reasoning}</think>\nanswer"
    completion = Completion(raw, 30, 20, 5, "stop", stop_token_id=10)
    result = _finish_completion(completion, Tokenizer(), [13, 23, 42, 47], 42)
    assert result.text == raw
    assert result.thinking_end_token_id == 42
    assert (result.thinking_text, result.final_answer, result.thinking_tokens) == (
        reasoning,
        "\nanswer",
        2,
    )


@pytest.mark.parametrize(
    ("marker", "decoded_marker", "explicit_ids", "error"),
    [
        ("</think>", "</think>", {248069}, None),
        (None, "</think>", {248069}, "must declare a thinking delimiter"),
        ("</think>", "<unk>", {248069}, "tokenizer must define"),
        ("</think>", "</think>", set(), "explicit thinking end ID differs"),
        ("</think>", "</think>", {248069, 248070}, "explicit thinking end ID differs"),
    ],
)
def test_m5_resolves_a_single_explicit_thinking_end_id(
    monkeypatch: pytest.MonkeyPatch,
    marker: str | None,
    decoded_marker: str,
    explicit_ids: set[int],
    error: str | None,
) -> None:
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids={"</think>": 248069}.get,
        convert_ids_to_tokens={248069: decoded_marker}.get,
    )
    options = {"enable_thinking": True, "reasoning_effort": "xhigh"}

    def parser_for_tokenizer(
        actual_tokenizer: object, *, chat_template_kwargs: dict[str, Any]
    ) -> SimpleNamespace:
        assert actual_tokenizer is tokenizer and chat_template_kwargs == options
        return SimpleNamespace(
            reasoning_end_str=marker,
            reasoning_end_token_ids=explicit_ids | {248071},
            implicit_reasoning_end_token_ids={248071},
        )

    def get_reasoning_parser(name: str) -> Callable[..., SimpleNamespace]:
        assert name == "qwen4"
        return parser_for_tokenizer

    reasoning = ModuleType("vllm.reasoning")
    monkeypatch.setattr(
        reasoning,
        "ReasoningParserManager",
        SimpleNamespace(get_reasoning_parser=get_reasoning_parser),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, reasoning.__name__, reasoning)
    if error is None:
        assert _thinking_end_token_id(tokenizer, "M5", options) == 248069
    else:
        with pytest.raises(ValueError, match=error):
            _thinking_end_token_id(tokenizer, "M5", options)


@pytest.mark.parametrize(
    ("prompt_tokens", "max_length", "fits"),
    [
        (8192, 73728, True),
        (8193, 73728, False),
        (4096, 69632, True),
        (4151, 69632, False),
    ],
)
def test_vllm_reserves_the_full_generation_budget_after_video_expansion(
    prompt_tokens: int, max_length: int, fits: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = VllmBackend.__new__(VllmBackend)
    engine_input = {"prompt_token_ids": [1] * prompt_tokens}
    backend.model = SimpleNamespace(
        _preprocess_chat_one=lambda *args, **kwargs: engine_input,
        llm_engine=SimpleNamespace(
            vllm_config=SimpleNamespace(
                cache_config=SimpleNamespace(kv_cache_size_tokens=73728)
            )
        ),
    )
    backend.native_qwen4 = max_length == 69632
    backend.model_id = "M5" if backend.native_qwen4 else "M2"
    backend.tool_chat_template = "pinned"
    backend.chat_template_kwargs = {}
    backend.tools = None
    backend.settings = GenerationSettings(
        max_new_tokens=65536,
        max_length=max_length,
        enable_thinking=True,
        do_sample=True,
        seed=0,
        sampling=SamplingSettings(temperature=1.0, top_p=0.95, top_k=20),
    )
    decoded: Future[tuple[list[dict[str, Any]], float]] = Future()
    decoded.set_result(([], 0.0))
    prompt = _prompt("expanded")
    if fits:
        assert backend._render_chat(prompt, decoded).engine_input == engine_input
    else:
        backend.concurrency = backend.decode_workers = 1
        monkeypatch.setattr(backend, "_decode_video", lambda _: ([], 0.0))
        with pytest.raises(
            ValueError,
            match=rf"Candidate expanded requires {prompt_tokens + 65536} context tokens.*--max-length {max_length}",
        ):
            next(backend.generate([prompt]))


@pytest.mark.parametrize("native_qwen4", (False, True), ids=("M4", "M5"))
@pytest.mark.parametrize("ended", (True, False), ids=("delimiter_id", "literal_only"))
@pytest.mark.parametrize("answer_format", ("free", "tool_call"))
def test_vllm_thinking_preserves_the_raw_output_and_uses_the_explicit_boundary_id(
    ended: bool,
    answer_format: AnswerFormat,
    native_qwen4: bool,
) -> None:
    reasoning = "Spelling: </think>"
    answer = "<tool_call>" if answer_format == "tool_call" else "{}"
    tokens = [13, 23, 42, 47] if ended else [13, 23]
    text = f"{reasoning}</think>{answer}" if ended else reasoning

    class Tokenizer:
        def decode(self, ids: list[int], **kwargs: bool) -> str:
            if native_qwen4:
                assert not kwargs
                return {(13, 23): reasoning, (47,): answer, tuple(tokens): text}[
                    tuple(ids)
                ]
            assert ids == tokens
            assert kwargs == {
                "skip_special_tokens": False,
                "clean_up_tokenization_spaces": False,
            }
            return text

        def batch_decode(
            self,
            ids: list[list[int]],
            *,
            skip_special_tokens: bool,
            clean_up_tokenization_spaces: bool,
        ) -> list[str]:
            assert not native_qwen4
            assert ids == [[13, 23], [47]]
            assert not skip_special_tokens and not clean_up_tokenization_spaces
            return [reasoning, answer]

    parsed: list[str] = []

    def agrees_with_protocol(call: str) -> bool:
        parsed.append(call)
        return True

    backend = VllmBackend.__new__(VllmBackend)
    backend.native_qwen4 = native_qwen4
    backend.tokenizer = Tokenizer()
    backend.thinking_end_id = 42
    backend.eos_ids = [99]
    backend.contact_tool = (
        cast(
            VllmContactTool, SimpleNamespace(agrees_with_protocol=agrees_with_protocol)
        )
        if answer_format == "tool_call"
        else None
    )
    backend.adapter = ModelAdapter(
        cast(VlmInputs, SimpleNamespace(video_token_id=10, image_token_id=11))
    )
    backend.settings = GenerationSettings(
        answer_format=answer_format,
        do_sample=True,
        enable_thinking=True,
        seed=0,
        sampling=SamplingSettings(temperature=1.0, top_p=0.95, top_k=20),
    )
    result = backend._completion(
        SimpleNamespace(
            prompt_token_ids=[10, 20],
            outputs=[
                SimpleNamespace(token_ids=tokens, finish_reason="length", text="unused")
            ],
        )
    )
    assert result.text == text
    assert result.thinking_text == reasoning
    assert result.thinking_tokens == 2
    assert result.thinking_end_token_id == (42 if ended else None)
    assert result.final_answer == (answer if ended else None)
    assert parsed == ([answer] if ended and answer_format == "tool_call" else [])


def test_transformers_stops_at_the_chat_delimiter_missing_from_model_eos(
    tmp_path: Path,
) -> None:
    class Tokenizer:
        eos_token_id = 248044

        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert text == "<|im_end|>"
            assert not add_special_tokens
            return [248046]

        def convert_ids_to_tokens(self, token_id: int) -> str:
            assert token_id == 248046
            return "<|im_end|>"

    class Processor:
        def apply_chat_template(
            self, messages: list[dict[str, str]], **kwargs: bool
        ) -> str:
            assert not kwargs["add_generation_prompt"]
            return messages[-1]["content"] + "<|im_end|>\n"

    inputs = VlmInputs.__new__(VlmInputs)
    inputs.processor = Processor()
    inputs.tokenizer = Tokenizer()
    (tmp_path / "generation_config.json").write_text(
        '{"eos_token_id":248044}', encoding="utf-8"
    )
    sources = _stop_sources(tmp_path, ModelAdapter(inputs))
    assert sources == {
        "generation_config": (248044,),
        "tokenizer_eos": (248044,),
        "chat_template_turn_end": (248046,),
    }
    eos_ids = tuple({token for ids in sources.values() for token in ids})
    assert _stop_index([51, 52, 248046, 248046, 248044], eos_ids) == 2


@pytest.mark.parametrize("answer_format", ("free", "tool_call"))
def test_transformers_prepares_the_next_batch_while_generating_in_order(
    monkeypatch: pytest.MonkeyPatch, answer_format: AnswerFormat
) -> None:
    generating = Event()
    next_inputs_encoded = Event()
    tokens = {"first": [7], "second": [8, 9], "third": [12]}
    batches: list[list[list[int]]] = []
    use_contact_tool = answer_format == "tool_call"
    processors = [object(), object()]
    remaining_processors = iter(processors)

    def encode(
        chat: Chat, _videos: object, *, max_length: int, contact_tool: bool
    ) -> EncodedChat:
        assert contact_tool == use_contact_tool
        name = chat.plan.window.candidate_id
        ids = tokens[name]
        if name == "third":
            assert generating.wait(2), "The first batch must be in generation"
            next_inputs_encoded.set()
        return EncodedChat(
            name,
            "revision",
            max_length,
            {"input_ids": torch.tensor([ids])},
            ChatTokens(len(ids), 0, 1, len(ids) - 1, 0),
        )

    def generate(
        input_ids: torch.Tensor, *, generation_config: object, **kwargs: object
    ) -> torch.Tensor:
        expected = (
            {"logits_processor": [processors[len(batches)]]} if use_contact_tool else {}
        )
        assert kwargs == expected
        batches.append(input_ids.tolist())
        if len(batches) == 1:
            generating.set()
            assert next_inputs_encoded.wait(2), (
                "The next batch must prepare during generation"
            )
        return torch.cat(
            [input_ids, input_ids[:, -1:] + 10, torch.full_like(input_ids[:, -1:], 42)],
            dim=1,
        )

    def decode(
        ids: list[list[int]],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> list[str]:
        assert skip_special_tokens == (not use_contact_tool)
        assert not clean_up_tokenization_spaces
        return [str(row[0]) for row in ids]

    backend = TransformersBackend.__new__(TransformersBackend)
    backend.batch_size = 2
    backend.settings = GenerationSettings(answer_format=answer_format)
    backend.pad_id = 99
    backend.eos_ids = (42,)
    backend.config = None
    backend.contact_tool = (
        cast(
            OneVisionContactTool,
            SimpleNamespace(logits_processor=lambda: next(remaining_processors)),
        )
        if use_contact_tool
        else None
    )
    backend._processor_lock = Lock()
    backend.adapter = cast(
        ModelAdapter,
        SimpleNamespace(
            encode_payloads=encode,
            inputs=SimpleNamespace(
                context_length=8192,
                processor=SimpleNamespace(batch_decode=decode),
            ),
        ),
    )
    backend.model = SimpleNamespace(generate=generate)
    monkeypatch.setattr(
        "src.tasks.event_vlm.evaluation.inference.video_payloads", lambda *_: ()
    )
    monkeypatch.setattr(torch.Tensor, "to", lambda tensor, _device: tensor)
    results = list(backend.generate(_prompt(name) for name in tokens))
    assert batches == [[[99, 7], [8, 9]], [[12]]]
    assert [
        (r.prompt.candidate_id, r.completion.text, r.batch_size) for r in results
    ] == [
        ("first", "17", 2),
        ("second", "19", 2),
        ("third", "22", 1),
    ]
    assert [r.completion.stop_token_id for r in results] == [42, 42, 42]


@pytest.mark.parametrize(
    ("model", "cache_tokens"),
    [("M2", 65536), ("M2", 65535), ("M5", 65536), ("M5", 65535), ("M4", 65535)],
    ids=[
        "m2-exact",
        "m2-one-short",
        "qwen4-exact",
        "qwen4-one-short",
        "qwen3-continuous-batching",
    ],
)
def test_continuous_batch_refills_finished_slot_and_keeps_candidate_seeds(
    monkeypatch: pytest.MonkeyPatch, model: str, cache_tokens: int
) -> None:
    T = TypeVar("T")
    check_capacity = model in ("M2", "M5")

    class ImmediateExecutor:
        def __init__(self, max_workers: int):
            pass

        def __enter__(self) -> ImmediateExecutor:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def submit(self, function: Callable[..., T], *args: Any) -> Future[T]:
            future: Future[T] = Future()
            future.set_result(function(*args))
            return future

    class Params:
        seed: int | None = None

        def clone(self) -> Params:
            return copy(self)

    class Engine:
        def __init__(self) -> None:
            self.active: dict[str, int | None] = {}
            self.vllm_config = SimpleNamespace(
                cache_config=SimpleNamespace(
                    kv_cache_size_tokens=cache_tokens,
                    num_gpu_blocks=128,
                    block_size=1024,
                )
            )

        def add_request(self, request_id: str, prompt: str, params: Params) -> None:
            assert not check_capacity or cache_tokens == 65536
            assert request_id == prompt
            assert len(self.active) < 2
            self.active[request_id] = params.seed

        def step(self) -> list[SimpleNamespace]:
            request = next(
                name for name in ("fast", "refill", "slow") if name in self.active
            )
            seed = self.active.pop(request)
            return [SimpleNamespace(request_id=request, finished=True, seed=seed)]

    def execute(order: list[str]) -> list[tuple[str, int | None, str]]:
        backend = VllmBackend.__new__(VllmBackend)
        backend.model = SimpleNamespace(llm_engine=Engine())
        backend.model_id = model
        backend.native_qwen4 = model == "M5"
        backend.config = Params()
        backend.settings = GenerationSettings(
            max_new_tokens=16384,
            max_length=32768,
            enable_thinking=True,
            do_sample=True,
            seed=7,
            sampling=SamplingSettings(temperature=1, top_p=0.95, top_k=20),
        )
        backend.concurrency = backend.decode_workers = 2
        if check_capacity:
            assert backend.kv_cache_budget == {
                "capacity_tokens": cache_tokens,
                "required_tokens": 65536,
            }
        else:
            assert backend.kv_cache_budget is None
        monkeypatch.setattr(backend, "_decode_video", lambda _prompt: ([], 0.0))
        monkeypatch.setattr(
            backend,
            "_render_chat",
            lambda prompt, _future: PreparedPrompt(prompt, prompt.candidate_id, 0),
        )
        monkeypatch.setattr(
            backend,
            "_completion",
            lambda output: Completion(str(output.seed), 30, 20, 5, "stop"),
        )
        prompts = [_prompt(name) for name in order]
        return [
            (item.prompt.candidate_id, item.request_seed, item.completion.text)
            for item in backend.generate(prompts)
        ]

    monkeypatch.setattr(
        "src.tasks.event_vlm.evaluation.inference.ThreadPoolExecutor", ImmediateExecutor
    )
    if check_capacity and cache_tokens == 65535:
        with pytest.raises(ValueError, match="65535 tokens, requires 65536"):
            execute(["slow", "fast", "refill"])
        return
    direct = execute(["slow", "fast", "refill"])
    assert [name for name, _, _ in direct] == ["fast", "refill", "slow"]
    assert sorted(direct) == sorted(execute(["fast", "refill", "slow"]))
    assert {name: seed for name, seed, _ in direct} == {
        "slow": 8178424296256887571,
        "fast": 7118926864839737273,
        "refill": 6916015761836382881,
    }
    assert candidate_seed(8, "fast") != candidate_seed(7, "fast")
