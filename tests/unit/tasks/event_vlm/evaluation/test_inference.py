from __future__ import annotations

import json
from base64 import b64decode
from collections.abc import Callable
from concurrent.futures import Future
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar, cast

import numpy as np
import pytest
import torch

from src.tasks.event_vlm.evaluation.inference import (
    Completion,
    PreparedPrompt,
    Prompt,
    VllmBackend,
    _finish_completion,
    _stop_index,
    _stop_sources,
    _video_chat,
    candidate_seed,
    collate_chats,
    generation_settings,
)
from src.tasks.event_vlm.evaluation.scoring import GenerationSettings, SamplingSettings
from src.tasks.event_vlm.evaluation.vllm_video import PresampledVideoLoader
from src.tasks.event_vlm.inputs import InputPlan
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat, ModelAdapter
from src.tasks.event_vlm.sft.chat import Chat
from src.tasks.event_vlm.vlm_inputs import (
    EVALUATION_MODEL_SPECS,
    VideoFrames,
    VlmInputs,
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
    (("M4", 16384, 32768), ("M5", 65536, 69632)),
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

    with pytest.raises(ValueError, match="only for M4"):
        thinking("M2")
    spec = EVALUATION_MODEL_SPECS[model]
    snapshot = (
        tmp_path
        / ("models--" + spec.repo_id.replace("/", "--"))
        / "snapshots"
        / spec.revision
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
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


def test_thinking_split_uses_delimiter_id_when_standard_decode_hides_it() -> None:
    class Tokenizer:
        def batch_decode(
            self,
            ids: list[list[int]],
            *,
            skip_special_tokens: bool,
            clean_up_tokenization_spaces: bool,
        ) -> list[str]:
            assert ids == [[13, 23], [47]]
            assert skip_special_tokens and not clean_up_tokenization_spaces
            return ["reason", "\nanswer"]

    completion = Completion("reason\nanswer", 30, 20, 5, "stop", stop_token_id=10)
    result = _finish_completion(completion, Tokenizer(), [13, 23, 42, 47], 42)
    assert result.text == "reason\nanswer"
    assert (result.thinking_text, result.final_answer, result.thinking_tokens) == (
        "reason",
        "\nanswer",
        2,
    )


def test_tool_answer_uses_the_explicit_boundary_id_and_keeps_call_tokens() -> None:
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
            return ["Spelling: </think>", "<tool_call>"]

    result = _finish_completion(
        Completion("Spelling: </think></think><tool_call>", 30, 20, 4, "length"),
        Tokenizer(),
        [13, 23, 42, 47],
        42,
        preserve_control_tokens=True,
    )
    assert result.thinking_text == "Spelling: </think>"
    assert result.final_answer == "<tool_call>"
    assert result.thinking_tokens == 2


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


def test_continuous_batch_refills_finished_slot_and_keeps_candidate_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    T = TypeVar("T")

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

        def add_request(self, request_id: str, prompt: str, params: Params) -> None:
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
        prompts = [
            Prompt(
                Chat(
                    cast(
                        InputPlan,
                        SimpleNamespace(window=SimpleNamespace(candidate_id=name)),
                    ),
                    "question",
                    None,
                ),
                Path("."),
            )
            for name in order
        ]
        return [
            (item.prompt.candidate_id, item.request_seed, item.completion.text)
            for item in backend.generate(prompts)
        ]

    monkeypatch.setattr(
        "src.tasks.event_vlm.evaluation.inference.ThreadPoolExecutor", ImmediateExecutor
    )
    direct = execute(["slow", "fast", "refill"])
    assert [name for name, _, _ in direct] == ["fast", "refill", "slow"]
    assert sorted(direct) == sorted(execute(["fast", "refill", "slow"]))
    assert {name: seed for name, seed, _ in direct} == {
        "slow": 8178424296256887571,
        "fast": 7118926864839737273,
        "refill": 6916015761836382881,
    }
    assert candidate_seed(8, "fast") != candidate_seed(7, "fast")
