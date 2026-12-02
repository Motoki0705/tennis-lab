import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from src.tasks.event_vlm.sft import V4_VERSION
from src.tasks.event_vlm.sft.adapters import (
    ModelAdapter,
    SequenceTooLong,
    pack_chats,
    video_payloads,
)
from src.tasks.event_vlm.sft.chat import Example, prepare_chat
from src.tasks.event_vlm.sft.release import FrozenInputs, _examples
from src.tasks.event_vlm.teacher.planning import PILOT_SHARED
from src.tasks.event_vlm.vlm_inputs import (
    MODEL_SPECS,
    VideoFrames,
    VlmInputs,
    load_inputs,
)
from src.utils.video.reader import RandomAccessVideoReader

pytestmark = pytest.mark.local_data

CONTROL_TOKENS = {
    "M1": (("<|im_start|>", 248045), ("<captioning>", 248083)),
    "M2": (("<think>", 248068), ("<tool_call>", 248058)),
    "M3": (("<|im_start|>", 124899), ("<function=", 125021)),
    "M4": (("<think>", 248068), ("<tool_call>", 248058)),
}


@pytest.fixture(scope="module")
def sft_example() -> Example:
    root = Path("data/event_vlm")
    sources = FrozenInputs.load(root, root)
    teachers, cases, _ = sources.teachers()
    _, candidates, windows = sources.v4("train")
    return next(
        example
        for example in _examples(candidates, windows, teachers, cases)
        if example.teacher is not None and example.label.status == "no_event"
    )


@pytest.fixture(scope="module", params=tuple(MODEL_SPECS))
def pinned_inputs(request: pytest.FixtureRequest) -> tuple[str, VlmInputs]:
    if not os.environ.get("TENNIS_VLM_HUB_CACHE"):
        pytest.skip("Set TENNIS_VLM_HUB_CACHE to the pinned processor cache")
    model = request.param
    cache_dir = Path(os.environ["TENNIS_VLM_HUB_CACHE"])
    return model, load_inputs(model, cache_dir=cache_dir)


@pytest.fixture(scope="module")
def real_video() -> VideoFrames:
    path = Path(
        "data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4/"
        "videos/video_000/clips/clip_000/media/cam0.mp4"
    )
    frames = []
    with RandomAccessVideoReader(path) as reader:
        for index in (102, 117, 132, 147):
            bgr = cv2.resize(
                reader.read(index), (384, 216), interpolation=cv2.INTER_AREA
            )
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return VideoFrames(np.stack(frames), 60000 / 1001, (0, 15, 30, 45))


def test_final_assistant_loss_and_document_boundaries(
    pinned_inputs: tuple[str, VlmInputs], request: pytest.FixtureRequest
) -> None:
    model, inputs = pinned_inputs
    video = request.getfixturevalue("real_video")
    assistant = '{"reason":"打球の直前にトスがある。","kind":"shot"}'
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Give evidence for the tennis event."},
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": 'Is it a "shot"? 打球の直前にトスがある。'},
            ],
        },
    ]
    prompt = inputs.encode_chat(messages, videos=[video])
    sft = inputs.encode_chat(messages, videos=[video], assistant_text=assistant)
    prompt_ids = prompt["input_ids"][0]
    ids, labels = sft["input_ids"][0], sft["labels"][0]
    assert inputs.count_tokens(sft).visual_tokens > 0
    assert torch.equal(ids[: len(prompt_ids)], prompt_ids)
    assert torch.all(labels[: len(prompt_ids)] == -100)
    supervised = labels != -100
    assert torch.equal(ids[supervised], labels[supervised])
    supervised_ids = labels[supervised].tolist()
    chat_eos = inputs.tokenizer.eos_token_id
    assert supervised_ids[-1] == chat_eos and supervised_ids.count(chat_eos) == 1
    assert inputs.tokenizer.decode(labels[supervised][:-1]) == assistant

    # Text-only processor path and raw document EOS are distinct contracts.
    text = inputs.encode_chat([{"role": "user", "content": "Where is the baseline?"}])
    assert inputs.count_tokens(text).visual_tokens == 0
    documents = ["A serve starts the point.", "ボールがラインに触れた。"]
    encoded = [inputs.encode_document(document) for document in documents]
    document_eos = 124900 if model == "M3" else 248044
    for document, tokens in zip(documents, encoded, strict=True):
        assert tokens.count(document_eos) == 1 and tokens[-1] == document_eos
        assert inputs.tokenizer.decode(tokens[:-1]) == document


def test_rejects_control_tokens_in_documents_and_answers(
    pinned_inputs: tuple[str, VlmInputs], request: pytest.FixtureRequest
) -> None:
    model, inputs = pinned_inputs
    video = request.getfixturevalue("real_video")
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": "Classify the event."},
            ],
        }
    ]
    for token, token_id in CONTROL_TOKENS[model]:
        document = f"The clip contains {token} in the evidence."
        answer = json.dumps({"kind": "shot", "reason": document})
        assert token_id not in inputs.tokenizer.all_special_ids
        assert token_id in inputs.tokenizer.encode(document, add_special_tokens=False)
        assert token_id in inputs.tokenizer.encode(answer, add_special_tokens=False)
        with pytest.raises(
            ValueError, match=rf"CPT document.*control token IDs \[{token_id}\]"
        ):
            inputs.encode_document(document)
        with pytest.raises(
            ValueError, match=rf"Assistant answer.*control token IDs \[{token_id}\]"
        ):
            inputs.encode_chat(messages, videos=[video], assistant_text=answer)


def test_sft_a1_and_a2_real_processor_preserve_loss_and_packing_boundaries(
    pinned_inputs: tuple[str, VlmInputs], request: pytest.FixtureRequest
) -> None:
    _, inputs = pinned_inputs
    example: Example = request.getfixturevalue("sft_example")
    teacher = example.teacher
    assert teacher is not None
    adapter = ModelAdapter(inputs)
    a1 = prepare_chat(example, "a1", for_training=True)
    a2 = prepare_chat(example, "a2", for_training=True)
    assert a2.assistant_text is not None
    answer = json.loads(a2.assistant_text)
    assert answer["rationale"] == teacher.rationale
    assert answer["evidence"] == list(teacher.evidence)
    settings = PILOT_SHARED.model_copy(update={"sample_fps": (4, 1)})
    with pytest.raises(ValueError, match="shared VLM input hash"):
        prepare_chat(example, "a2", for_training=True, settings=settings)

    videos = video_payloads(a1, Path("data/event_vlm") / V4_VERSION)
    encoded = [adapter.encode_payloads(chat, videos) for chat in (a1, a2)]
    for chat, item in zip((a1, a2), encoded, strict=True):
        prefix = inputs.encode_chat(chat.messages(), videos=videos)["input_ids"][0]
        assert torch.equal(item.batch["input_ids"][0, : len(prefix)], prefix)
        labels = item.batch["labels"][0]
        assert torch.all(labels[: len(prefix)] == -100)
        supervised = labels[labels != -100].tolist()
        assert supervised[-1] == inputs.tokenizer.eos_token_id
        assert inputs.tokenizer.decode(supervised[:-1]) == chat.assistant_text
        assert item.tokens.image + item.tokens.video > 0
        assert item.tokens.output == len(supervised)
    with pytest.raises(SequenceTooLong, match="requires"):
        adapter.encode_payloads(a1, videos, max_length=encoded[0].length - 1)

    limit = encoded[0].length + encoded[1].length
    (pack,) = list(pack_chats(encoded, max_length=limit))
    assert pack.boundaries == (0, encoded[0].length, limit)
    assert torch.equal(pack.labels[: encoded[0].length], encoded[0].batch["labels"][0])
    assert torch.equal(pack.labels[encoded[0].length :], encoded[1].batch["labels"][0])
