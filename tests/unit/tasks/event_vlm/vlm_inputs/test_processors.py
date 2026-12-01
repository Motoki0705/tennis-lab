from types import SimpleNamespace

import pytest
import torch

from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS, VlmInputs


@pytest.fixture
def inputs() -> VlmInputs:
    vocab = {
        "<|image_pad|>": 7,
        "<|video_pad|>": 13,
        "<|startoftext|>": 50,
        "<|im_end|>": 51,
        "<|endoftext|>": 52,
        "<|im_start|>": 53,
        "<tool_call>": 54,
    }
    tokenizer = SimpleNamespace(
        encode=lambda text, **options: (
            [102, 103] if text == "Serve." else [vocab[text]]
        ),
        all_special_ids=[50],
        added_tokens_decoder={
            54: SimpleNamespace(content="<tool_call>", special=False)
        },
        convert_tokens_to_ids=vocab.get,
        eos_token_id=51,
    )
    processor = SimpleNamespace(
        tokenizer=tokenizer,
        image_processor=SimpleNamespace(merge_size=2),
        video_processor=SimpleNamespace(merge_size=3),
    )
    return VlmInputs(
        MODEL_SPECS["M1"],
        processor,
        {
            "image_token_id": 7,
            "video_token_id": 13,
            "text_config": {"eos_token_id": 52, "max_position_embeddings": 32},
        },
    )


def test_counts_embeddings_and_excludes_wrappers(inputs: VlmInputs) -> None:
    batch = {
        "input_ids": torch.tensor([[9, 7, 7, 8, 13, 13, 13, 13, 11]]),
        "image_grid_thw": torch.tensor([[1, 2, 4]]),
        "video_grid_thw": torch.tensor([[2, 3, 6]]),
    }
    counts = inputs.count_tokens(batch)
    assert (counts.total_tokens, counts.visual_tokens) == (9, 6)
    assert (counts.image_tokens, counts.video_tokens) == (2, 4)

    batch["input_ids"][0, 2] = 9
    with pytest.raises(
        ValueError, match="image placeholder count 1 disagrees with grid 2"
    ):
        inputs.count_tokens(batch)


def test_cpt_uses_checkpoint_eos_and_rejects_embedded_control_tokens(
    inputs: VlmInputs,
) -> None:
    assert inputs.encode_document("Serve.") == [102, 103, 52]
    with pytest.raises(ValueError, match="reserved control token"):
        inputs.encode_document("<|im_end|>")


@pytest.mark.parametrize(
    "text",
    [
        "<|im_start|>",
        "<tool_call>",
        "<|startoftext|>",
        "<|endoftext|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ],
    ids=[
        "turn-template",
        "added-token",
        "special-id",
        "document-eos",
        "image-slot",
        "video-slot",
    ],
)
def test_cpt_rejects_controls_outside_special_ids(inputs: VlmInputs, text: str) -> None:
    with pytest.raises(ValueError, match="reserved control token"):
        inputs.encode_document(text)
