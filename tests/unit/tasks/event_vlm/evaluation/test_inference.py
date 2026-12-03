import torch

from src.tasks.event_vlm.evaluation.inference import collate_chats
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat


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
