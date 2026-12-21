"""Run with the pinned 5.27.1 overlay. No checkpoint or CUDA required."""

from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.features.prefill import (
    differences,
    full_forward,
    overlap,
    prefill,
    selections,
)


def tiny_qwen() -> Any:
    tf = pytest.importorskip("transformers", minversion="5.27.1")
    config = tf.Qwen4MoeConfig(
        video_token_id=3,
        image_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
        text_config=dict(
            vocab_size=64,
            eos_token_id=2,
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            indexer_head_dim=16,
            indexer_budget=16,
            indexer_n_heads=4,
            hc_lowrank=8,
            ple_layer_ids=[2],
            heads_per_ngram=2,
            ngram_vocab_size_base=67,
            split_ngram_parts=1,
            rope_parameters=dict(
                rope_type="default", rope_theta=10000000.0, mrope_section=[3, 3, 2]
            ),
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=48,
            num_heads=4,
            out_hidden_size=32,
            patch_size=2,
            num_position_embeddings=64,
        ),
        attn_implementation="sdpa",
        experts_implementation="eager",
    )
    model = tf.Qwen4MoeModel(config).eval().requires_grad_(False)
    # PLE conv defaults to zero. Exercise its cached dilated history too.
    model.language_model.layers[1].ple.conv1d.weight.normal_(std=0.05)
    return model


@pytest.mark.parametrize("tied", [False, True])
def test_mixed_prefill_matches_whole_video(tied: bool) -> None:
    model = tiny_qwen()
    if tied:
        model.language_model.layers[3].self_attn.indexer.index_qk_proj.weight.zero_()
    # 4 x (5 x 6) video tokens. Two LM boundaries pass through video grids.
    ids = torch.tensor([[9, 17, 2] + [14, 15, 5, *([3] * 30), 6] * 4 + [10, 11]])
    batch = dict(
        input_ids=ids,
        mm_token_type_ids=(ids == 3).long() * 2,
        attention_mask=torch.ones_like(ids),
        video_grid_thw=torch.tensor([[4, 10, 12]]),
        pixel_values_videos=torch.randn(480, 24),
    )
    with selections(model) as ref:
        full = full_forward(model, batch)
    with selections(model) as trace:
        split = prefill(model, batch, 64)
    agreement = overlap(ref[3], trace[3])
    print(differences(full, split), agreement)
    assert full.shape == (1, 141, 32)
    assert len(trace[3]) == 3
    assert (trace[3][1] < 64).logical_and(trace[3][1] >= 0).any()
    torch.testing.assert_close(split, full, atol=2e-6, rtol=2e-5)
    assert agreement == 1.0
    with pytest.raises(ValueError, match="Align"):
        prefill(model, batch, 68)
