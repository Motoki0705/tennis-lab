"""Run with the pinned 5.27.1 overlay. No checkpoint or CUDA required."""

import json
from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.features.diagnostics import diagnose, measure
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


def tiny_video() -> dict[str, torch.Tensor]:
    # 4 x (5 x 6) video tokens. Two LM boundaries pass through video grids.
    ids = torch.tensor([[9, 17, 2] + [14, 15, 5, *([3] * 30), 6] * 4 + [10, 11]])
    return dict(
        input_ids=ids,
        mm_token_type_ids=(ids == 3).long() * 2,
        attention_mask=torch.ones_like(ids),
        video_grid_thw=torch.tensor([[4, 10, 12]]),
        pixel_values_videos=torch.randn(480, 24),
    )


@pytest.mark.parametrize("tied", [False, True])
def test_mixed_prefill_matches_whole_video(tied: bool) -> None:
    model = tiny_qwen()
    if tied:
        model.language_model.layers[3].self_attn.indexer.index_qk_proj.weight.zero_()
    batch = tiny_video()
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


def test_s1diag_cpu() -> None:
    model, batch = tiny_qwen(), tiny_video()
    original = full_forward(model, batch)
    report = diagnose(model, batch, 64)
    json.dumps(report, allow_nan=False)
    runs, results = report["runs"], report["comparisons"]
    split = results["split_64"]
    assert split["positions_equal"] and split["ple_ids_equal"]
    assert split["all_tokens"]["max_abs"] < 2e-6
    assert [row["kind"] for row in split["layers"]] == ["GDN"] * 3 + ["QSA"]
    for row in [*split["layers"], split["all_tokens"]]:
        assert len(row["cosine_by_token"]) == len(row["max_abs_by_token"]) == 141
        assert len(row["mean_cosine_64"]) == 3
        assert row["first_chunk"]["max_abs"] < 2e-6
    assert results["isolated"]["layers"][1]["ple"]["max_abs"] < 2e-6
    assert results["isolated"]["layers"][3]["attention"]["max_abs"] < 2e-6
    assert results["same_embeddings"]["embeddings"]["changed_tokens"] == 0
    assert results["repeat"]["all_tokens"]["changed_tokens"] == 0
    assert results["one_ulp"]["embeddings"]["changed_tokens"] == 141
    assert results["fixed_qsa"]["qsa_recall"] == {"3": 1.0}
    assert all(
        results[f"split_{n}"]["all_tokens"]["max_abs"] < 2e-6 for n in (128, 256)
    )
    assert runs["packed_base"]["packed_sdpa"]["backend"] == "MATH"
    assert runs["packed_flash"]["packed_sdpa"]["backend"] == "FLASH_ATTENTION"
    assert results["packed_flash"]["reference"] == "packed_base"
    assert results["packed_flash"]["all_tokens"]["max_abs"] < 2e-6
    assert not report["different_conv"]
    assert results["torch_split"]["reference"] == "torch_full"
    assert results["torch_split"]["all_tokens"]["max_abs"] < 2e-6
    conv = runs["split_64"]["convolutions"]
    assert len(conv) == 12
    assert all(c["implementation"] == "torch" for c in conv)
    assert all(c["prefix_matches"] is True for c in conv if c["start"])
    assert [
        (c["start"], c["prefix"], c["dilation"]) for c in conv if c["kind"] == "PLE"
    ] == [(0, 0, 3), (64, 9, 3), (128, 9, 3)]
    torch.testing.assert_close(full_forward(model, batch), original, rtol=0, atol=0)


def test_force_qsa_restores_absolute_indices_and_tail() -> None:
    model, batch = tiny_qwen(), tiny_video()
    full = measure(model, batch)
    indexer = model.language_model.layers[3].self_attn.indexer
    # Delete both complete groups and the partial group before the replay hook.
    with indexer.register_forward_hook(
        lambda m, a, result: torch.full_like(result, -1)
    ):
        corrupt = measure(model, batch, 64)
        fixed = measure(model, batch, 64, fixed_qsa=full, force_reference=True)
    assert not torch.allclose(corrupt.final, full.final)
    assert torch.equal(fixed.indices[3], full.indices[3])
    assert all(c["forced"] for c in fixed.run["convolutions"])
    torch.testing.assert_close(fixed.final, full.final, atol=2e-6, rtol=2e-5)


def test_isolated_trace_localizes_missing_gdn_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, batch = tiny_qwen(), tiny_video()
    from transformers import StaticCache

    update = StaticCache.update_conv_state

    def drop_prefix(
        cache: Any, x: torch.Tensor, layer_idx: int, **kwargs: Any
    ) -> torch.Tensor:
        values = update(cache, x, layer_idx, **kwargs)
        if layer_idx == 2 and values.size(-1) > x.size(-1):
            values[..., : -x.size(-1)] = 0
        return values

    monkeypatch.setattr(StaticCache, "update_conv_state", drop_prefix)
    report = diagnose(model, batch, 64)
    calls = report["runs"]["split_64"]["convolutions"]
    assert [
        (c["layer"], c["start"]) for c in calls if c["prefix_matches"] is False
    ] == [
        (2, 64),
        (2, 128),
    ]
    layers = report["comparisons"]["isolated"]["layers"]
    local = layers[2]["attention"]
    assert local["first_chunk"]["max_abs"] < 2e-6
    assert min(local["max_abs_64"][1:]) > 1e-4
    # Replaying each layer's reference input keeps the following QSA unaffected.
    assert layers[3]["max_abs"] < 2e-6
