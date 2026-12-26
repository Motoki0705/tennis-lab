"""E004 CPU sanity checks using the same 5.27.1 implementation as the GPU job."""

from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.features import qwen3, weight_check
from src.tasks.mono_scene_fm.features.backbones import backbone
from src.tasks.mono_scene_fm.features.inputs import (
    VideoInputs,
    processor_from_cache,
    token_info,
)
from src.tasks.mono_scene_fm.features.prefill import full_forward, prefill
from src.tasks.mono_scene_fm.features.smoke import attention, lm_controls
from src.utils.paths import PROJECT_ROOT


def tiny_model() -> Any:
    tf = pytest.importorskip("transformers", minversion="5.27.1")
    config = tf.Qwen3_5Config(
        video_token_id=3,
        image_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
        text_config=dict(
            vocab_size=64,
            eos_token_id=2,
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            rope_parameters=dict(
                rope_type="default",
                rope_theta=10000000.0,
                partial_rotary_factor=1.0,
                mrope_section=[3, 3, 2],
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
    )
    return tf.Qwen3_5Model(config).eval().requires_grad_(False)


def video(n: int) -> dict[str, torch.Tensor]:
    ids = torch.tensor(
        [
            [9, 17, 2]
            + [14, 15, 5, *([3] * 30), 6] * n
            + [10, 11]
            + [13] * (20 if n == 60 else 0)
        ]
    )
    return dict(
        input_ids=ids,
        mm_token_type_ids=(ids == 3).long() * 2,
        attention_mask=torch.ones_like(ids),
        video_grid_thw=torch.tensor([[n, 10, 12]]),
        pixel_values_videos=torch.randn(n * 120, 24),
    )


def test_dense_prefill_with_long_prefix() -> None:
    model = tiny_model()
    batch = video(60)
    with attention() as calls:
        actual = prefill(model, batch, 1024)
    assert calls == {"cpu": 60 + 3}  # 60 ViT segments, three dense LM calls
    assert actual.shape == (1, 2065, 32)
    torch.testing.assert_close(actual, full_forward(model, batch), rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="Align"):
        prefill(model, batch, 1023)


def test_dense_replay_and_perturbation() -> None:
    result = lm_controls(tiny_model(), video(4), 64)
    assert result["positions_equal"]
    for name in ("split", "isolated"):
        assert result[name]["all_tokens"]["max_abs"] < 2e-6
        assert len(result[name]["layers"]) == 4
    assert result["one_ulp"]["all_tokens"]["changed_tokens"] > 0


@pytest.mark.local_data
def test_qwen35_matches_qwen4_video() -> None:
    import os

    pytest.importorskip("transformers", minversion="5.27.1")
    source = VideoInputs(PROJECT_ROOT / "data")
    row = next(
        r for r in source.rows if r["clip"] == "clip_057" and r["camera"] == "cam0"
    )
    rgb = source.decode(row, source.read(row))[:7]
    q4 = processor_from_cache(Path(os.environ["HF_HUB_CACHE"]))
    q35 = qwen3.processor(
        backbone("q35"),
        Path(os.environ.get("QWEN35_CACHE", Path.home() / ".cache/huggingface/hub")),
    )
    batch = qwen3.prepare(q35, rgb)
    assert token_info(batch)["tokens"] == 1381
    assert qwen3.compare_pixels(batch, rgb, q4)["qwen4_tokens"] == 1396
    batch["pixel_values_videos"][0, 0] += 1
    with pytest.raises(ValueError, match="patches"):
        qwen3.compare_pixels(batch, rgb, q4)


def test_gdn_control_with_grouped_values() -> None:
    pytest.importorskip("transformers", minversion="5.27.1")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    q, k = torch.randn(2, 1, 265, 2, 8)
    v = torch.randn(1, 265, 4, 8)
    row = qwen3.compare_gdn(
        qwen3._bindings(m.torch_chunk_gated_delta_rule)["torch_function"],
        qwen3._bindings(m.torch_recurrent_gated_delta_rule)["torch_function"],
        (q, k, v),
        dict(beta=torch.rand(1, 265, 4), g=-torch.rand(1, 265, 4)),
    )
    assert row["tokens"] == 256
    for key in ("output", "final_state"):
        assert row[key]["max_abs"] < 2e-6
        assert row[key]["mean_cosine"] > 0.99999


@pytest.mark.parametrize("links", [0, 1, 2], ids=["regular", "lfs", "shared"])
def test_pinned_loader_two_shards_and_mtp_only(tmp_path: Path, links: int) -> None:
    import json
    from dataclasses import replace
    from hashlib import sha256
    from unittest.mock import patch

    from safetensors.torch import save_file

    tf = pytest.importorskip("transformers", minversion="5.27.1")
    b = backbone("q35")
    b = replace(b, spec=b.spec.model_copy(update={"dim": 32}))
    cfg = tiny_model().config
    cfg.text_config.num_hidden_layers = 32
    cfg.text_config.layer_types *= 8
    cfg.text_config.tie_word_embeddings = cfg.tie_word_embeddings = True
    model = tf.Qwen3_5ForConditionalGeneration(cfg).bfloat16()
    cache, private = tmp_path / "hf", tmp_path / "private"
    root = cache / "models--Qwen--Qwen3.5-4B" / "snapshots" / b.spec.revision
    cfg.save_pretrained(root)
    state = dict(model.state_dict())
    state.pop("lm_head.weight")
    state["mtp.test"] = torch.empty(1)
    index = {}
    for i in range(2):
        name = f"model-0000{i + 1}-of-00002.safetensors"
        part = {k: state[k] for k in list(state)[i::2]}
        save_file(part, root / name)
        index.update(dict.fromkeys(part, name))
    path = root / "model.safetensors.index.json"
    path.write_text(json.dumps(dict(weight_map=index, metadata={})))
    shard = root / next(iter(index.values()))
    if links:
        payload = shard.read_bytes()
        digest = sha256(payload).hexdigest()
        blob = root.parents[1] / "blobs" / digest
        blob.parent.mkdir()
        shard.rename(blob)
        shard.symlink_to(f"../../blobs/{digest}")
        if links == 2:
            # The hub-wide store uses a different key from the model's LFS SHA.
            shared = cache / "blobs" / "ee" / ("ee" + "0" * 62)
            shared.parent.mkdir(parents=True)
            blob.rename(shared)
            blob.symlink_to(f"../../blobs/ee/{shared.name}")

    record = weight_check.prepare(b, cache, private)
    with patch.object(
        weight_check, "file_sha256", side_effect=AssertionError("rehash")
    ):
        loaded, row = qwen3.load(b, cache, private)
    assert row["weights_preverified"] is True
    assert (
        row["weight_verification"]["record_sha256"]
        == sha256(record.read_bytes()).hexdigest()
    )
    assert row["weights_sha256"] == {
        name: sha256((root / name).read_bytes()).hexdigest()
        for name in set(index.values())
    }
    assert row["excluded_mtp"] == ["mtp.test"]
    assert torch.equal(loaded.language_model.embed_tokens.weight, model.lm_head.weight)
    if links:
        assert row["weights_sha256"][shard.name] == digest
        shard.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        with pytest.raises(ValueError, match="Qwen snapshot changed"):
            qwen3.load(b, cache, private)
        with pytest.raises(ValueError, match="Corrupt HF blob"):
            weight_check.prepare(b, cache, private)
        shard.write_bytes(payload)

    index.pop("mtp.test")
    path.write_text(json.dumps(dict(weight_map=index, metadata={})))
    weight_check.prepare(b, cache, private)
    with pytest.raises(ValueError, match="Unexpected weights"):
        qwen3.load(b, cache, private)


def test_missing_fast_kernel_fails_even_if_version_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("transformers", minversion="5.27.1")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    bindings = qwen3._bindings

    def unavailable(fn: Any) -> dict[str, Any]:
        values: dict[str, Any] = bindings(fn)
        values["implementation"] = values["torch_function"]
        return values

    monkeypatch.setattr(qwen3, "version", lambda _: "0.6.2")
    monkeypatch.setattr(qwen3, "_bindings", unavailable)
    original = m.torch_chunk_gated_delta_rule
    with (
        pytest.raises(RuntimeError, match="Missing fast GDN"),
        qwen3.fast_gdn(benchmark=True),
    ):
        pytest.fail("Disallowed sequential kernel")
    assert m.torch_chunk_gated_delta_rule is original
