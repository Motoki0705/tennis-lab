from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.serving.registry import Registry
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat
from src.tasks.event_vlm.sft.chat import Example
from src.tasks.event_vlm.sft.release import SCHEMA
from src.tasks.event_vlm.sft.training import prepared
from src.tasks.event_vlm.web_events import SPLIT_USES
from src.utils.io import write_json_atomic, write_jsonl
from tests.support.tasks.event_vlm.sft.examples_fixtures import _example


def test_serving_adds_a_dataset_version_and_lists_only_its_pinned_split(
    tmp_path: Path,
) -> None:
    release = tmp_path / "fixture-v2"
    examples = release / "val/examples.jsonl"
    examples.parent.mkdir(parents=True)
    write_jsonl(examples, [_example("val").model_dump(mode="json")])
    manifest = release / "manifest.json"

    def publish() -> None:
        write_json_atomic(
            manifest,
            {
                "version": "fixture-v2",
                "schema_version": SCHEMA,
                "partitions": {
                    "val": {
                        "use": SPLIT_USES["val"],
                        "examples": {
                            "path": "val/examples.jsonl",
                            "sha256": sha256_file(examples),
                        },
                    }
                },
            },
        )

    def register() -> Registry:
        registry = Registry.model_validate(
            {
                "schema_version": 1,
                "models": [],
                "datasets": [
                    {
                        "dataset_id": "a1-fixture-v2",
                        "kind": "a1",
                        "version": "fixture-v2",
                        "manifest": {
                            "path": "fixture-v2/manifest.json",
                            "sha256": sha256_file(manifest),
                        },
                        "splits": ["val"],
                    }
                ],
            }
        )
        path = tmp_path / "registry.json"
        registry.save(path)
        return Registry.load(path)

    publish()
    registry = register()
    (sample,) = registry.list_samples("a1-fixture-v2", "val", data_root=tmp_path)
    assert sample.sample_id == "video/clip_val/upstream_pred/11-shot"
    resolved = registry.resolve_sample(
        "a1-fixture-v2", "val", sample.sample_id, data_root=tmp_path
    ).record
    assert isinstance(resolved, Example)
    assert resolved.label.subtype == "bounce"
    write_jsonl(examples, [_example("test").model_dump(mode="json")])
    with pytest.raises(ValueError, match="SHA-256"):
        registry.list_samples("a1-fixture-v2", "val", data_root=tmp_path)
    publish()
    with pytest.raises(ValueError, match="outside its declared val"):
        register().list_samples("a1-fixture-v2", "val", data_root=tmp_path)


def test_prepared_train_tensors_round_trip_without_reencoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _example()
    release = SimpleNamespace(media_root=lambda example, *, for_training: tmp_path)
    encoded = EncodedChat(
        row.candidate.candidate_id,
        "test",
        32,
        {
            "input_ids": torch.tensor([[17, 21, 9]]),
            "labels": torch.tensor([[-100, 21, 9]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "mm_token_type_ids": torch.tensor([[2, 0, 0]]),
            "pixel_values_videos": torch.tensor([[0.125, -0.5]]),
            "video_grid_thw": torch.tensor([[1, 2, 2]]),
        },
        ChatTokens(3, 0, 1, 0, 2),
    )
    calls = []

    def encode(chat: object, media_root: Path, *, max_length: int) -> EncodedChat:
        calls.append(media_root)
        assert max_length == 32
        return encoded

    fake_adapter = SimpleNamespace(
        encode=encode,
        inputs=SimpleNamespace(
            context_length=32, tokenizer=SimpleNamespace(pad_token_id=7)
        ),
    )
    monkeypatch.setattr(prepared, "load_train_release", lambda root, sha: release)
    monkeypatch.setattr(prepared, "training_rows", lambda release: [row])
    monkeypatch.setattr(
        prepared, "prepare_chat", lambda row, variant, *, for_training: object()
    )

    def load_m2(model: str, cache: Path) -> SimpleNamespace:
        assert model == "M2" and cache == tmp_path
        return fake_adapter

    monkeypatch.setattr(prepared.ModelAdapter, "load", load_m2)

    output = tmp_path / "prepared"
    receipt = prepared.prepare_inputs(
        tmp_path, "a" * 64, tmp_path, output, max_length=32, workers=0, model="M2"
    )
    params = (
        output,
        receipt["manifest_sha256"],
        "a" * 64,
        [row.candidate.candidate_id],
        32,
    )
    with pytest.raises(ValueError, match="M4 processor"):
        prepared.PreparedInputs(*params, model="M4")
    dataset = prepared.PreparedInputs(*params, model="M2")
    replay = dataset[0]
    assert replay.model_revision == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    assert calls == [tmp_path]
    assert dataset.pad_token_id == 7 and replay.tokens == ChatTokens(3, 0, 1, 0, 2)
    torch.testing.assert_close(replay.batch, encoded.batch, atol=0, rtol=0)
    path = output / "vision" / "000000.safetensors"
    assert set(load_file(path)) == {"pixel_values_videos", "video_grid_thw"}
    assert set(load_file(output / "json" / path.name)) == {
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "labels",
    }
    payload = path.read_bytes()
    path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        dataset[0]
