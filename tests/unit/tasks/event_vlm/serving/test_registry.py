import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.tasks.event_vlm.serving.registry import DatasetEntry, Registry


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _digest(value: object) -> str:
    return _sha(json.dumps(value, sort_keys=True).encode())


def _write_files(directory: Path, files: dict[str, bytes]) -> dict[str, str]:
    directory.mkdir()
    for name, content in files.items():
        path = directory / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    return {name: _sha(content) for name, content in files.items()}


def test_verifies_pinned_serving_files_for_each_lora_base(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()

    def full(directory: str, weights: bytes) -> dict[str, str]:
        return _write_files(
            root / directory,
            {"weights/model.safetensors": weights, "config.json": b"{}"},
        )

    def adapter(directory: str, weights: bytes) -> dict[str, str]:
        return _write_files(
            root / directory,
            {"adapter_model.safetensors": weights, "adapter_config.json": b"{}"},
        )

    hub = full("hub", b"original")
    sft = full("sft", b"tuned")
    rl = full("rl", b"trained")
    sft_lora = adapter("sft-lora", b"tune")
    rl_lora = adapter("rl-lora", b"train")
    joined = adapter("joined", b"tune-train")
    base = {
        "model_id": "base",
        "merged": {"path": "hub", "sha256": _digest({"snapshot": hub})},
        "source": {"kind": "hub", "repo_id": "qwen/test", "revision": "a" * 40},
    }

    def checkpoint(
        model_id: str, training_base: str, files: dict[str, str], lora: dict[str, str]
    ) -> dict[str, Any]:
        return {
            "model_id": model_id,
            "merged": {
                "path": model_id,
                "sha256": _digest({"snapshot": hub, "checkpoint": files}),
            },
            "source": {
                "kind": "adapter",
                "base_model_id": training_base,
                "drive_path": f"runs/{model_id}/epoch-01",
                "drive_id": f"id-{model_id}",
                "checkpoint": {"path": f"{model_id}.json", "sha256": "a" * 64},
                "adapter": {"path": f"{model_id}-lora", "sha256": _digest(lora)},
            },
        }

    registry = Registry.model_validate(
        {
            "schema_version": 1,
            "models": [
                base,
                checkpoint("sft", "base", sft, sft_lora),
                {
                    **checkpoint("rl", "sft", rl, rl_lora),
                    "joined_adapter": {"path": "joined", "sha256": _digest(joined)},
                },
            ],
            "datasets": [],
        }
    )
    merged = registry.verify_weights("rl", checkpoint_root=root)
    assert merged.model_path == root / "rl"
    assert merged.sha256 == _digest({"snapshot": hub, "checkpoint": rl})
    common = registry.verify_weights("rl", checkpoint_root=root, format="lora")
    assert common.model_path == root / "hub"
    assert common.adapter_path == root / "joined"
    assert common.sha256 == _digest({"snapshot": hub, "checkpoint": joined})
    split = registry.verify_weights(
        "rl", checkpoint_root=root, format="lora-training-base"
    )
    assert split.model_path == root / "sft"
    assert split.adapter_path == root / "rl-lora"
    assert split.sha256 == _digest({"snapshot": sft, "checkpoint": rl_lora})
    shard = root / "rl" / "weights" / "model.safetensors"
    local = shard.rename(root / "shared.safetensors")
    shard.symlink_to(local)
    assert registry.verify_weights("rl", checkpoint_root=root).sha256 == merged.sha256
    outside = local.rename(tmp_path / "external.safetensors")
    shard.unlink()
    shard.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes.*checkpoint root.*model.safetensors"):
        registry.verify_weights("rl", checkpoint_root=root)

    shard.unlink()
    outside.rename(shard)
    external_dir = shard.parent.rename(tmp_path / "external-directory")
    shard.parent.symlink_to(external_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes.*checkpoint root.*weights"):
        registry.verify_weights("rl", checkpoint_root=root)

    joined_file = root / "joined" / "adapter_model.safetensors"
    joined_target = joined_file.rename(tmp_path / "external-adapter.safetensors")
    joined_file.symlink_to(joined_target)
    with pytest.raises(ValueError, match="escapes.*checkpoint root.*adapter_model"):
        registry.verify_weights("rl", checkpoint_root=root, format="lora")

    (root / "sft" / "weights" / "model.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256 mismatch.*sft"):
        registry.verify_weights("rl", checkpoint_root=root, format="lora-training-base")
    joined_file.unlink()
    joined_file.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch.*joined"):
        registry.verify_weights("rl", checkpoint_root=root, format="lora")


def test_rejects_unknown_ids_and_test_split_before_accessing_files(
    tmp_path: Path,
) -> None:
    entry = DatasetEntry.model_validate(
        {
            "dataset_id": "registered",
            "kind": "a1",
            "version": "fixture-v1",
            "manifest": {"path": "missing/manifest.json", "sha256": "a" * 64},
            "splits": ["train", "val"],
        }
    )
    registry = Registry(schema_version=1, models=(), datasets=(entry,))
    with pytest.raises(ValueError, match="Unregistered model"):
        registry.verify_weights("missing", checkpoint_root=tmp_path)
    with pytest.raises(ValueError, match="Unregistered dataset"):
        registry.list_samples("missing", "val", data_root=tmp_path)
    with pytest.raises(ValueError, match="test split"):
        registry.list_samples("registered", "test", data_root=tmp_path)
    with pytest.raises(ValidationError, match="splits"):
        DatasetEntry.model_validate({**entry.model_dump(), "splits": ["train", "test"]})
    with pytest.raises(ValidationError, match="schema_version"):
        Registry.model_validate({**registry.model_dump(), "schema_version": 2})
