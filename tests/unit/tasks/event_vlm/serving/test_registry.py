import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.tasks.event_vlm.serving.engine.launch import EngineLease
from src.tasks.event_vlm.serving.engine.profile import LaunchSpec, prepare_launch
from src.tasks.event_vlm.serving.gateway import config as serving_config
from src.tasks.event_vlm.serving.gateway.engine import EngineResponseError, lease_for
from src.tasks.event_vlm.serving.registry import DatasetEntry, Registry, WeightFormat
from src.utils.provenance import build_card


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


@pytest.fixture
def small_registry(tmp_path: Path) -> tuple[Registry, Path, dict[str, dict[str, str]]]:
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
        "serving_profile": {"a1_condition": "greedy", "formats": ["bf16", "lora"]},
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
            "serving_profile": {
                "a1_condition": "greedy",
                "formats": ["bf16", "lora", "lora-training-base"]
                if model_id == "rl"
                else ["bf16", "lora"],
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
    return (
        registry,
        root,
        {"hub": hub, "sft": sft, "rl": rl, "rl_lora": rl_lora, "joined": joined},
    )


def test_verifies_pinned_serving_files_for_each_lora_base(
    tmp_path: Path, small_registry: tuple[Registry, Path, dict[str, dict[str, str]]]
) -> None:
    registry, root, files = small_registry
    hub, sft, rl, rl_lora, joined = (
        files[name] for name in ("hub", "sft", "rl", "rl_lora", "joined")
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


@pytest.mark.parametrize("format", ("lora", "lora-training-base"))
def test_lease_verifies_combined_weight_and_accepts_loaded_base(
    format: WeightFormat,
    tmp_path: Path,
    small_registry: tuple[Registry, Path, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry, root, files = small_registry
    registry_path = tmp_path / "registry.json"
    registry.save(registry_path)
    plan = prepare_launch(
        LaunchSpec(
            schema_version=1,
            registry=registry_path,
            checkpoint_root=root,
            weight_format=format,
            models=("rl",),
        )
    )
    path = tmp_path / "lease.json"
    lease = EngineLease(
        port=8001,
        api_key="local",
        weight_format=format,
        weights=plan.weights,
        base_sha256=plan.base_sha256,
        adapter_sha256=plan.adapter_sha256,
        profile_sha256="a" * 64,
        tokenizer=root,
        template_sha256="a" * 64,
        max_model_len=8192,
        queue_job="test-job",
        expires_at=time.time() + 60,
        startup_seconds=1,
        bytes_on_disk=plan.bytes_on_disk,
        base_files=plan.base_files,
        snapshot_files=plan.snapshot_files,
        adapter_files=plan.adapter_files,
    )
    config = serving_config.GatewayConfig(
        schema_version=1,
        registry=registry_path,
        data_root=root,
        a1_inputs=root,
        checkpoint_root=root,
        lease=path,
        journal=tmp_path / "journal",
        previews=tmp_path / "preview",
    )
    monkeypatch.setattr(
        serving_config,
        "model_provenance",
        lambda _, model_id, **__: build_card(
            model_id, base={}, method="fixture", data={}, checkpoint={}
        ),
    )
    models = serving_config._live_models(config, registry)
    path.write_text(lease.model_dump_json())
    expected_base = "sft" if format == "lora-training-base" else "base"
    assert plan.base_model_id == expected_base
    assert lease_for(path, expected_base, models[expected_base].weights) == lease
    adapter = files["rl_lora"] if expected_base == "sft" else files["joined"]
    base_files = files["sft"] if expected_base == "sft" else files["hub"]
    assert lease_for(path, "rl", models["rl"].weights).weights["rl"] == _digest(
        {"snapshot": base_files, "checkpoint": adapter}
    )
    path.write_text(
        lease.model_copy(
            update={"weights": {**lease.weights, "rl": "9" * 64}}
        ).model_dump_json()
    )
    with pytest.raises(EngineResponseError, match="Weight SHA-256 mismatch for rl"):
        lease_for(path, "rl", models["rl"].weights)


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
