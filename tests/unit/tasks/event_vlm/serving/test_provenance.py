import hashlib
import json
from pathlib import Path
from shutil import copyfile

import pytest

from src.tasks.event_vlm.serving.provenance import model_provenance
from src.tasks.event_vlm.serving.registry import Registry
from src.utils.paths import PROJECT_ROOT


def test_a1_training_manifest_matches_the_pinned_checkpoint(tmp_path: Path) -> None:
    model_id = "m2-a1-e03"
    manifest_sha256 = "ae2169b18666453fc0c76302764f22f1b6039092bac640641fe9a31b28cc6db3"
    original_nodes = PROJECT_ROOT / "knowledge" / "nodes" / "event_vlm"
    knowledge = tmp_path / "knowledge"
    nodes = knowledge / "nodes" / "event_vlm"
    nodes.mkdir(parents=True)
    training = nodes / "000041-run-i3585-m2-a1-lora-train.md"
    validation = "000042-run-i3585-m2-a1-nonthinking-tool-val848.md"
    copyfile(original_nodes / validation, nodes / validation)

    registry_data = Registry.load().model_dump(mode="json")
    model = next(
        model for model in registry_data["models"] if model["model_id"] == model_id
    )
    pin = model["source"]["checkpoint"]
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint = checkpoint_root / pin["path"]
    checkpoint.parent.mkdir(parents=True)
    payload = json.dumps(
        {
            "schema_version": 1,
            "identity": {"train_manifest_sha256": manifest_sha256},
            "progress": {},
            "files": {},
        }
    ).encode()
    checkpoint.write_bytes(payload)
    fixture_sha256 = hashlib.sha256(payload).hexdigest()
    text = (original_nodes / training.name).read_text(encoding="utf-8")
    text = text.replace(pin["sha256"], fixture_sha256)
    training.write_text(text, encoding="utf-8")
    pin["sha256"] = fixture_sha256
    registry = Registry.model_validate(registry_data)

    card = model_provenance(
        registry, model_id, knowledge_root=knowledge, checkpoint_root=checkpoint_root
    )
    assert card.data["train_manifest_sha256"] == manifest_sha256

    training.write_text(text.replace(manifest_sha256, "a" * 64), encoding="utf-8")
    with pytest.raises(
        ValueError, match="Training manifest.*run-i3585-m2-a1-lora-train"
    ):
        model_provenance(
            registry,
            model_id,
            knowledge_root=knowledge,
            checkpoint_root=checkpoint_root,
        )
