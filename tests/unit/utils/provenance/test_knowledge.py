from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT
from src.utils.provenance import build_card, load_node


def test_training_and_validation_evidence_match_the_real_nodes() -> None:
    root = PROJECT_ROOT / "knowledge"
    train = load_node(root, "event_vlm", "run-i3585-m2-a1-lora-train")
    validation = load_node(root, "event_vlm", "run-i3585-m2-a1-nonthinking-tool-val848")
    train.require_digest(
        "checkpoints/epoch-03/checkpoint.json",
        "ff05953fbedb23e84ca5175d4a3fd0e296d44fb691f50ff1759d690804af3e68",
    )
    assert train.config["train_examples"] == 3349
    assert validation.link == "/?node=run-i3585-m2-a1-nonthinking-tool-val848"
    assert validation.metrics["rows"] == 848
    assert validation.metrics["subtype_accuracy"] == pytest.approx(0.6678921569)
    assert (
        train.artifacts["merged_bf16_model_files_sha256"]["epoch-03"]
        == validation.config["selected_model_files_sha256"]
    )
    with pytest.raises(ValueError, match="differs from run-i3585-m2-a1-lora-train"):
        train.require_digest("checkpoints/epoch-03/checkpoint.json", "a" * 64)


def test_card_can_be_built_from_checkpoint_only(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Expected one knowledge node"):
        load_node(tmp_path, "other_task", "unrecorded")
    card = build_card(
        "checkpoint-only",
        base={"model": "example"},
        method="lora",
        data={"train_size": 82},
        checkpoint={"epoch": 1},
        summary="step 13",
    )
    assert card.description == "lora / step 13 / knowledge未記録"
    assert card.validation == ()
    assert card.training is None
