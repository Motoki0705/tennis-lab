"""Encoder-only initialization has a narrower contract than full-model transfer."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from src.tasks.ball_detection.checkpoints.provenance import source_identity
from src.tasks.ball_detection.checkpoints.temporal import (
    CHECKPOINT_SCHEMA,
    read_resume,
)
from src.utils.checksum import dual_sha256


def test_resume_rejects_changing_checkpoint_scope_without_touching_state(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    recipe = dict(model=dict(activation_checkpointing=True, checkpoint_scope="encoder_msda"))
    torch.save(dict(schema=CHECKPOINT_SCHEMA, recipe=recipe), path)
    (tmp_path / "latest.json").write_text(json.dumps(dict(checkpoint=path.name, sha256=dual_sha256(path))))
    with pytest.raises(ValueError, match="Resume recipe changed"):
        read_resume(path, output=tmp_path,
                    recipe=dict(model=dict(activation_checkpointing=True, checkpoint_scope="msda")), code={})


def test_source_identity_records_the_shared_mhc_implementation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.tasks.ball_detection.checkpoints.provenance.git_commit", lambda: "a" * 40)
    code = source_identity()
    relative = "src/utils/models/components/mhc.py"
    expected = hashlib.sha256((Path(code["directory"]) / relative).read_bytes()).hexdigest()
    assert code["source_sha256"][relative] == expected
