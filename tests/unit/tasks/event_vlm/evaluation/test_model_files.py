import hashlib
from pathlib import Path

import pytest

from src.tasks.event_vlm.evaluation import model_files
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS


def test_pinned_hub_identity_tracks_shard_links_and_model_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = MODEL_SPECS["M4"]
    repository = tmp_path / ("models--" + spec.repo_id.replace("/", "--"))
    snapshot = repository / "snapshots" / spec.revision
    snapshot.mkdir(parents=True)
    blobs = repository / "blobs"
    blobs.mkdir()
    config = snapshot / "config.json"
    config.write_text('{"param": 1}', encoding="utf-8")
    shard = snapshot / "model-00001-of-00001.safetensors"
    first = blobs / hashlib.sha256(b"first").hexdigest()
    first.write_bytes(b"first")
    shard.symlink_to(first)

    def hash_regular_file(path: Path) -> str:
        assert path.parent != blobs, "Pinned LFS weights should not be read"
        return hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(model_files, "sha256_file", hash_regular_file)
    original = model_files.model_files_sha256(tmp_path, "M4", None)
    config.write_text('{"param": 2}', encoding="utf-8")
    assert model_files.model_files_sha256(tmp_path, "M4", None) != original
    config.write_text('{"param": 1}', encoding="utf-8")

    second = blobs / hashlib.sha256(b"second").hexdigest()
    second.write_bytes(b"second")
    shard.unlink()
    shard.symlink_to(second)
    assert model_files.model_files_sha256(tmp_path, "M4", None) != original


def _make_snapshot(root: Path, model: str, hidden_size: int) -> Path:
    spec = MODEL_SPECS[model]
    snapshot: Path = (
        root
        / ("models--" + str(spec.repo_id).replace("/", "--"))
        / "snapshots"
        / str(spec.revision)
    )
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "config.json").write_text(
        f'{{"model_type": "qwen3_5", "text_config": {{"hidden_size": {hidden_size}}}}}',
        encoding="utf-8",
    )
    return snapshot


def _make_merged_checkpoint(
    directory: Path, model: str, hidden_size: int, *, include_metadata: bool = True
) -> Path:
    spec = MODEL_SPECS[model]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        f'{{"model_type": "qwen3_5", "text_config": {{"hidden_size": {hidden_size}}}}}',
        encoding="utf-8",
    )
    (directory / "model.safetensors").write_bytes(b"weights")
    if include_metadata:
        (directory / model_files.MERGED_CHECKPOINT_METADATA).write_text(
            (
                '{"schema_version": 1, '
                f'"base_model": "{spec.repo_id}", '
                f'"base_revision": "{spec.revision}", '
                f'"checkpoint_sha256": "{"0" * 64}"}}'
            ),
            encoding="utf-8",
        )
    return directory


def test_merged_checkpoint_rejects_cross_model_swap_missing_and_wrong_revision(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "hf"
    m2_snapshot = _make_snapshot(cache, "M2", hidden_size=2560)
    m4_snapshot = _make_snapshot(cache, "M4", hidden_size=5120)
    m2_merged = _make_merged_checkpoint(tmp_path / "m2-merged", "M2", hidden_size=2560)
    m4_merged = _make_merged_checkpoint(tmp_path / "m4-merged", "M4", hidden_size=5120)

    # Matching model succeeds and produces a deterministic digest.
    assert model_files.model_source(m2_snapshot, m2_merged, model="M2") == m2_merged
    assert model_files.model_source(m4_snapshot, m4_merged, model="M4") == m4_merged
    assert model_files.model_files_sha256(cache, "M2", m2_merged) != (
        model_files.model_files_sha256(cache, "M2", None)
    )

    # Cross-model swaps (both directions) are rejected despite identical model_type.
    with pytest.raises(ValueError, match="architecture differs"):
        model_files.model_source(m2_snapshot, m4_merged, model="M2")
    with pytest.raises(ValueError, match="architecture differs"):
        model_files.model_source(m4_snapshot, m2_merged, model="M4")

    # Identical config.json with wrong base_model/base_revision metadata is rejected.
    wrong_meta = _make_merged_checkpoint(
        tmp_path / "wrong-meta", "M4", hidden_size=2560
    )
    with pytest.raises(ValueError, match="base model or revision differs"):
        model_files.model_source(m2_snapshot, wrong_meta, model="M2")

    # Missing merged_checkpoint.json is rejected rather than silently accepted.
    missing_meta = _make_merged_checkpoint(
        tmp_path / "missing-meta", "M2", hidden_size=2560, include_metadata=False
    )
    with pytest.raises(ValueError, match="missing base model metadata"):
        model_files.model_source(m2_snapshot, missing_meta, model="M2")
