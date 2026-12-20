"""Shared checkout links must not redirect an explicit installation target."""

from pathlib import Path

import pytest

from src.utils import model_weights, sample_dataset
from src.utils.configuration import PathRole


def test_download_roots_follow_checkout_links_but_keep_explicit_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    for name in ("data", "ckpt", "outputs"):
        target = tmp_path / name
        target.mkdir()
        (checkout / name).symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(model_weights, "PROJECT_ROOT", checkout)
    monkeypatch.setattr(sample_dataset, "PROJECT_ROOT", checkout)

    weights = model_weights._checkpoint_resolver(tmp_path / "private-models")
    samples = sample_dataset._data_resolver(tmp_path / "private-data")
    assert (
        weights.resolve(PathRole.CHECKPOINT, "model.ckpt")
        == tmp_path / "private-models/model.ckpt"
    )
    assert samples.resolve(PathRole.DATA, "sample") == tmp_path / "private-data/sample"
    assert weights.roots.data_root == tmp_path / "data"
    assert samples.roots.checkpoint_root == tmp_path / "ckpt"
    for resolver in (weights, samples):
        assert (
            resolver.roots.artifact_root
            == resolver.roots.output_root
            == tmp_path / "outputs"
        )
