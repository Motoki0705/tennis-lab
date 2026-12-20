from pathlib import Path
from typing import cast

import pytest
from omegaconf import DictConfig, OmegaConf, open_dict

import src.utils.hydra  # noqa: F401 -- registers the public YAML resolvers
from tests.support.utils.output_layout_inputs import _TASK_BOUNDARIES, _compose_boundary


def test_mixed_training_snapshot_preserves_roots_identity_and_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.court_detection.training.runner import (
        CourtDetectionTrainingRunner,
        resolve_training_config,
    )

    boundary = next(
        b
        for b in _TASK_BOUNDARIES
        if b.module == "src.tasks.court_detection.scripts.train"
    )
    cfg = _compose_boundary(
        boundary,
        [f"paths.output_root={tmp_path / 'runs'}", f"paths.data_root={tmp_path / 'data'}"],
    )
    log = Path(cfg.hydra.run.dir)
    with open_dict(cfg):
        del cfg["hydra"]
    output_dir = log.parent
    output_dir.mkdir(parents=True)

    def save_without_training(
        runner: CourtDetectionTrainingRunner, standard: DictConfig
    ) -> None:
        runner.save_config(standard, output_dir)

    monkeypatch.setattr(CourtDetectionTrainingRunner, "run", save_without_training)
    CourtDetectionTrainingRunner().run(cfg)
    saved = cast(DictConfig, OmegaConf.load(output_dir / "config.yaml"))
    assert saved.run.output_dir == cfg.run.output_dir
    assert saved.mixed == cfg.mixed
    assert Path(saved.paths.output_root) == tmp_path / "runs"
    assert Path(saved.paths.data_root) == tmp_path / "data"
    assert all(Path(str(root)).is_absolute() for root in saved.paths.values())
    assert "${" not in (output_dir / "config.yaml").read_text()
    replay, mixed = resolve_training_config(saved)
    assert replay.run.output_dir == cfg.run.output_dir
    assert mixed is not None
