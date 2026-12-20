from pathlib import Path

from omegaconf import OmegaConf

import src.utils.hydra  # noqa: F401 -- registers the public YAML resolvers


def test_run_identity_is_cached_per_config_and_frozen_when_saved(
    tmp_path: Path,
) -> None:
    yaml = "a: ${tennis_run_id:}\nb: ${tennis_run_id:}\n"
    first, second = OmegaConf.create(yaml), OmegaConf.create(yaml)
    assert first.a == first.b
    assert first.a != second.a
    saved = tmp_path / "config.yaml"
    OmegaConf.save(first, saved, resolve=True)
    assert OmegaConf.load(saved).a == first.a
