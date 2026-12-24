"""Rejection of generator settings that cannot produce a legal serve."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from src.tasks.blcs.configuration import validate_generator_sections
from src.utils.configuration import ConfigurationError

_CONFIG_DIR = Path("src/tasks/blcs/configs").resolve()


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("rally.toss_vz_range=[4.0,6.9]", "must lift every toss above"),
        ("targeted_velocity.serve_landing_depth_range=[3.0,6.5]", "must be <= 6.4"),
        ("targeted_velocity.serve_max_draws=0", "serve_max_draws must be positive"),
        # The former toss start height must not be read as a contact height.
        ("+rally.serve_z_range=[2.0,2.8]", "serve_z_range"),
    ],
)
def test_serve_settings_that_cannot_work_are_rejected(
    override: str, message: str
) -> None:
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base="1.3"):
        config = compose(config_name="generate_dataset", overrides=[override])
    with pytest.raises(ConfigurationError, match=message):
        validate_generator_sections(config)
