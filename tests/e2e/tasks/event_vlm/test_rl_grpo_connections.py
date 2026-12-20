from __future__ import annotations

import pytest

from src.tasks.event_vlm.rl import __main__ as rl_cli
from tests.support.tasks.event_rl import (
    _RoundFiles,
)
from tests.support.tasks.event_rl import round_files as round_files


def test_direct_train_cli_rejects_more_than_one_ppo_epoch(
    round_files: _RoundFiles,
) -> None:
    output = round_files.root / "direct-run"
    with pytest.raises(
        ValueError, match="train requires ppo_epochs=1.*plan-round.*train-round"
    ):
        rl_cli.main(
            [
                "train",
                *round_files.common_args(),
                "--output",
                str(output),
                "--commit",
                "c" * 40,
            ]
        )
    assert not output.exists()
