"""Discard partial sanity metrics without suppressing evaluation failures."""

from unittest.mock import Mock

import pytest

from src.tasks.player_detection.training.lightning_module import (
    PlayerDetectionLightningModule,
)


def test_sanity_discards_counts_but_full_validation_propagates_negative_only() -> None:
    module = Mock(spec=PlayerDetectionLightningModule)
    module.val_metrics = Mock()
    module.val_metrics.compute.side_effect = ValueError("negative-only evaluation")
    module.trainer.sanity_checking = True
    PlayerDetectionLightningModule.on_validation_epoch_end(module)
    module.val_metrics.reset.assert_called_once_with()
    module.val_metrics.compute.assert_not_called()
    module.log.assert_not_called()
    module.trainer.sanity_checking = False
    with pytest.raises(ValueError, match="negative-only evaluation"):
        PlayerDetectionLightningModule.on_validation_epoch_end(module)
