from __future__ import annotations

from src.tasks.player_detection.configuration import (
    AugmentationConfig,
    FrameSelectionConfig,
    InputSizeConfig,
    PlayerDataConfig,
)

SELECTION = FrameSelectionConfig(require_reviewed=True, require_located_players=True, min_visible_box_px=4.)


AUGMENTATION = AugmentationConfig(hflip_prob=1., short_side_choices=(64,), brightness=0., contrast=0., saturation=0.)


def data_config(directory) -> PlayerDataConfig:
    return PlayerDataConfig(dataset_dir=directory, batch_size=2, eval_batch_size=2, num_workers=0, pin_memory=False,
        train_samples_per_epoch=4, val_frame_stride=1, test_frame_stride=1, selection=SELECTION,
        input_size=InputSizeConfig(short_side=64, max_long_side=96), augmentation=AUGMENTATION)
