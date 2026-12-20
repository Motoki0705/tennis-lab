from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from src.tasks.base.data.rng import seed_scene_dataset_worker
from tests.unit.tasks.base.conftest import make_scene_dataset as make_scene_dataset


def test_evaluation_samples_match_with_and_without_workers(
    make_scene_dataset,
) -> None:
    main_process = make_scene_dataset(
        n_scenes=8,
        num_cameras=5,
        seed=753,
        sample_local_rng=True,
    )
    worker_processes = type(main_process)(
        config=main_process.config,
        seed=753,
        sample_local_rng=True,
    )
    generator_main = torch.Generator().manual_seed(19)
    generator_workers = torch.Generator().manual_seed(19)

    without_workers = list(
        DataLoader(
            main_process,
            batch_size=1,
            num_workers=0,
            generator=generator_main,
            worker_init_fn=seed_scene_dataset_worker,
        )
    )
    with_workers = list(
        DataLoader(
            worker_processes,
            batch_size=1,
            num_workers=2,
            generator=generator_workers,
            worker_init_fn=seed_scene_dataset_worker,
        )
    )

    def _signature(batch):
        return (
            int(batch["random_draw"]),
            tuple(int(index) for index in batch["camera_indices"]),
            int(batch["window_start"]),
            int(batch["window_length"]),
        )

    assert [_signature(batch) for batch in without_workers] == [
        _signature(batch) for batch in with_workers
    ]
