from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.slcs.configuration import SLCSDataRuntimeConfig
from src.tasks.slcs.data.annotation import SLCSDataIndex
from src.tasks.slcs.data.dataset import SLCSDataConfig


@pytest.fixture
def runtime(
    synthetic_dataset: SLCSDataIndex,
    synthetic_split_file: Path,
    data_config: SLCSDataConfig,
) -> SLCSDataRuntimeConfig:
    return SLCSDataRuntimeConfig(
        dataset_root=synthetic_dataset.root,
        split_file=synthetic_split_file,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        overfit=False,
        pipeline=data_config,
        domain_sampling=None,
    )
