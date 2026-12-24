"""Shared DataModule for training on background-generated chunks.

Subclasses provide the chunk manager construction (:meth:`_build_chunk_manager`).
The training dataset of each chunk is built through the inherited
:meth:`SceneDirectoryDataModule._build_dataset` hook.
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import Any

from torch.utils.data import DataLoader

from src.tasks.base.configuration import (
    ChunkDataConfig,
    as_config_mapping,
    require_config_mapping,
)
from src.tasks.base.data.chunk_manager import ChunkManager
from src.tasks.base.data.datamodule import SceneDirectoryDataModule
from src.tasks.base.data.rng import derive_seed
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.paths import PROJECT_ROOT

logger = logging.getLogger(__name__)


class BaseChunkedDataModule(SceneDirectoryDataModule):
    """DataModule that trains each group of epochs on its own generated chunk.

    The epoch number alone decides the chunk, so a resumed run continues with the
    data of the interrupted one. Validation/test splits are loaded once from the
    fixed ``scene_dir`` by the parent :class:`SceneDirectoryDataModule`.
    """

    def __init__(self, config: object) -> None:
        super().__init__(config)
        root = as_config_mapping(config, path="configuration")
        resolver = PathResolver(
            RuntimePathRoots.from_mapping(
                require_config_mapping(root, "paths", path="configuration"),
                repository_root=PROJECT_ROOT,
            )
        )
        chunk_config = ChunkDataConfig.from_validated_task_mapping(
            require_config_mapping(root, "data", path="configuration"),
            resolver=resolver,
        )

        self.scenes_per_chunk = chunk_config.scenes_per_chunk
        self.epochs_per_chunk = chunk_config.epochs_per_chunk
        self.prefetch_chunks = chunk_config.prefetch_chunks
        self.chunks_dir = chunk_config.chunks_dir
        self.generation_workers = chunk_config.generation_workers
        self.generator_device = chunk_config.generator_device

        self.chunk_manager: ChunkManager | None = None
        self._chunk_number: int | None = None
        self._resumed_rng: tuple[int, dict[str, Any]] | None = None

    # -- abstract hooks --------------------------------------------------------

    @abstractmethod
    def _build_chunk_manager(self) -> ChunkManager:
        """Construct the task-specific chunk manager."""

    # -- shared lifecycle ------------------------------------------------------

    def _build_train_dataset(self) -> None:
        # Every epoch loads its own chunk; training never reads the fixed train split.
        self._chunk_number = None

    def teardown(self, stage: str | None = None) -> None:
        if self.chunk_manager is not None:
            self.chunk_manager.stop()
            self.chunk_manager = None

    def on_exception(self, exception: BaseException) -> None:
        # Lightning skips teardown after an error or Ctrl+C, which would leave the
        # generated chunks on the disk.
        del exception
        self.teardown()

    def train_dataloader(self) -> DataLoader:
        """Return the loader of the current epoch's chunk, waiting for it if necessary.

        Lightning asks again before every epoch, because ``data.backend=chunked``
        requires ``reload_dataloaders_every_n_epochs=1``.
        """
        epoch = 0 if self.trainer is None else self.trainer.current_epoch
        number = epoch // self.epochs_per_chunk
        if self._resumed_rng is not None:
            # Optimizer setup may ask before Lightning has restored the epoch.
            number = max(number, self._resumed_rng[0])
        self._load_chunk(number)
        return super().train_dataloader()

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "chunk": self._chunk_number}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("chunk") is None:
            raise ValueError(
                "This checkpoint does not name its training chunk, so training cannot "
                "continue exactly; start a new run from it with run.init_weights."
            )
        # The chunk itself is generated again once the resumed epoch is known.
        datasets = dict(state_dict["dataset_rng"])
        self._resumed_rng = state_dict["chunk"], datasets.pop("train")
        super().load_state_dict({**state_dict, "dataset_rng": datasets})

    def _load_chunk(self, number: int) -> None:
        if number == self._chunk_number:
            return
        if self.chunk_manager is None:
            self.chunk_manager = self._build_chunk_manager()
        path = self.chunk_manager.use(number)
        logger.info("Loading %s training chunk %d from %s", self._dataset_name(), number, path)
        # The directory name is new in every run, so the seed names the chunk instead.
        dataset: Any = self._build_dataset(
            scene_dir=path,
            split_file="train.txt",
            augment=True,
            seed=derive_seed(self.seed, "dataset", "train.txt", "chunk", number),
        )
        if self._resumed_rng is not None and self._resumed_rng[0] == number:
            dataset.rng.bit_generator.state = self._resumed_rng[1]
        self.train_dataset = dataset
        self._chunk_number = number
