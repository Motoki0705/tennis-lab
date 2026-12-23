"""学習中に作るシーンが、保存済みの val/test シーンと同じ乱数列にならないことの検証。

保存済みデータセットも学習中の生成も、シーンを 0 番から数えて「seed + 番号」で作る。
両方に run.seed をそのまま渡すと、学習データの最初の1000シーンが val/test を含む
保存済みの1000シーンと完全に一致し、評価値が良く出る。
"""

from __future__ import annotations

import random
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.tasks.base.generate_dataset import resolve_court_keypoint_contract
from src.tasks.blcs.data import chunk_manager as blcs_chunks
from src.tasks.blcs.generate_dataset.utils import parallel_runner as blcs_runner
from src.tasks.plcs.data import chunk_manager as plcs_chunks
from src.tasks.plcs.generate_dataset.utils import parallel_runner as plcs_runner

RUN_SEED = 42
NUM_SCENES = 40
_CONTRACT = resolve_court_keypoint_contract("physical_v1")
_PLCS_CONFIG = OmegaConf.create(
    {"court_keypoints": {"selector": "physical_v1"}, "run": {"seed": RUN_SEED}}
)


class _DrawingSceneGenerator:
    """シーンの代わりに、生成が使う3種類の乱数の最初の値を返す。"""

    def sample_from_cell(self) -> int:
        return 0

    def sample_side(self) -> str:
        return "near"

    def generate_scene(self, *_: object, **__: object) -> tuple[float, float, float]:
        return (
            random.random(),
            float(np.random.random()),
            float(torch.rand((), dtype=torch.float64)),
        )


def _run_inline(
    task: Callable[..., Any],
    scene_indices: list[int],
    *arguments: object,
    num_workers: int,
    chunksize: int,
) -> Iterator[Any]:
    del num_workers, chunksize
    for index in scene_indices:
        yield task(index, *arguments)


def _saved_blcs_scenes() -> Iterable[Any]:
    return blcs_runner.generate_parallel_scenes(
        generator_config=SimpleNamespace(court_keypoint_contract=_CONTRACT),  # type: ignore[arg-type]
        device="cpu",
        num_scenes=NUM_SCENES,
        num_workers=1,
        start_index=0,
        seed=RUN_SEED,
        maximum_physics_attempts_per_scene=1,
        chunksize=1,
    )


def _saved_plcs_scenes() -> Iterable[Any]:
    return plcs_runner.generate_parallel_scenes(
        config=_PLCS_CONFIG,
        device="cpu",
        start_index=0,
        num_scenes=NUM_SCENES,
        num_workers=1,
        seed=RUN_SEED,
    )


def _blcs_chunk_generator(run_seed: int) -> Any:
    return blcs_chunks._BLCSChunkGenerator(
        generator_config=SimpleNamespace(court_keypoint_contract=_CONTRACT),  # type: ignore[arg-type]
        generator_device="cpu",
        generation_workers=1,
        generation_chunksize=1,
        run_seed=run_seed,
        maximum_physics_attempts_per_scene=1,
    )


def _plcs_chunk_generator(run_seed: int) -> Any:
    return plcs_chunks._PLCSChunkGenerator(
        config=_PLCS_CONFIG,
        generator_device="cpu",
        generation_workers=1,
        run_seed=run_seed,
    )


@pytest.mark.parametrize(
    ("runner", "chunks", "writer_name", "saved_scenes", "build_chunk_generator"),
    [
        pytest.param(
            blcs_runner,
            blcs_chunks,
            "BLCSDatasetWriter",
            _saved_blcs_scenes,
            _blcs_chunk_generator,
            id="blcs",
        ),
        pytest.param(
            plcs_runner,
            plcs_chunks,
            "PLCSDatasetWriter",
            _saved_plcs_scenes,
            _plcs_chunk_generator,
            id="plcs",
        ),
    ],
)
def test_training_chunks_never_replay_saved_scenes(
    monkeypatch: pytest.MonkeyPatch,
    runner: Any,
    chunks: Any,
    writer_name: str,
    saved_scenes: Callable[[], Iterable[Any]],
    build_chunk_generator: Callable[[int], Any],
) -> None:
    written: list[tuple[float, float, float]] = []

    class _Writer:
        def __init__(self, *_: object, **__: object) -> None:
            pass

        def save_scene(self, scene: tuple[float, float, float]) -> None:
            written.append(scene)

        def save_meta_json(self, **_: object) -> None:
            pass

    monkeypatch.setattr(runner, "run_parallel_scene_generation", _run_inline)
    monkeypatch.setattr(
        runner,
        "_get_worker_scene_generator",
        lambda *_: _DrawingSceneGenerator(),
    )
    monkeypatch.setattr(chunks, writer_name, _Writer)

    def train_scenes(run_seed: int) -> list[tuple[float, float, float]]:
        written.clear()
        generate_chunk = build_chunk_generator(run_seed)
        for chunk in range(2):
            generate_chunk(
                Path("unused"),
                first_scene=chunk * NUM_SCENES,
                num_scenes=NUM_SCENES,
                stop_event=threading.Event(),
            )
        return list(written)

    saved = list(saved_scenes())
    first_run = train_scenes(RUN_SEED)
    next_seed_run = train_scenes(RUN_SEED + 1)

    # 同じ run.seed なら同じシーンを作り直せる。
    assert train_scenes(RUN_SEED) == first_run
    # 乱数の種類ごとに見る。1種類でも同じ列が残ると、それで決まる軌道や動作が重なる。
    for column in range(3):
        columns = [
            {scene[column] for scene in scenes}
            for scenes in (saved, first_run, next_seed_run)
        ]
        assert [len(values) for values in columns] == [
            NUM_SCENES,
            2 * NUM_SCENES,
            2 * NUM_SCENES,
        ]
        assert len(set.union(*columns)) == 5 * NUM_SCENES
