"""Unit tests for deterministic scene data RNG ownership."""

from __future__ import annotations

import pytest

from src.tasks.base.data.rng import (
    derive_seed,
    derive_training_scene_seed,
    require_run_seed,
    validate_run_seed,
)
from src.utils.configuration import MissingConfigurationKeyError

pytestmark = pytest.mark.unit


def test_run_seed_validation_is_exact_and_fail_closed() -> None:
    assert validate_run_seed(0) == 0
    assert validate_run_seed(2**32 - 1) == 2**32 - 1
    with pytest.raises(TypeError, match="must be an int"):
        validate_run_seed(True)
    with pytest.raises(ValueError, match="between"):
        validate_run_seed(-1)
    with pytest.raises(ValueError, match="between"):
        validate_run_seed(2**32)


def test_required_run_seed_has_no_default() -> None:
    assert require_run_seed({"run": {"seed": 753}}) == 753
    with pytest.raises(MissingConfigurationKeyError, match="configuration.run"):
        require_run_seed({})
    with pytest.raises(MissingConfigurationKeyError, match="run.seed"):
        require_run_seed({"run": {}})


def test_seed_derivation_is_domain_separated() -> None:
    assert derive_seed(42, "dataset", "train") == derive_seed(
        42, "dataset", "train"
    )
    assert derive_seed(42, "dataset", "train") != derive_seed(
        42, "loader", "train"
    )
    assert derive_seed(42, "ab", "c") != derive_seed(42, "a", "bc")
    assert derive_seed(42, "1") != derive_seed(42, 1)


@pytest.mark.parametrize("run_seed", [0, 42, 43, 1042, 2**31, 2**32 - 1])
def test_training_scene_seeds_stay_in_the_upper_half_of_32_bits(run_seed: int) -> None:
    first = derive_training_scene_seed(run_seed)
    last = first + 2**30 - 1
    # Below 2**31 lie the seeds of saved datasets (run.seed + scene index). At
    # 2**32 the CPU Torch generator would wrap back onto them.
    assert 2**31 <= first <= last < 2**32
    assert derive_training_scene_seed(run_seed) == first


def test_training_scene_seeds_of_neighbouring_runs_do_not_overlap() -> None:
    seeds = sorted(derive_training_scene_seed(run_seed) for run_seed in range(40, 50))
    # 50 chunks of 1000 scenes, well above the longest configured training.
    assert min(b - a for a, b in zip(seeds, seeds[1:], strict=False)) > 50_000
