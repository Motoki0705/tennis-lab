"""The GPU is only used for video where that takes nothing away from other programs."""

import fcntl
import subprocess
import tempfile
from pathlib import Path

import pytest

from src.utils.video.gpu import GpuVideoUnavailable, reserve_gpu_video

FULL_HD = 1920 * 1080


@pytest.fixture
def free_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Let nvidia-smi report this many MiB, or fail in the given way."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def report(answer: int | str | Exception) -> list[list[str]]:
        asked = []

        def run(command, **_):
            asked.append(command)
            if isinstance(answer, Exception):
                raise answer
            return subprocess.CompletedProcess(command, 0, stdout=f"{answer}\n")

        monkeypatch.setattr(subprocess, "run", run)
        return asked

    return report


@pytest.mark.parametrize(
    ("free", "pixels", "redrawn", "at_once"),
    [
        (9000, FULL_HD, False, 4),
        (780, FULL_HD, False, 4),
        (779, FULL_HD, False, 3),
        (570, FULL_HD, False, 1),
        (9000, 64 * 48, False, 4),
        (1200, 4 * FULL_HD, False, 2),
        (1020, FULL_HD, True, 4),
        (1019, FULL_HD, True, 3),
        (630, FULL_HD, True, 1),
    ],
)
def test_as_many_videos_run_at_once_as_the_free_memory_allows(
    free_memory, free: int, pixels: int, redrawn: bool, at_once: int
) -> None:
    free_memory(free)
    with reserve_gpu_video(4, pixels=pixels, redrawn=redrawn) as granted:
        assert granted == at_once


def test_no_memory_is_taken_from_a_program_that_fills_the_gpu(free_memory) -> None:
    free_memory(569)
    with pytest.raises(GpuVideoUnavailable, match="569 MiB しか.*570 MiB 必要"), reserve_gpu_video(4, pixels=FULL_HD):
        pytest.fail("the GPU was used")


@pytest.mark.parametrize("devices", ["", "-1"])
def test_a_program_that_runs_without_the_gpu_does_not_use_it_for_video(
    free_memory, monkeypatch: pytest.MonkeyPatch, devices: str
) -> None:
    asked = free_memory(9000)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices)
    with pytest.raises(GpuVideoUnavailable, match="使わない設定"), reserve_gpu_video(1, pixels=FULL_HD):
        pytest.fail("the GPU was used")
    assert asked == []


def test_the_memory_is_that_of_the_chosen_gpu(
    free_memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = free_memory(9000)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    with reserve_gpu_video(1, pixels=FULL_HD):
        pass
    assert "--id=1" in asked[0]


@pytest.mark.parametrize(
    "answer",
    [
        FileNotFoundError("nvidia-smi"),
        subprocess.CalledProcessError(9, "nvidia-smi"),
        subprocess.TimeoutExpired("nvidia-smi", 30),
        "[N/A]",
        "",
    ],
    ids=["not installed", "no driver", "hangs", "unknown", "silent"],
)
def test_a_computer_without_a_usable_gpu_is_told_apart(free_memory, answer) -> None:
    free_memory(answer)
    with pytest.raises(GpuVideoUnavailable, match="見つかりません"), reserve_gpu_video(1, pixels=FULL_HD):
        pytest.fail("the GPU was used")


def test_two_programs_never_count_on_the_same_free_memory(
    free_memory, tmp_path: Path
) -> None:
    free_memory(9000)
    with reserve_gpu_video(1, pixels=FULL_HD):
        (path,) = tmp_path.iterdir()
        with path.open() as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with path.open() as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
