"""The measurement reads cold files once and stays inside its budget."""

from pathlib import Path

import numpy as np
import pytest

from src.tasks.mono_scene_fm.allmatch import read_speed
from src.tasks.mono_scene_fm.allmatch.read_speed import METHODS, choose, measure


@pytest.fixture
def files(tmp_path: Path) -> list[Path]:
    result = []
    for i in range(12):
        path = tmp_path / f"{i:02d}.bin"
        path.write_bytes(bytes([i]) * (4096 * 3 + 5))
        result.append(path)
    return result


def test_the_sets_share_no_file_and_skip_what_is_in_memory(files: list[Path]) -> None:
    size = files[0].stat().st_size
    sets = choose(files, 3 * size, 3, lambda p: float(p in files[:2]))
    chosen = [p for s in sets for p in s]
    assert len(chosen) == len(set(chosen)) == 9
    assert not set(chosen) & set(files[:2])
    with pytest.raises(ValueError, match="outside the page cache"):
        choose(files, 3 * size, 3, lambda p: 1.0)


@pytest.mark.parametrize("method", METHODS)
def test_each_method_reads_every_byte(
    files: list[Path], method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    read, threads = METHODS[method]

    def spy(path: Path, target: np.ndarray) -> int:
        count = read(path, target)
        seen.append((path.name, bytes(target[:count]) == path.read_bytes()))
        return count

    monkeypatch.setitem(METHODS, method, (spy, threads))
    try:
        result = measure(files, method)
    except OSError as error:  # a disk of the test host without O_DIRECT
        pytest.skip(str(error))
    assert sorted(seen) == [(f.name, True) for f in files]
    assert result["gb"] * 1e9 == pytest.approx(12 * (4096 * 3 + 5))


def test_a_file_that_was_just_read_is_in_memory(files: list[Path]) -> None:
    files[0].read_bytes()
    assert read_speed.resident(files[0]) == 1


def test_the_budget_and_a_running_job_stop_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="at most 60 GB"):
        read_speed.run([tmp_path], 61 * 10**9)
    monkeypatch.setattr(read_speed, "busy", lambda: "4933 RUN gpu")
    monkeypatch.setattr(read_speed, "run", lambda *a: pytest.fail("it read"))
    monkeypatch.setattr("sys.argv", ["read_speed", "run"])
    with pytest.raises(SystemExit, match="nothing was read"):
        read_speed.main()


def test_the_error_of_eight_bits_by_hand() -> None:
    """256 levels from 0 to 255 have no error. A lone outlier takes the levels away."""
    x: np.ndarray = np.zeros((512, 2), np.float32)
    x[:, 0] = np.arange(512) % 256
    x[:, 1] = np.where(np.arange(512) % 2, 0.25, 0.75)
    x[0, 1] = 255.0
    found = read_speed.compactness((x.view(np.uint32) >> 16).astype(np.uint16))
    # The levels of the second channel are 1 apart and start at 0.25, so every 0.75 is
    # wrong by 0.5. That is 0.5 / sqrt(2) on average, against the spread of the outlier,
    # 255 / sqrt(512) = 11.27. The first channel is exact.
    assert found["int8_rms_error_over_std_worst"] == pytest.approx(0.0314, abs=2e-4)
    assert found["int8_rms_error_over_std_median"] == pytest.approx(0.0157, abs=1e-4)
    assert 0 < found["lossless_bits_of_16"] < 16
