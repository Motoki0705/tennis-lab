from pathlib import Path

import pytest

from src.tennis_scene.scripts import build_loco_geometry
from src.utils.configuration import PathContractError


@pytest.mark.parametrize(
    ("flag", "invalid_path", "error", "message"),
    [
        ("--benchmark", "store", PathContractError, "benchmark must be an existing file"),
        (
            "--archived-clips", "missing", PathContractError,
            r"does not exist for .*archived_clips",
        ),
        (
            "--drift-store", "manifest.json", PathContractError,
            "drift_store must be an existing directory",
        ),
        ("--output", "store", FileExistsError, r"output must be a new directory"),
        ("--output", "dangling", FileExistsError, r"output must be a new directory"),
    ],
    ids=["benchmark-directory", "archive-missing", "drift-file", "output-exists", "output-symlink"],
)
def test_geometry_cli_validates_paths_before_loading_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
    invalid_path: str,
    error: type[Exception],
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "store").mkdir()
    (tmp_path / "dangling").symlink_to(tmp_path / "unwritten", target_is_directory=True)
    arguments = {
        "--benchmark": "manifest.json",
        "--archived-clips": "store",
        "--court-store": "store",
        "--drift-store": "store",
        "--output": "new-inventory",
        "--benchmark-sha256": "a" * 64,
        "--court-sha256": "b" * 64,
        "--drift-sha256": "c" * 64,
    }
    arguments[flag] = invalid_path

    def unexpected_read(*args: object, **kwargs: object) -> None:
        pytest.fail("CLI reached the benchmark reader with an invalid path")

    monkeypatch.setattr(build_loco_geometry, "load_meiji_benchmark", unexpected_read)
    with pytest.raises(error, match=message):
        build_loco_geometry.main([item for pair in arguments.items() for item in pair])
    assert not (tmp_path / "new-inventory").exists()
    assert not (tmp_path / "unwritten").exists()
