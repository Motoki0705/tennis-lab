from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.visualization.annotation_comparison.__main__ import main
from tests.support.tennis_scene.annotation_comparison import (
    _cli_args,
)
from tests.support.tennis_scene.annotation_comparison import (
    match_inputs as match_inputs,
)


@pytest.mark.parametrize("route", ["outside", "symlink", "parent"])
def test_cli_rejects_output_outside_the_checkout_outputs(
    route: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    match_inputs: tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]],
) -> None:
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    public = tmp_path / "knowledge" / "runs"
    public.mkdir(parents=True)
    (outputs / "link").symlink_to(public, target_is_directory=True)
    targets = {
        "outside": public,
        "symlink": outputs / "link",
        "parent": outputs / ".." / "knowledge" / "runs",
    }
    with pytest.raises(SystemExit) as error:
        main(_cli_args(*match_inputs, targets[route] / "annotation-comparison"))
    assert error.value.code == 1
    assert "Resolved output path is outside its root" in capsys.readouterr().err
    assert not list(public.iterdir())
