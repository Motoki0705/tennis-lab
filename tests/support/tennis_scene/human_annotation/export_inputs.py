from pathlib import Path

from src.tennis_scene.human_annotation.export import ExportSettings


def make_settings(
    tmp_path: Path,
    *,
    fps: float | None = None,
    width: int | None = None,
    height: int | None = None,
    crf: int = 17,
    overwrite: bool = False,
) -> ExportSettings:
    return ExportSettings(
        output_dir=tmp_path / "match_001",
        fps=fps,
        width=width,
        height=height,
        crf=crf,
        overwrite=overwrite,
    )
