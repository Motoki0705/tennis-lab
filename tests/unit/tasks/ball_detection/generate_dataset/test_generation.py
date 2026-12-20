"""Release bytes, native labels, immutable destination and source selection."""

from pathlib import Path

import pytest

from src.tasks.ball_detection.generate_dataset.generation import Generation, TrackNet
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.ball_detection.tracknet import write_tracknet


@pytest.mark.parametrize("fault", ["split", "visibility", "label", "image", "border"])
def test_invalid_release_never_publishes(tmp_path: Path, fault: str) -> None:
    source = tmp_path / "raw"
    write_tracknet(source, ("game1",))
    label = source / "game1/Clip1/Label.csv"
    if fault == "image":
        (label.parent / "0001.jpg").unlink()
    if fault in {"visibility", "label", "border"}:
        change = {
            "visibility": "0000.jpg,4,10,12,0",
            "label": "0001.jpg,1,10,12,0",
            "border": "0000.jpg,1,10,49,0",
        }[fault]
        label.write_text(label.read_text().replace("0000.jpg,1,10,12,0", change))
    cfg = TrackNet(
        dataset="tracknet",
        root="raw",
        fps=30,
        split={
            "train": ["game2" if fault == "split" else "game1"],
            "val": [],
            "test": [],
        },
    )
    with pytest.raises(ValueError):
        Generation(cfg, source, tmp_path / "tracknet").build()
    assert not (tmp_path / "tracknet").exists()


def test_shipped_config_composes_into_a_strict_build_config(tmp_path: Path) -> None:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    import src.utils.hydra  # noqa: F401  (registers the tennis_* resolvers)

    configs = PROJECT_ROOT / "src" / "tasks" / "ball_detection" / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base="1.3"):
        overrides = [
            f"paths.data_root={tmp_path}/data",
            f"paths.artifact_root={tmp_path}/outputs",
        ]
        raw = compose("generate_dataset", overrides=overrides)
        meiji = compose(
            "generate_dataset", overrides=[*overrides, "ball_source@source=meiji"]
        )
        web = compose(
            "generate_dataset",
            overrides=[
                *overrides,
                "ball_source@source=web",
                "source.request=chat_annotation/intent.json",
            ],
        )
    config = Generation.from_config(raw)
    assert config.destination.parts[-2:] == ("ball_detection", "tracknet")
    assert (
        isinstance(config.source, TrackNet)
        and config.source.groups()["game10"] == "test"
    )
    assert Generation.from_config(meiji).destination.name == "meiji"
    assert Generation.from_config(web).destination.name == "web"
    invalid = OmegaConf.merge(
        OmegaConf.to_container(raw), {"source": {"version": "retired"}}
    )
    with pytest.raises(ValueError, match="version"):
        Generation.from_config(invalid)
