from __future__ import annotations

import yaml


def test_relative_config_path_survives_dispatch(tmp_path, monkeypatch, capsys) -> None:
    """An entry point imported by dispatch_cli finds configs that are not a Python package."""
    from src.utils.configuration.cli import dispatch_cli

    package = tmp_path / "dispatchpkg"
    (package / "entry").mkdir(parents=True)
    (package / "configs").mkdir()
    (package / "__init__.py").write_text("")
    (package / "entry" / "__init__.py").write_text("")
    (package / "configs" / "job.yaml").write_text("marker: from-configs\n")
    (package / "entry" / "runner.py").write_text(
        "from src.utils.hydra import hydra_main\n\n\n"
        "@hydra_main(config_path='../configs', config_name='job', version_base='1.3')\n"
        "def main(cfg):\n"
        "    print('marker=' + cfg.marker)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", [
        "cli", "--stage", "run", "hydra.run.dir=.", "hydra.output_subdir=null", "hydra/job_logging=none",
        "hydra/hydra_logging=none",
    ])

    dispatch_cli("stage", {"run": "dispatchpkg.entry.runner"}, description="test")

    assert "marker=from-configs" in capsys.readouterr().out


def test_convnext_heatmap_training_stage_composes_through_the_train_router(monkeypatch, capsys) -> None:
    from src.tasks.ball_detection.scripts import train

    monkeypatch.setattr("sys.argv", ["train", "--stage", "convnext_heatmap", "--cfg", "job"])

    train.main()

    config = yaml.safe_load(capsys.readouterr().out)
    assert config["model"]["name"] == "conv_next_unet"
