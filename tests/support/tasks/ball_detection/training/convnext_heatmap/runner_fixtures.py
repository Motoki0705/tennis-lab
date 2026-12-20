from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.utils.paths import PROJECT_ROOT

_CONFIG_DIR = PROJECT_ROOT / "src/tasks/ball_detection/configs"


def _config(tmp_path: Path) -> DictConfig:
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base="1.3"):
        return compose(
            config_name="train_meiji_mixed",
            overrides=[
                f"paths.checkpoint_root={tmp_path}",
                "run.init_weights=init.ckpt",
                "model.dims=[2,4,8,16]",
                "model.depth=1",
            ],
        )
