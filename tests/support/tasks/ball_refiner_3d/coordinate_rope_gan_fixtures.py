from hydra import compose, initialize_config_dir

from src.utils.paths import PROJECT_ROOT


def configuration(overrides=()):
    with initialize_config_dir(
        version_base=None,
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_refiner_3d/configs"),
    ):
        return compose(config_name="train", overrides=list(overrides))
