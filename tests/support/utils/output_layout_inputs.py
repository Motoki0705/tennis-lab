import ast
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

import src.utils.hydra  # noqa: F401 -- registers the public YAML resolvers
from src.utils.configuration.inventory import (
    EXPECTED_RUNTIME_BOUNDARIES,
    BoundaryKind,
    RuntimeBoundary,
)
from src.utils.paths import PROJECT_ROOT

_TASK_BOUNDARIES = tuple(
    boundary
    for boundary in EXPECTED_RUNTIME_BOUNDARIES
    if boundary.module.startswith("src.tasks.") and boundary.kind == BoundaryKind.HYDRA
)


def _compose_boundary(boundary: RuntimeBoundary, overrides: list[str]) -> DictConfig:
    source = PROJECT_ROOT / Path(*boundary.module.split(".")).with_suffix(".py")
    decorators = [
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "hydra_main"
    ]
    assert len(decorators) == 1
    arguments = {
        keyword.arg: ast.literal_eval(keyword.value)
        for keyword in decorators[0].keywords
        if keyword.arg in {"config_path", "config_name"}
    }
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str((source.parent / arguments["config_path"]).resolve()),
    ):
        return compose(
            config_name=arguments["config_name"],
            overrides=overrides,
            return_hydra_config=True,
        )
