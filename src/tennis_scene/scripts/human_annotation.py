"""Register a match, sync cameras, select rally intervals and enter scores.

python -m src.tennis_scene.scripts.human_annotation match_id=match_001
"""

from __future__ import annotations

from omegaconf import DictConfig

from src.tennis_scene.configuration.human_annotation import (
    validate_human_annotation_boundary,
)
from src.utils.hydra import hydra_main, register_boundary_validator

_BOUNDARY = "tennis_scene.human_annotation"
register_boundary_validator(_BOUNDARY, validate_human_annotation_boundary)


@hydra_main(
    version_base="1.3",
    config_path="../configs",
    config_name="human_annotation",
    validation_boundary=_BOUNDARY,
)
def main(cfg: DictConfig) -> int:
    """Validate the full GUI boundary, then load or create one project."""
    from src.tennis_scene.configuration.human_annotation import (
        parse_human_annotation_config,
    )
    from src.tennis_scene.human_annotation.initialization import load_or_create_project
    from src.tennis_scene.human_annotation.web.app import create_app
    from src.tennis_scene.human_annotation.web.server import (
        PortUnavailable,
        reserve_port,
        serve,
    )

    runtime = parse_human_annotation_config(cfg)
    # Take the port first: a launch that cannot be opened registers nothing.
    try:
        listener = reserve_port(
            runtime.gui.port, editing=runtime.export.layout.match_json
        )
    except PortUnavailable as error:
        raise SystemExit(f"\n{error}\n") from error
    with listener:
        project, notice = load_or_create_project(runtime)
        serve(create_app(runtime, project, startup_notice=notice), listener)
    return 0


if __name__ == "__main__":
    main()
