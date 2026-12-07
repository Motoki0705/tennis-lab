"""Register a match, sync cameras, select rally intervals and enter scores.

python -m src.tennis_scene.scripts.human_annotation match_id=match_001
"""

from __future__ import annotations

import logging

from omegaconf import DictConfig

from src.tennis_scene.configuration.human_annotation import (
    validate_human_annotation_boundary,
)
from src.utils.hydra import hydra_main, register_boundary_validator

LOGGER = logging.getLogger(__name__)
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
    import uvicorn

    from src.tennis_scene.configuration.human_annotation import (
        parse_human_annotation_config,
    )
    from src.tennis_scene.human_annotation.initialization import load_or_create_project
    from src.tennis_scene.human_annotation.web.app import create_app

    runtime = parse_human_annotation_config(cfg)
    project, notice = load_or_create_project(runtime)
    app = create_app(runtime, project, startup_notice=notice)
    LOGGER.info("Open http://127.0.0.1:%s in your browser", runtime.gui.port)
    uvicorn.run(app, host="127.0.0.1", port=runtime.gui.port)
    return 0


if __name__ == "__main__":
    main()
