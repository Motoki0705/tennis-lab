"""Browse an EXISTING Human Annotation project without edits, sync jobs or exports.

python -m src.tennis_scene.human_annotation --data-root /path/to/data \
    --match-id match_001 --port 8904
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from omegaconf import DictConfig, OmegaConf

from src.tennis_scene.configuration.human_annotation import (
    parse_human_annotation_config,
)
from src.tennis_scene.human_annotation.review import load_review_project
from src.tennis_scene.human_annotation.web.app import create_app
from src.tennis_scene.human_annotation.web.server import (
    PortUnavailable,
    reserve_port,
    serve,
)
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.paths import PROJECT_ROOT

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.human_annotation_review",
    fields=(
        BoundaryPathField(
            "data_root", PathRole.DATA, PathDirection.INPUT, PathKind.DIRECTORY,
            must_exist=True, allow_role_root=True,
        ),
    ),
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="既存data root（tennis_multiviewを含む）",
    )
    parser.add_argument(
        "--match-id", required=True, help="match_NNN 形式の試合ID"
    )
    parser.add_argument("--port", type=int, default=8904)
    args = parser.parse_args(argv)
    data_root = args.data_root.expanduser().resolve()
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=data_root,
        checkpoint_root=data_root,
        artifact_root=data_root,
        output_root=data_root,
        cache_root=data_root,
        external_asset_root=data_root,
    )
    PATH_BOUNDARY.validate({"data_root": data_root}, resolver=PathResolver(roots))
    cfg = OmegaConf.load(PROJECT_ROOT / "src/tennis_scene/configs/human_annotation.yaml")
    if not isinstance(cfg, DictConfig):
        raise TypeError("human_annotation config must be a mapping")
    del cfg["defaults"]
    del cfg["hydra"]
    cfg.paths = {key: str(value) for key, value in roots.as_mapping().items()}
    cfg.match_id = args.match_id
    cfg.gui.port = args.port
    runtime = parse_human_annotation_config(cfg)
    project = load_review_project(runtime)
    cv2.setNumThreads(2)
    try:
        listener = reserve_port(runtime.gui.port)
    except PortUnavailable as error:
        raise SystemExit(f"\n{error}\n") from error
    with listener:
        serve(create_app(runtime, project, read_only=True), listener)


if __name__ == "__main__":
    main()
