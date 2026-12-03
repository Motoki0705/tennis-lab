"""Observe body-placement diagnostics during the unchanged evaluation replay."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

from src.tennis_scene.evaluation.body_placement.__main__ import main
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementModule


def run(destination, args):
    assert args[:3] == ["replay", "--split", "val"]
    original = BodyPlacementModule.process_with_models

    def record(component, inputs, models):
        result = original(component, inputs, models)
        assert result.players is not None
        diagnostics = result.players.diagnostics
        data = {
            "clip_id": inputs.source.clip_id,
            "reprojection_px": component.reprojection_px
            * inputs.source.pixel_threshold_scale,
            "config": diagnostics["config"],
            "players": {
                identity: {
                    name: result
                    for name, result in player.items()
                    if name
                    in {
                        "gvhmr_yaw_deviation_frames",
                        "gvhmr_boundary_holds",
                        "mesh_reprojection_rejections",
                        "mesh_reprojection_heading_rejections",
                        "mesh_reprojection_excluded_camera",
                    }
                }
                for identity, player in diagnostics["players"].items()
            },
        }
        clip_name = Path(inputs.source.clip_id).name
        with (destination / f"{clip_name}.json").open("x") as file:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")
        return result

    with patch.object(BodyPlacementModule, "process_with_models", record):
        main(args)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(strict=True), sys.argv[2:])
