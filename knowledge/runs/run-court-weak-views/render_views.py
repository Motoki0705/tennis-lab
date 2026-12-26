"""Plan and render new views where the pool has none: far, like the Meiji cameras.

``plan`` proposes short camera moves next to captured cameras (``capture_local``) and
keeps those whose middle view is close to a Meiji camera and at least ``--min-distance``
from the court. ``render`` draws the frozen plan through the training queue.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from allocate import distance_to_cameras
from views import record_view

from src.synthetic_data_generation.dataset.court.scale.core import (
    GeometryRecipe,
    QualityPolicy,
    TrajectoryMethod,
)
from src.synthetic_data_generation.dataset.court.scale.planning import (
    candidate_plan_header,
    iter_trajectory_plans,
)
from src.synthetic_data_generation.dataset.court.scale.publication import (
    execute_request,
    freeze_request,
    read_json,
    write_content,
)
from src.synthetic_data_generation.dataset.court.scale.runtime import (
    LocalNHTRenderer,
    load_scene_inputs,
    renderer_fingerprint,
)
from src.utils.io import write_json_atomic

# Captured cameras stand on the edge of the filmed area, so the curve may use the edge
# itself and leave it by 5 % of the distance to the middle.
RECIPE = GeometryRecipe(
    hull_expansion_percent=5.0, hull_margin_m=0.0, hfov_degrees=(80.0, 85.0, 90.0),
    base_step_m=1.0, minimum_points=16, width=959, height=539,
)  # fmt: skip
QUALITY = QualityPolicy(
    schema="court_scale_quality_policy_v1",
    minimum_target_visible_kp=None, maximum_roi_hole_fraction=None,
)  # fmt: skip
CLOSE = 1.5  # in the units of allocate.VIEW_SCALE


def plan_scene(job: tuple[Path, str, list[dict[str, Any]], int, int, int, float]):
    root, scene, cameras, cycles, groups_wanted, seed, min_distance = job
    inputs = load_scene_inputs(root / scene, replay=False)
    arguments = {
        "scene_id": scene, "method": TrajectoryMethod.CAPTURE_LOCAL, "recipe": RECIPE,
        "seed": seed, "trajectory_count": cycles * len(inputs["cameras"]),
        "density_level": 0, "cameras": inputs["cameras"], "layout": inputs["layout"],
    }  # fmt: skip
    close = defaultdict(list)
    for group in iter_trajectory_plans(**arguments):
        usable = [s for s in group["samples"] if not s["reasons"]]
        if not usable:
            continue
        view = record_view(usable[len(usable) // 2])
        gap = float(distance_to_cameras([view], cameras)[0])
        if gap <= CLOSE and view["distance"] >= min_distance:
            close[group["provenance"]["anchor_id"]].append((gap, view, group))
    # Take every captured camera once before using any of them again.
    ordered = [
        entry
        for turn in range(cycles)
        for entries in close.values()
        for entry in entries[turn : turn + 1]
    ]
    chosen = ordered[:groups_wanted]
    header = candidate_plan_header(**{**arguments, "trajectory_count": len(chosen)})
    views = [
        {"gap": gap, **{k: v for k, v in view.items() if k != "uv"}}
        for gap, view, _ in chosen
    ]
    return (
        header,
        [group for _, _, group in chosen],
        views,
        inputs["asset"],
        len(ordered),
    )


def plan(args: argparse.Namespace) -> None:
    meiji = json.loads(args.meiji_views.read_text())
    cameras = list({row["camera"]: row for row in meiji}.values())
    wanted = dict(text.split("=") for text in args.groups)
    jobs = [
        (args.scenes_root, scene, cameras, args.cycles, int(count), args.seed, args.min_distance)
        for scene, count in wanted.items()
    ]  # fmt: skip
    args.output.mkdir(parents=True)
    plans, assets, report = [], [], {}
    with ProcessPoolExecutor(len(jobs)) as executor:
        for header, groups, views, asset, available in executor.map(plan_scene, jobs):
            references = []
            for group in groups:
                path, sha = write_content(args.output, "curves", group)
                references.append(
                    {
                        "trajectory_id": group["trajectory_id"],
                        "path": path,
                        "sha256": sha,
                    }
                )
            plans.append(
                {
                    **header,
                    "trajectory_storage": "curve_files_v1",
                    "trajectory_group_refs": references,
                }
            )
            assets.append(asset)
            report[header["scene_id"]] = {
                "available": available, "chosen": len(groups),
                "images": sum(not s["reasons"] for g in groups for s in g["samples"]),
                "courts": Counter(v["court"] for v in views), "views": views,
            }  # fmt: skip
    request = freeze_request(
        args.output,
        plans=plans,
        assets=assets,
        quality=QUALITY,
        renderer=renderer_fingerprint(),
    )
    write_json_atomic(
        args.output / "selection.json", {"request": str(request), "scenes": report}
    )
    for scene, row in report.items():
        distances = sorted(v["distance"] for v in row["views"])
        print(
            scene,
            {k: v for k, v in row.items() if k != "views"},
            distances[0],
            distances[-1],
        )
    print(request)


def render(args: argparse.Namespace) -> None:
    request = Path(read_json(args.output / "selection.json")["request"])
    backend = LocalNHTRenderer(
        args.output, fingerprint=read_json(request)["renderer"], batch_size=4
    )
    print("published", execute_request(args.output, request, backend), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("plan")
    first.add_argument("--scenes-root", type=Path, required=True)
    first.add_argument("--meiji-views", type=Path, required=True)
    first.add_argument("--groups", nargs="+", required=True, metavar="SCENE=COUNT")
    first.add_argument("--cycles", type=int, required=True)
    first.add_argument("--seed", type=int, required=True)
    first.add_argument("--min-distance", type=float, required=True)
    second = commands.add_parser("render")
    for command in (first, second):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    (plan if args.command == "plan" else render)(args)


if __name__ == "__main__":
    main()
