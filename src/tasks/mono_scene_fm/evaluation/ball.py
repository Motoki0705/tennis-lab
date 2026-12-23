"""E012 seed-0 control and paired ball errors, including older saved predictions."""

import argparse
from pathlib import Path

from src.utils.io import save_json

from ..features.inputs import Row, VideoInputs
from ..training.data import Dataset, load_dataset
from .compare import BOOTSTRAP_SEED, REPLICATES, paired
from .geometry import on_ball_ray, read_run
from .metrics import avg, ball_axes, distance, reprojection
from .report import aggregate

PAIRS = (
    ("e012a-fm", "e009k"),
    ("e012b-fm", "e012a-fm"),
    ("e012b-diffusion", "e010b-diffusion"),
    ("e012c-fm", "e012b-fm"),
    ("e012b-fm", "e010c-fm"),
)


def compare(data: Dataset, k: Path, runs: list[Path]) -> Row:
    roots = {"e009k": k}
    if runs:
        expected = {name for pair in PAIRS for name in pair} - roots.keys()
        if len(runs) != len(expected) or {root.name for root in runs} != expected:
            raise ValueError("Supply all six comparison directories or k alone")
        roots.update({root.name: root for root in runs})
    reports = {}
    for name, root in roots.items():
        predictions = read_run(data, name, root, ball=True)
        for method in [name, "ray"] if name == "e009k" else [name]:
            rows = []
            for e in data.val:
                if e.row["split"] != "val" or e.ball_2d is None:
                    raise ValueError("Expected validation inputs with detections")
                camera = e.camera()
                p = predictions[e.name]
                if method == "ray":
                    p = on_ball_ray(camera, e.ball_2d.numpy(), p)
                valid = e.teacher["ball_weight"] > 0
                t = e.teacher["ball_3d"]
                metrics = dict(
                    ball_m=avg(distance(p, t)[valid]),
                    **reprojection(camera, p, t, valid, "ball"),
                    **ball_axes(camera, p, t, valid),
                )
                rows.append(
                    dict(clip=e.row["clip"], camera=e.row["camera"], metrics=metrics)
                )
            reports[method] = aggregate(rows)
    pairs = [("ray", "e009k"), *(PAIRS if runs else ())]
    return dict(
        dataset=data.identity,
        seed=0,
        generation_weights="ema",
        replicates=REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED,
        reports=reports,
        comparisons={
            f"{a} minus {b}": paired(reports[a]["clips"], reports[b]["clips"])
            for a, b in pairs
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--e009k", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", type=Path, default=[])
    args = parser.parse_args()
    source = VideoInputs(args.data)
    data = load_dataset(
        source,
        (),
        source.inputs.parent / "teacher",
        smoke=False,
        skeleton=True,
        ball_2d=True,
    )
    save_json(compare(data, args.e009k, args.runs), args.output)
