"""The movies of the views that ``tables`` chose: over the video, and on the 3D court.

The rule is in E035.md and was fixed before the first score. Nothing is chosen here. The
prediction is drawn as it was scored, with the teacher beside it, at the scored times.

``--list`` prints the videos that are needed, to fetch only these. CPU only.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import save_json

from ..allmatch.inputs import AllMatchInputs, media, occupied
from ..allmatch.tables import FAILURES_IN, file_of
from ..evaluation.body import Body
from ..evaluation.postprocess import load_prediction
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..training.data import Example
from ..visualization.replay import replay
from .config import NAME, SMOKE
from .data import Views
from .scope import scope_of
from .summary import SHOWN, grid, shown
from .tables import finished, read_runs


def chosen(result: Row) -> dict[str, list[Row]]:
    """By file name, every reason why a view is shown. Each view gets one movie."""
    found: dict[str, list[Row]] = {}
    for part in FAILURES_IN:
        for metric, views in result["sets"][part]["shown"].items():
            for view in views:
                why = dict(set=part, metric=metric, **view)
                found.setdefault(file_of(view), []).append(why)
    return found


def index(reasons: dict[str, list[Row]]) -> str:
    rows = [
        [why["set"], *shown(why["metric"], why)]
        for own in reasons.values()
        for why in own
    ]
    return "\n".join(grid(("集合", *SHOWN), rows))


def draw(
    row: Row,
    data: Views,
    videos: AllMatchInputs,
    prediction: Path,
    body: Body,
    output: Path,
) -> None:
    table = data.source.read(row)
    rgb = videos.decode(row, table)
    if sha256(rgb).hexdigest() != data.frames.record(row)["rgb_sha256"]:
        raise ValueError(f"{row['media']}: not the pixels that the model saw")
    labels = data.teacher.read(row, table)
    e = Example(row, table, labels, (), player_slots=occupied(row))
    found = body(load_prediction(prediction, row["frames"]))
    output.mkdir(parents=True)
    replay(e, rgb, body(e.target()), found, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True, help="output of tables")
    parser.add_argument("--list", action="store_true", help="the videos, and stop")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--root", type=Path, help="the versions")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json_object((args.tables / "tables.json").read_bytes(), "tables")
    reasons = chosen(result)
    if args.list:
        print("\n".join(media(own[0]) for own in reasons.values()))
        return
    if None in (args.run, args.root, args.frames, args.videos, args.output):
        parser.error("all but --list need RUN, ROOT, FRAMES, VIDEOS and OUTPUT")
    torch.set_num_threads(1)
    inputs = args.inputs or args.root / "inputs"
    videos = AllMatchInputs(inputs, args.videos)
    scope = scope_of(SMOKE if result["smoke"] else NAME)
    data = scope.views(args.root, videos, args.frames)
    run = read_runs(args.run, data, scope)[0][0]
    rows = {r["file"]: r for rows in data.scored_rows().values() for r in rows}
    predictions = {file: run.prediction(rows[file]) for file in reasons}
    scored = result["predictions_sha256"][run.name]
    if run.name != result["main"] or any(
        file_sha256(path) != scored[file] for file, path in predictions.items()
    ):
        raise ValueError(f"{args.tables}: not the tables of this run")
    identity = dict(
        smoke=result["smoke"],
        run=run.source,
        tables_sha256=file_sha256(args.tables / "tables.json"),
        views=reasons,
    )
    if finished(args.output, "views.json", identity):
        return
    body, _ = Body.load(args.ckpt, torch.device("cpu"))
    with publish(args.output) as directory:
        for file, path in predictions.items():
            name = file.removesuffix(".npz")
            draw(rows[file], data, videos, path, body, directory / name)
            print(name, flush=True)
        save_json(identity, directory / "views.json")
        (directory / "index.md").write_text(index(reasons))


if __name__ == "__main__":
    main()
