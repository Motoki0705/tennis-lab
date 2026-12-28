"""The scores of the run on all matches, from its saved predictions. CPU only.

The predictions of ``evaluate-group allmatch-v1`` are corrected by the post2 of E033 and
scored with the functions of ``evaluation.common``, before beside after. The labels of a
view are read once, after every prediction of it is fixed.

The four sets have tables of their own and are never averaged: the validation views of
match_001, all of match_006, and its two halves. No match that trained the run is scored.

``--reference`` puts saved predictions of E029 beside the run, on match_001 alone. They
get the same labels and times. Nothing is trained or generated again.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..configuration.experiments import E034, experiments
from ..evaluation import common
from ..evaluation.body import Motion
from ..evaluation.common import (
    STAGES,
    Clips,
    ball_groups,
    collect,
    coverage,
    measure,
    over_rallies,
    summed,
)
from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES, interval95
from ..evaluation.metrics import PRIMARY, avg, distance
from ..evaluation.postprocess import load_prediction
from ..features.inputs import Row, VideoInputs
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from ..models.transformer import PlayerSlots
from ..postprocess import Post2
from ..postprocess.ankles import WEIGHTS_SHA
from ..skeleton.store import Skeleton, SkeletonStore
from ..training.data import Example
from .balls import AllMatchBalls
from .contacts import Contacts
from .data import HELD_OUT, AllMatch
from .earlier import same_film
from .inputs import RECORDINGS, ROLES, AllMatchInputs, recording_of
from .score import names
from .skeletons import pose_of

MATCH001 = "match_001"
FIRST, ADDED = f"{HELD_OUT} first 23 clips", f"{HELD_OUT} added 14 clips"
SETS = (MATCH001, HELD_OUT, FIRST, ADDED)
REFERENCES = ("e029-vjepa-comb", "e029-vjepa-comb-43")
# E034.md fixed the failures to show before the run: after post2, three views each.
FAILURES_IN = (MATCH001, HELD_OUT)
FAILURES = 3  # views of every main error, and times of each of them
APART = 15  # times of 30 Hz, at least, between two listed ones of an object
NOTES = dict(
    match_006=(
        "match_006 は、学習に使う match_004・005・007 と同じ日・同じ設置で撮った。未学習の試合だが、"
        "未知の撮影環境ではない。"
    ),
    halves=(
        "match_006 の前半23クリップ（69視点）の映像は、球の検出器（i935・a1024 の重み）の学習に使った。"
        "追加の14クリップ（42視点）は、検出器の学習にも使っていない。"
    ),
    match_001=(
        "match_001 の val は、採用版の教師の eval_* の時刻と校正で採点した。以前の報告の値とは教師と"
        "時刻が違うので、直接には比べない。"
    ),
    post2=(
        "post2 の重みは match_001 の train、係数と a1024 を使うことは match_001 の val で決めた。"
    ),
    names=(
        "選手の名前は、正解を見て視点ごとに1つの並びに合わせてから採点する。並べ替えた数と、クリップの"
        "途中の入れ替わりは names にある。"
    ),
    contacts=(
        "打点・バウンドの出どころは、match_001 が人の確認を経た注釈、match_006 の前半が球の3Dからの計算、"
        "追加の14クリップが AI の注釈。集合の間で比べない。"
    ),
    rallies=(
        "区間は、クリップごとに視点を平均し、クリップを1万回再抽出した平均の 2.5〜97.5%。学習 seed や"
        "試合の選び方のばらつきは含まない。その時刻を持つクリップだけで計算し、数は rallies にある。"
    ),
)
REFERENCE_NOTE = (
    "E029 は参考。同じ教師・同じ時刻で採点したが、match_001 だけを旧教師と旧校正で学習し、生成と post2 にも"
    "旧校正のカメラと骨格を使った。差には、データと更新数のほかに、教師と校正の違いも入る。"
)


@dataclass(frozen=True)
class Run:
    name: str
    seed: int
    directory: Path
    source: Row

    def prediction(self, row: Row) -> Path:
        name = HELD_OUT if row["match"] == HELD_OUT else MATCH001
        path: Path = self.directory / name / "predictions" / row["file"]
        return path


@dataclass(frozen=True)
class Given:
    """What post2 reads beside a prediction: the inputs that the model was given."""

    camera: PinholeCamera
    pose: Skeleton
    slots: PlayerSlots | None


class FirstInputs:
    """match_001 with its first calibration, as the runs of E029 read it."""

    def __init__(self, source: VideoInputs, skeletons: Path):
        self.source = source
        self.poses = SkeletonStore(source, skeletons)
        self.rows = {
            (f"{MATCH001}-{r['clip']}", r["camera"]): r
            for r in source.rows
            if r["split"] == "val"
        }

    def given(self, row: Row, table: Arrays) -> tuple[Row, Given]:
        old = self.rows[row["clip"], row["camera"]]
        before = same_film(self.source, old, row, table)
        camera = Example(old, before, {}, ()).camera()
        return old, Given(camera, self.poses.read(old, before), None)


def sets_of(row: Row) -> tuple[str, ...]:
    if row["match"] != HELD_OUT:
        return (MATCH001,)
    return HELD_OUT, FIRST if recording_of(row["clip"]) in RECORDINGS else ADDED


def require_views(directory: Path, expected: Iterable[str]) -> None:
    files = set(expected)
    if {p.name for p in directory.glob("*.npz")} != files:
        raise ValueError(f"{directory}: expected its {len(files)} views")


def read_run(directory: Path, data: AllMatch) -> Run:
    """The run of ``evaluate-group allmatch-v1``, generated from the versions of ``data``."""
    summary = json_object((directory / "summary.json").read_bytes(), "summary")
    if summary["experiment"] != E034:
        raise ValueError(f"Expected {E034}, not {summary['experiment']}")
    listed = json.loads(experiments()[E034].model_dump_json())
    config = dict(summary["config"])
    # The features get their revision and size from the manifests.
    if {k: v for k, v in config.items() if k != "features"} != {
        k: v for k, v in listed.items() if k != "features"
    } or [f["version"] for f in config["features"]] != [
        f["version"] for f in listed["features"]
    ]:
        raise ValueError(f"{directory}: other settings than those of {E034}")
    versions = dict(
        inputs_sha256=data.source.manifest_sha,
        skeleton_sha256=data.skeletons.sha256,
        ball_sha256=data.balls.sha256,
        teacher_sha256=data.teacher.sha256,
    )
    if (
        any(summary["dataset"][k] != v for k, v in versions.items())
        or summary["generation_weights"] != "ema"
    ):
        raise ValueError(f"{directory}: other versions or weights")
    for part, rows in data.scored_rows().items():
        require_views(directory / part / "predictions", (r["file"] for r in rows))
    source = dict(
        experiment=E034,
        run=summary["source_run"],
        checkpoint=summary["source_sha256"],
        training_commit=summary["training_commit"],
        updates=config["updates"],
        examples_seen=config["updates"] / ROLES["train"],
        features=summary["dataset"]["features"],
        config=config,
    )
    return Run(E034, config["seed"], directory, source)


def read_reference(directory: Path, run: Run, first: FirstInputs) -> Run:
    """An evaluation of E029 on the same video features, by the reader of E033."""
    summary = json_object((directory / "summary.json").read_bytes(), "summary")
    name = summary["experiment"]
    if name not in REFERENCES:
        raise ValueError(f"Expected one of {REFERENCES}, not {name}")
    found = common.read_run(directory, {})
    (version,) = (f["version"] for f in found.source["config"]["features"])
    if (
        found.source["features_sha256"]
        != run.source["features"][version]["manifest_sha256"]
    ):
        raise ValueError(f"{directory}: other video features")
    require_views(found.predictions, (r["file"] for r in first.rows.values()))
    return Run(name, found.seed, found.predictions, found.source)


def worst_times(e: Example, truth: Motion, prediction: Motion) -> dict[str, list[Row]]:
    """The times with the largest main errors. ``prediction`` has the teacher's order."""
    ball = e.teacher["ball_weight"][:, None] > 0
    posed = e.teacher["player_smpl_valid"]
    errors = dict(
        ball_m=(distance(prediction.ball, truth.ball)[:, None], ball),
        pelvis_m=(distance(prediction.pelvis, truth.pelvis), posed),
        mpjpe_mm=(
            distance(prediction.relative, truth.relative).mean(-1) * 1000,
            posed,
        ),
    )
    groups = ball_groups(e)
    result: dict[str, list[Row]] = {}
    for metric, (values, labelled) in errors.items():
        left = np.where(labelled, values, -np.inf)
        found = result[metric] = []
        while len(found) < FAILURES and left.max() > -np.inf:
            i, slot = map(int, np.unravel_index(left.argmax(), left.shape))
            left[max(0, i - APART + 1) : i + APART, slot] = -np.inf
            time: Row = dict(
                error=float(values[i, slot]),
                time=i,  # of the 30 Hz arrays
                frame=int(e.table["frame"][i]),  # of the video of this camera
            )
            if metric == "ball_m":
                time["groups"] = [name for name in groups if groups[name][i]]
            else:
                time["player"] = slot
            found.append(time)
    return result


def score_view(
    row: Row,
    run: Run,
    references: Sequence[Run],
    data: AllMatch,
    first: FirstInputs | None,
    corrections: AllMatchBalls,
    contacts: Contacts,
    post: Post2,
    output: Path,
) -> tuple[list[Row], Row]:
    if row["split"] != "val":
        raise ValueError("Only views that train nothing are scored")
    table = data.source.read(row)
    pose, slots = pose_of(data.skeletons.arrays(row, table), table)
    # Doubles take the path of E033, which knows no slots.
    occupied = None if all(slots) else slots
    own = Given(Example(row, table, {}, ()).camera(), pose, occupied)
    given = [(run, run.prediction(row), own)]
    if first is not None and row["match"] == MATCH001:
        old, before = first.given(row, table)
        given += [(r, r.directory / old["file"], before) for r in references]
    detector = corrections.read(row, table).numpy()
    fixed: list[tuple[Run, dict[str, Motion]]] = []
    for scored, path, read in given:
        raw = load_prediction(path, row["frames"])
        refined, motion = post(raw, read.camera, read.pose, detector, read.slots)
        np.savez(output / scored.name / row["file"], **refined.arrays())
        fixed.append((scored, dict(raw=post.body(raw), post2=motion)))

    # The labels are read only after every prediction has been fixed.
    labels = data.teacher.read(row, table, slots) | contacts.arrays(row["clip"])
    points = data.balls.read(row, table)
    e = Example(row, table, labels, (), ball_2d=points, player_slots=slots)
    truth = post.body(e.target())
    rows = []
    for scored, stages in fixed:
        for stage in STAGES:
            found = measure(e, truth, stages[stage], groups=True)
            ordered = stages[stage].ordered(found["order"])
            rows.append(
                dict(
                    teacher_sha256=data.teacher.sha256,
                    condition=scored.name,
                    seed=scored.seed,
                    stage=stage,
                    **found,
                    worst=worst_times(e, truth, ordered),
                )
            )
    return rows, dict(clip=row["clip"], groups=coverage(e))


def over_clips(clips: Clips) -> Row:
    """As ``over_rallies``, of one run alone."""
    result = {}
    for key in sorted({key for row in clips.values() for key in row}):
        values = [clips[clip][key] for clip in sorted(clips)]
        x = np.array([v for v in values if v is not None], np.float64)
        result[key] = dict(
            rallies=len(x), mean=avg(x), ci95=interval95(x) if len(x) > 1 else None
        )
    return result


def table(rows: list[Row], cover: list[Row], records: Mapping[str, Row]) -> Row:
    """All numbers of one set."""
    result: Row = dict(coverage=summed(cover), scores={}, strata={}, differences={})
    for stage in STAGES:
        for field, key in (("metrics", "scores"), ("strata", "strata")):
            runs = {
                name: clips
                for name, by_seed in collect(rows, stage, field).items()
                for clips in by_seed.values()
            }
            result[key][stage] = {n: over_clips(clips) for n, clips in runs.items()}
            result["differences"].setdefault(stage, {})[field] = {
                f"{E034} minus {name}": over_rallies(runs[E034], clips)
                for name, clips in runs.items()
                if name != E034
            }
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[f"{row['condition']} {row['stage']}"].append(row)
    result["names"] = {name: names(own, records) for name, own in groups.items()}
    return result


def failures(rows: Iterable[Row]) -> dict[str, list[Row]]:
    """The views with the largest main errors of the run after post2, the largest first."""
    own = [r for r in rows if (r["condition"], r["stage"]) == (E034, "post2")]
    result = {}
    for metric in PRIMARY:
        scored = [r for r in own if r["metrics"][metric] is not None]
        scored.sort(key=lambda r: -float(r["metrics"][metric]))
        result[metric] = [
            dict(
                clip=r["clip"],
                camera=r["camera"],
                error=r["metrics"][metric],
                times=r["worst"][metric],
            )
            for r in scored[:FAILURES]
        ]
    return result


def report(
    rows: Sequence[Row],
    cover: Mapping[str, Row],
    views: Mapping[str, Row],
    records: Mapping[str, Row],
) -> Row:
    """``cover`` and ``views`` are by file name. Every set has its own tables."""

    def key(row: Row) -> str:
        return f"{row['clip']}-{row['camera']}.npz"

    sets = {}
    for name in SETS:
        files = {f for f, r in views.items() if name in sets_of(r)}
        if not files:
            continue
        own = [r for r in rows if key(r) in files]
        found = table(own, [cover[f] for f in views if f in files], records)
        if name in FAILURES_IN:
            found["failures"] = failures(own)
        sets[name] = dict(views=len(files), **found)
    notes = dict(NOTES)
    if any(r["condition"] != E034 for r in rows):
        notes["reference"] = REFERENCE_NOTE
    return dict(notes=notes, sets=sets)


def lines(result: Row) -> list[str]:
    """The main errors with their intervals, before beside after post2, and failures."""

    def number(cell: Row) -> str:
        if cell["mean"] is None:
            return "-"
        span = cell["ci95"]
        text = f"{cell['mean']:.3f}"
        return text if span is None else f"{text} [{span[0]:.3f}, {span[1]:.3f}]"

    def beside(stages: Mapping[str, Row]) -> str:
        return " | ".join(
            f"{stage} {', '.join(number(cells[k]) for k in PRIMARY)}"
            for stage, cells in stages.items()
        )

    text = [", ".join(PRIMARY)]
    for name, found in result["sets"].items():
        text.append(f"{name}: {found['views']} views")
        for run in found["scores"]["raw"]:
            stages = {s: found["scores"][s][run] for s in STAGES}
            text.append(f"  {run}: {beside(stages)}")
        for item in found["differences"]["raw"]["metrics"]:
            stages = {s: found["differences"][s]["metrics"][item] for s in STAGES}
            text.append(f"  {item}: {beside(stages)}")
        for metric, listed in found.get("failures", {}).items():
            for view in listed:
                times = ", ".join(
                    f"{t['error']:.3f} at frame {t['frame']}" for t in view["times"]
                )
                text.append(
                    f"  largest {metric} after post2: {view['clip']}-{view['camera']} "
                    f"{view['error']:.3f} ({times})"
                )
    return [*text, *result["notes"].values()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="the versions")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="ankles of post2")
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument(
        "--reference", type=Path, nargs="+", default=[], help="evaluations of E029"
    )
    parser.add_argument("--data", type=Path, help="with --reference: its inputs")
    parser.add_argument("--skeletons", type=Path, help="with --reference: m001 v2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        len({bool(args.reference), args.data is not None, args.skeletons is not None})
        > 1
    ):
        parser.error("--reference, --data and --skeletons belong together")
    torch.set_num_threads(1)
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = AllMatch(args.root, source)
    corrections = AllMatchBalls(source, args.root / "balls-a1024", "a1024")
    contacts = Contacts(args.contacts, source)
    run = read_run(args.run, data)
    first, references = None, []
    if args.reference:
        first = FirstInputs(VideoInputs(args.data), args.skeletons)
        references = [read_reference(d, run, first) for d in args.reference]
    runs = [run, *references]
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("Expected distinct runs")
    views = {r["file"]: r for rows in data.scored_rows().values() for r in rows}
    missing = views.keys() - corrections.records.keys()
    if missing:
        raise ValueError(f"No a1024 points for {len(missing)} of {len(views)} views")
    post = Post2(args.ckpt, args.weights)
    rows: list[Row] = []
    cover: dict[str, Row] = {}
    with publish(args.output) as directory:
        for item in runs:
            (directory / "post2" / item.name).mkdir(parents=True)
        for file, row in views.items():
            found, cover[file] = score_view(
                row,
                run,
                references,
                data,
                first,
                corrections,
                contacts,
                post,
                directory / "post2",
            )
            rows.extend(found)
            print(file, flush=True)
        result = dict(
            generation_seed=0,
            replicates=REPLICATES,
            bootstrap_seed=BOOTSTRAP_SEED,
            runs={r.name: r.source for r in runs},
            predictions_sha256={
                f: file_sha256(run.prediction(v)) for f, v in views.items()
            },
            references_sha256={
                r.name: {
                    p.name: file_sha256(p) for p in sorted(r.directory.glob("*.npz"))
                }
                for r in references
            },
            inputs_sha256=source.manifest_sha,
            skeleton_sha256=data.skeletons.sha256,
            ball_sha256=data.balls.sha256,
            correction_sha256=corrections.sha256,
            teacher_sha256=data.teacher.sha256,
            contacts_sha256=contacts.sha256,
            weights_sha256=WEIGHTS_SHA,
            body_sha256=post.body_sha256,
            code_sha256=file_sha256(Path(__file__)),
            **report(rows, cover, views, data.teacher.records),
        )
        save_json(rows, directory / "views.json")
        save_json(result, directory / "tables.json")
    print("\n".join(lines(result)))


if __name__ == "__main__":
    main()
