"""The scores of the run on all matches, from its saved predictions. CPU only.

The predictions of ``evaluate-group allmatch-v1`` are scored as they are, with the
functions of ``evaluation.common``. The model saw the video alone, so nothing that reads
2D detections comes after it either. The labels of a view are read once, after every
prediction of it is fixed.

The four sets have tables of their own and are never averaged: the validation views of
match_001, all of match_006, and its two halves. No match that trained the run is scored.

``--reference`` puts saved predictions beside the run, on match_001 alone: E005, which
also saw the video alone, and E029, before and after its post2. They get the same labels
and times. Nothing is trained or generated again.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import save_json

from ..ball.audit import TEACHER
from ..ball.store import DP_VERSION, BallStore
from ..configuration.experiments import E034, VIDEO_ALONE, experiments
from ..evaluation import common
from ..evaluation.body import Body, Motion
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
from ..evaluation.metrics import PRIMARY, Metrics, avg, distance
from ..evaluation.postprocess import load_prediction
from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.dataset import example_name, publish
from ..generate_dataset.inputs import Arrays
from ..postprocess import Post2
from ..postprocess.ankles import WEIGHTS_SHA
from ..skeleton.store import MANIFEST_SHA as SKELETON_SHA
from ..skeleton.store import SkeletonStore
from ..training.data import Example
from .contacts import Contacts
from .data import HELD_OUT, MODEL_INPUTS, AllMatch
from .earlier import same_film
from .inputs import RECORDINGS, ROLES, AllMatchInputs, occupied, recording_of
from .score import names

MATCH001 = "match_001"
FIRST, ADDED = f"{HELD_OUT} first 23 clips", f"{HELD_OUT} added 14 clips"
SETS = (MATCH001, HELD_OUT, FIRST, ADDED)
CORRECTED = ("e029-vjepa-comb", "e029-vjepa-comb-43")  # by post2, E005 is not
# E034.md fixed the failures to show before the run: three views each.
FAILURES_IN = (MATCH001, HELD_OUT)
FAILURES = 3  # views of every main error, and times of each of them
APART = 15  # times of 30 Hz, at least, between two listed ones of an object
NOTES = dict(
    match_006=(
        "match_006 は、学習に使う match_004・005・007 と同じ日・同じ設置で撮った。未学習の試合だが、"
        "未知の撮影環境ではない。"
    ),
    halves=(
        "match_006 の前半23クリップ（69視点）の映像は、球の検出器の学習に使った。追加の14クリップ"
        "（42視点）は使っていない。このモデルは球の検出を読まないので、入力には影響しない。"
    ),
    match_001=(
        "match_001 の val は、採用版の教師の eval_* の時刻と校正で採点した。以前の報告の値とは教師と"
        "時刻が違うので、直接には比べない。"
    ),
    inputs=(
        "モデルの入力は映像と、シングルスかダブルスかだけ。2D検出もカメラも読まず、予測は補正せずに採点する。"
    ),
    names=(
        "ダブルスでは、正解を見て、側ごとにクリップで1つの並びを選んでから採点する。並べ替えた側の数と、"
        "近い並びがクリップの途中で替わった回数（2人分で数える）は names にある。"
    ),
    contacts=(
        "打点・バウンドの出どころは、match_001 と match_006 の追加の14クリップが AI の注釈、match_006 の"
        "前半が球の3Dからの計算。どれも、人が時刻を確かめた記録はない。集合の間で比べない。"
    ),
    rallies=(
        "区間は、クリップごとに視点を平均し、クリップを1万回再抽出した平均の 2.5〜97.5%。学習 seed や"
        "試合の選び方のばらつきは含まない。その時刻を持つクリップだけで計算し、数は rallies にある。"
    ),
)
REFERENCE_NOTE = (
    "E005 と E029 は参考。同じ教師・同じ時刻で採点したが、どちらも match_001 だけを旧教師と旧校正で学習した。"
    "E005 の入力は同じ映像だけで、FK の損失がない。E029 は選手と球の2D検出とカメラも読み、post2 にも使う。"
    "post2 の係数はこの val で決めた。差には、データ・更新数・教師・校正の違いが全部入る。"
    "1例あたりの学習の回数も違い（E005・E029 は約170回、E034 は約78回）、試合の多さと回数の少なさは分けられない。"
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


class ContactTimes(Protocol):
    def arrays(self, clip: str) -> Arrays: ...


# The stages of a run for one view. Its predictions are fixed before the labels are read.
Fixed = tuple[Run, dict[str, Motion]]
More = Callable[[Example, Motion, Motion], tuple[Metrics, Row]]


class References:
    """match_001 as the earlier runs saw it: its first calibration and its detections."""

    def __init__(self, source: VideoInputs, skeletons: Path, balls: Path, post: Post2):
        self.source, self.post = source, post
        self.poses = SkeletonStore(source, skeletons)
        self.balls = BallStore(source, balls, version=DP_VERSION)
        self.rows = {
            (f"{MATCH001}-{r['clip']}", r["camera"]): r
            for r in source.rows
            if r["split"] == "val"
        }

    def motions(self, run: Run, row: Row, table: Arrays) -> dict[str, Motion]:
        """The stages of ``run`` for this view, E005 without a correction."""
        old = self.rows[row["clip"], row["camera"]]
        raw = load_prediction(run.directory / old["file"], old["frames"])
        found = dict(raw=self.post.body(raw))
        if run.name != VIDEO_ALONE:
            before = same_film(self.source, old, row, table)
            camera = Example(old, before, {}, ()).camera()
            detector = self.balls.read(old, before).numpy()
            _, found["post2"] = self.post(
                raw, camera, self.poses.read(old, before), detector
            )
        return found


def sets_of(row: Row) -> tuple[str, ...]:
    if row["match"] != HELD_OUT:
        return (MATCH001,)
    return HELD_OUT, FIRST if recording_of(row["clip"]) in RECORDINGS else ADDED


def file_of(row: Row) -> str:
    name: str = example_name(row["clip"], row["camera"])
    return name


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
        teacher_sha256=data.teacher.sha256,
        model_inputs=MODEL_INPUTS,
    )
    if (
        any(summary["dataset"].get(k) != v for k, v in versions.items())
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


def read_video_alone(directory: Path, summary: Row) -> Run:
    """E005, whose input versions E029 also had. It read none of their detections."""
    config, dataset = summary["config"], summary["dataset"]
    if (
        config["seed"] != experiments()[VIDEO_ALONE].seed
        or dataset["inputs_sha256"] != INPUT_SHA
        or dataset["teacher_sha256"] != TEACHER
        or config["skeleton"]
        or config["ball_2d"]
        or dataset.keys() & {"skeleton_sha256", "ball_sha256"}
        or summary["generation_weights"] != "ema"
    ):
        raise ValueError(f"{directory}: other seed, teacher, inputs or weights")
    source = dict(
        experiment=VIDEO_ALONE,
        features_sha256=dataset["feature_manifest_sha256"],
        run=summary["source_run"],
        checkpoint=summary["source_sha256"],
        config=config,
    )
    return Run(VIDEO_ALONE, config["seed"], directory / "predictions", source)


def read_reference(directory: Path, references: References) -> Run:
    """An evaluation of E005 or E029. The features are for the caller to compare."""
    summary = json_object((directory / "summary.json").read_bytes(), "summary")
    name = summary["experiment"]
    if name == VIDEO_ALONE:
        found = read_video_alone(directory, summary)
    elif name in CORRECTED:
        old = common.read_run(directory, {})
        found = Run(name, old.seed, old.predictions, old.source)
    else:
        raise ValueError(f"Expected {VIDEO_ALONE} or one of {CORRECTED}, not {name}")
    require_views(found.directory, (r["file"] for r in references.rows.values()))
    return found


def require_features(run: Run, earlier: Iterable[Run]) -> None:
    """The same video features in all of them."""
    for old in earlier:
        (version,) = (f["version"] for f in old.source["config"]["features"])
        if (
            old.source["features_sha256"]
            != run.source["features"][version]["manifest_sha256"]
        ):
            raise ValueError(f"{old.name}: other video features")


def add_references(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--reference", type=Path, nargs="+", help="evaluations of E005 and E029"
    )
    for name, text in dict(
        data="the inputs of match_001",
        skeletons="m001-skeleton-v2",
        balls=DP_VERSION,
        weights="ankles of post2",
    ).items():
        parser.add_argument(f"--{name}", type=Path, help=f"with --reference: {text}")


def open_references(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[References | None, list[Run]]:
    together = (args.reference, args.data, args.skeletons, args.balls, args.weights)
    if len({value is None for value in together}) > 1:
        parser.error(
            "--reference, --data, --skeletons, --balls and --weights belong together"
        )
    if not args.reference:
        return None, []
    post = Post2(args.ckpt, args.weights)
    found = References(VideoInputs(args.data), args.skeletons, args.balls, post)
    return found, [read_reference(d, found) for d in args.reference]


def reference_records(references: References | None, earlier: Iterable[Run]) -> Row:
    """What fixes the numbers of the earlier runs."""
    return dict(
        references_sha256={
            r.name: {p.name: file_sha256(p) for p in sorted(r.directory.glob("*.npz"))}
            for r in earlier
        },
        post2_sha256=None
        if references is None
        else dict(
            weights=WEIGHTS_SHA,
            balls=references.balls.digest,
            skeletons=SKELETON_SHA,
        ),
    )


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


def predicted(
    row: Row,
    runs: Sequence[Run],
    earlier: Sequence[Run],
    references: References | None,
    data: AllMatch,
    body: Body,
) -> list[Fixed]:
    """The earlier runs stand beside ``runs`` on match_001 alone."""
    fixed: list[Fixed] = [
        (run, dict(raw=body(load_prediction(run.prediction(row), row["frames"]))))
        for run in runs
    ]
    if references is not None and row["match"] == MATCH001:
        table = data.source.read(row)
        fixed += [(old, references.motions(old, row, table)) for old in earlier]
    return fixed


def score_view(
    row: Row,
    fixed: Sequence[Fixed],
    data: AllMatch,
    contacts: ContactTimes,
    body: Body,
    more: More | None = None,
) -> tuple[list[Row], Row]:
    """``more`` adds measures, and what else to keep of the view. It gets the prediction
    in the order of the teacher."""
    if row["split"] != "val":
        raise ValueError("Only views that train nothing are scored")
    table = data.source.read(row)
    labels = data.teacher.read(row, table) | contacts.arrays(row["clip"])
    e = Example(row, table, labels, (), player_slots=occupied(row))
    truth = body(e.target())
    rows = []
    for scored, stages in fixed:
        for stage, motion in stages.items():
            found = measure(e, truth, motion, groups=True)
            ordered = motion.ordered(found["order"])
            if more is not None:
                measures, kept = more(e, truth, ordered)
                found["metrics"] |= measures
                found |= kept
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


def label(condition: str, stage: str) -> str:
    return condition if stage == "raw" else f"{condition} after {stage}"


def table(
    rows: list[Row], cover: list[Row], records: Mapping[str, Row], main: str
) -> Row:
    """All numbers of one set. ``main`` is the run that the others are compared with."""
    result: Row = dict(coverage=summed(cover), differences={})
    for field, key in (("metrics", "scores"), ("strata", "strata")):
        runs = {
            label(name, stage): clips
            for stage in STAGES
            if any(r["stage"] == stage for r in rows)
            for name, by_seed in collect(rows, stage, field).items()
            for clips in by_seed.values()
        }
        result[key] = {name: over_clips(clips) for name, clips in runs.items()}
        result["differences"][key] = {
            f"{main} minus {name}": over_rallies(runs[main], clips)
            for name, clips in runs.items()
            if name != main
        }
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[label(row["condition"], row["stage"])].append(row)
    result["names"] = {name: names(own, records) for name, own in groups.items()}
    return result


def by_error(rows: Iterable[Row], main: str) -> dict[str, list[Row]]:
    """For every main error the views of the run that have it, the largest first."""
    own = [r for r in rows if r["condition"] == main]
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
            for r in scored
        ]
    return result


def failures(rows: Iterable[Row], main: str) -> dict[str, list[Row]]:
    """The views with the largest main errors of the run, the largest first."""
    return {k: views[:FAILURES] for k, views in by_error(rows, main).items()}


def notes_beside(others: Iterable[str]) -> dict[str, str]:
    return NOTES | (dict(reference=REFERENCE_NOTE) if any(others) else {})


def report(
    rows: Sequence[Row],
    cover: Mapping[str, Row],
    views: Mapping[str, Row],
    records: Mapping[str, Row],
    main: str,
    notes: Mapping[str, str],
) -> Row:
    """``cover`` and ``views`` are by file name. Every set has its own tables."""
    sets = {}
    for name in SETS:
        files = {f for f, r in views.items() if name in sets_of(r)}
        if not files:
            continue
        own = [r for r in rows if file_of(r) in files]
        found = table(own, [cover[f] for f in views if f in files], records, main)
        if name in FAILURES_IN:
            found["failures"] = failures(own, main)
        sets[name] = dict(views=len(files), **found)
    return dict(notes=dict(notes), sets=sets)


def lines(result: Row) -> list[str]:
    """The main errors with their intervals, the reordered sides and the failures."""

    def number(cell: Row) -> str:
        if cell["mean"] is None:
            return "-"
        span = cell["ci95"]
        text = f"{cell['mean']:.3f}"
        return text if span is None else f"{text} [{span[0]:.3f}, {span[1]:.3f}]"

    text = [", ".join(PRIMARY)]
    for name, found in result["sets"].items():
        text.append(f"{name}: {found['views']} views")
        for item, cells in (found["scores"] | found["differences"]["scores"]).items():
            text.append(f"  {item}: {', '.join(number(cells[k]) for k in PRIMARY)}")
        for item, own in found["names"].items():
            if own["sides"]:
                text.append(
                    f"  sides reordered, {item}: {own['sides_reordered']} of "
                    f"{own['sides']} (near {own['reordered']['near']}, "
                    f"far {own['reordered']['far']})"
                )
        for metric, listed in found.get("failures", {}).items():
            for view in listed:
                times = ", ".join(
                    f"{t['error']:.3f} at frame {t['frame']}" for t in view["times"]
                )
                text.append(
                    f"  largest {metric}: {view['clip']}-{view['camera']} "
                    f"{view['error']:.3f} ({times})"
                )
    return [*text, *result["notes"].values()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="the versions")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    add_references(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    references, earlier = open_references(parser, args)
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = AllMatch(args.root, source)
    contacts = Contacts(args.contacts, source)
    run = read_run(args.run, data)
    require_features(run, earlier)
    body, body_sha256 = Body.load(args.ckpt, torch.device("cpu"))
    runs = [run, *earlier]
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("Expected distinct runs")
    notes = notes_beside(r.name for r in earlier)
    views = {r["file"]: r for rows in data.scored_rows().values() for r in rows}
    rows: list[Row] = []
    cover: dict[str, Row] = {}
    with publish(args.output) as directory:
        for file, row in views.items():
            fixed = predicted(row, [run], earlier, references, data, body)
            found, cover[file] = score_view(row, fixed, data, contacts, body)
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
            inputs_sha256=source.manifest_sha,
            teacher_sha256=data.teacher.sha256,
            contacts_sha256=contacts.sha256,
            body_sha256=body_sha256,
            code_sha256=file_sha256(Path(__file__)),
            **reference_records(references, earlier),
            **report(rows, cover, views, data.teacher.records, E034, notes),
        )
        save_json(rows, directory / "views.json")
        save_json(result, directory / "tables.json")
    print("\n".join(lines(result)))


if __name__ == "__main__":
    main()
