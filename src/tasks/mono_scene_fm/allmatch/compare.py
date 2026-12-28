"""What more matches change: E034 against E033 on the same views, times and post2. CPU only.

Every run of ``evaluate-group allmatch-v1`` is corrected by the post2 of E033 and scored
with the functions of ``evaluation.common``, before beside after. The labels are read
only after every prediction of a view is fixed, and no run can get other ones.

The four sets have tables of their own and are never averaged: the validation views of
match_001, all of match_006, and its two halves. No match that trained a run is scored.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import save_json

from ..configuration.experiments import E034, experiments
from ..evaluation.body import Motion
from ..evaluation.common import (
    SEEDS,
    STAGES,
    collect,
    coverage,
    difference,
    means,
    measure,
    over_rallies,
    summed,
)
from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..evaluation.metrics import PRIMARY
from ..evaluation.postprocess import load_prediction
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..postprocess import Post2
from ..postprocess.ankles import WEIGHTS_SHA
from ..training.data import Example
from .balls import AllMatchBalls
from .contacts import Contacts
from .data import HELD_OUT, AllMatch
from .inputs import RECORDINGS, ROLES, AllMatchInputs, recording_of
from .score import names
from .skeletons import pose_of

FIRST, ADDED = f"{HELD_OUT} first 23 clips", f"{HELD_OUT} added 14 clips"
SETS = ("match_001", HELD_OUT, FIRST, ADDED)
MATCH001_VIEWS = 176  # that train a run of E033
CONDITIONS = (*E034.values(), *E034)
# Added minus taken off, for each training seed. A negative error favours the first.
CONTRASTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    **{f"{more} minus {one}": ((more,), (one,)) for more, one in E034.items()},
    "e034-allmatch-c minus e034-allmatch-b": (
        ("e034-allmatch-c",),
        ("e034-allmatch-b",),
    ),
}
NOTES = dict(
    match_006=(
        "match_006 は、学習に使う match_004・005・007 と同じ日・同じ設置で撮った。未学習の試合だが、"
        "未知の撮影環境ではない。"
    ),
    halves=(
        "match_006 の前半23クリップ（69視点）の映像は、球の検出器（i935・a1024 の重み）の学習に使った。"
        "追加の14クリップ（42視点）は、検出器の学習にも使っていない。"
    ),
    singles=(
        "match_006 はシングルス。E033 はダブルスの match_001 だけで学習し、空き枠を見たことがない。"
        "E034 との差には、シングルスを学習した効果も入る。"
    ),
    updates=(
        "E034 と E033 は更新数が違う（runs の updates）。例あたりの学習回数は examples_seen にある。"
    ),
    match_001=(
        "match_001 の val は、採用版の教師の eval_* の時刻と校正で、全条件を採点した。E033 の採点"
        "（evaluation/common.py）とは教師と時刻が違うので、値を直接には比べない。入力の骨格は枠を"
        "割り当て直した全試合版で、44視点のうち5視点が E033 の入力と違う。"
    ),
    post2=(
        "post2 の重みは match_001 の train、係数と a1024 を使うことは match_001 の val で決めた。"
        "全条件で同じ。"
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
        "区間は、クリップを単位にした1万回の再抽出の95%区間。match_006 は1クリップが1ラリー。"
        "match_001 は11本のうち6本が2〜3ラリーを含む（E033 の採点と同じ単位）。"
    ),
)


@dataclass(frozen=True)
class Run:
    name: str
    condition: str
    seed: int
    directory: Path
    source: Row

    def prediction(self, row: Row) -> Path:
        name = HELD_OUT if row["match"] == HELD_OUT else "match_001"
        path: Path = self.directory / name / "predictions" / row["file"]
        return path


def sets_of(row: Row) -> tuple[str, ...]:
    if row["match"] != HELD_OUT:
        return ("match_001",)
    return HELD_OUT, FIRST if recording_of(row["clip"]) in RECORDINGS else ADDED


def read_run(directory: Path, data: AllMatch) -> Run:
    """One run of ``evaluate-group allmatch-v1``, scored on the versions of ``data``."""
    summary = json_object((directory / "summary.json").read_bytes(), "summary")
    name = summary["experiment"]
    condition = name.removesuffix("-43")
    if condition not in CONDITIONS:
        raise ValueError(f"Not a run of this comparison: {name}")
    listed = json.loads(experiments()[name].model_dump_json())
    config = dict(summary["config"])
    # The features get their revision and size from the manifests.
    if {k: v for k, v in config.items() if k != "features"} != {
        k: v for k, v in listed.items() if k != "features"
    } or [f["version"] for f in config["features"]] != [
        f["version"] for f in listed["features"]
    ]:
        raise ValueError(f"{directory}: other settings than those of {name}")
    versions = dict(
        inputs_sha256=data.source.manifest_sha,
        skeleton_sha256=data.skeletons.sha256,
        ball_sha256=data.balls.sha256,
        teacher_sha256=data.teacher.sha256,
    )
    if (
        any(summary["scored_on"][k] != v for k, v in versions.items())
        or summary["generation_weights"] != "ema"
    ):
        raise ValueError(f"{directory}: scored on other versions or weights")
    for part, rows in data.scored_rows().items():
        found = {p.name for p in (directory / part / "predictions").glob("*.npz")}
        if found != {r["file"] for r in rows}:
            raise ValueError(f"{directory}: expected the {len(rows)} views of {part}")
    train = ROLES["train"] if config.get("allmatch_version") else MATCH001_VIEWS
    source = dict(
        experiment=name,
        run=summary["source_run"],
        checkpoint=summary["source_sha256"],
        training_commit=summary["training_commit"],
        updates=config["updates"],
        examples_seen=config["updates"] / train,
        features=summary["scored_on"]["features"],
        config=config,
    )
    return Run(name, condition, config["seed"], directory, source)


def distinct(runs: Sequence[Run]) -> None:
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("Expected distinct runs")
    if any(r.source["features"] != runs[0].source["features"] for r in runs):
        raise ValueError("The runs read other video features")


def score_view(
    row: Row,
    runs: Sequence[Run],
    data: AllMatch,
    corrections: AllMatchBalls,
    contacts: Contacts,
    post: Post2,
    output: Path,
) -> tuple[list[Row], Row]:
    if row["split"] != "val":
        raise ValueError("Only views that train nothing are scored")
    table = data.source.read(row)
    pose, slots = pose_of(data.skeletons.arrays(row, table), table)
    detector = corrections.read(row, table).numpy()
    camera = Example(row, table, {}, ()).camera()
    # Doubles take the path of E033, which knows no slots.
    occupied = None if all(slots) else slots
    fixed: list[tuple[Run, dict[str, Motion]]] = []
    for run in runs:
        raw = load_prediction(run.prediction(row), row["frames"])
        refined, motion = post(raw, camera, pose, detector, occupied)
        np.savez(output / run.name / row["file"], **refined.arrays())
        fixed.append((run, dict(raw=post.body(raw), post2=motion)))

    # The labels are read only after every prediction has been fixed.
    labels = data.teacher.read(row, table, slots) | contacts.arrays(row["clip"])
    points = data.balls.read(row, table)
    e = Example(row, table, labels, (), ball_2d=points, player_slots=slots)
    truth = post.body(e.target())
    rows = [
        dict(
            teacher_sha256=data.teacher.sha256,
            condition=run.condition,
            seed=run.seed,
            stage=stage,
            **measure(e, truth, stages[stage], groups=True),
        )
        for run, stages in fixed
        for stage in STAGES
    ]
    return rows, dict(clip=row["clip"], groups=coverage(e))


def table(rows: list[Row], cover: list[Row], records: Mapping[str, Row]) -> Row:
    """All numbers of one set."""
    result: Row = dict(coverage=summed(cover), scores={}, strata={}, contrasts={})
    for stage in STAGES:
        for field, key in (("metrics", "scores"), ("strata", "strata")):
            scores = collect(rows, stage, field)
            result[key][stage] = means(scores, CONDITIONS)
            found = {
                name: difference(scores, left, right, over_rallies)
                for name, (left, right) in CONTRASTS.items()
            }
            result["contrasts"].setdefault(stage, {})[field] = found
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[f"{row['condition']} {row['seed']} {row['stage']}"].append(row)
    result["names"] = {name: names(own, records) for name, own in groups.items()}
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

    sets = {name: {f for f, r in views.items() if name in sets_of(r)} for name in SETS}
    return dict(
        notes=NOTES,
        sets={
            name: dict(
                views=len(files),
                **table(
                    [r for r in rows if key(r) in files],
                    [cover[f] for f in views if f in files],
                    records,
                ),
            )
            for name, files in sets.items()
            if files
        },
    )


def lines(result: Row) -> list[str]:
    """The three main errors of every run and contrast, before beside after post2."""

    def beside(rows: Mapping[str, Row]) -> str:
        return " | ".join(
            f"{stage} {[None if row[k] is None else round(row[k], 4) for k in PRIMARY]}"
            for stage, row in rows.items()
        )

    text = [", ".join(PRIMARY)]
    for name, found in result["sets"].items():
        text.append(f"{name}: {found['views']} views")
        for condition, runs in found["scores"]["raw"].items():
            for seed in runs:
                rows = {s: found["scores"][s][condition][seed] for s in STAGES}
                text.append(f"  {condition} {seed}: {beside(rows)}")
        for item in CONTRASTS:
            stages = {s: found["contrasts"][s]["metrics"][item] for s in STAGES}
            if "missing" in stages["raw"]:
                text.append(f"  {item}: missing {stages['raw']['missing']}")
                continue
            for field in ("mean", "ci95"):
                rows = {
                    s: {k: stages[s]["mean"][k][field] for k in PRIMARY} for s in STAGES
                }
                if field == "mean":
                    text.append(f"  {item}: {beside(rows)}")
                else:
                    spans = " | ".join(
                        f"{s} {[None if v is None else [round(x, 4) for x in v] for v in row.values()]}"
                        for s, row in rows.items()
                    )
                    text.append(f"    95%: {spans}")
    return [*text, *result["notes"].values()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--root", type=Path, required=True, help="the versions")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="ankles of post2")
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = AllMatch(args.root, source)
    corrections = AllMatchBalls(source, args.root / "balls-a1024", "a1024")
    contacts = Contacts(args.contacts, source)
    runs = [read_run(directory, data) for directory in args.runs]
    distinct(runs)
    views = {r["file"]: r for rows in data.scored_rows().values() for r in rows}
    missing = views.keys() - corrections.records.keys()
    if missing:
        raise ValueError(f"No a1024 points for {len(missing)} of {len(views)} views")
    post = Post2(args.ckpt, args.weights)
    rows: list[Row] = []
    cover: dict[str, Row] = {}
    with publish(args.output) as directory:
        for run in runs:
            (directory / "post2" / run.name).mkdir(parents=True)
        for file, row in views.items():
            found, cover[file] = score_view(
                row, runs, data, corrections, contacts, post, directory / "post2"
            )
            rows.extend(found)
            print(file, flush=True)
        result = dict(
            generation_seed=0,
            replicates=REPLICATES,
            bootstrap_seed=BOOTSTRAP_SEED,
            training_seeds=SEEDS,
            runs={r.name: r.source for r in runs},
            predictions_sha256={
                r.name: {f: file_sha256(r.prediction(v)) for f, v in views.items()}
                for r in runs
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
        save_json(result, directory / "compare.json")
    print("\n".join(lines(result)))


if __name__ == "__main__":
    main()
