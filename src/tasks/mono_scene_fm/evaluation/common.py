"""One comparison of the conditions of E033 from their saved seed-0 predictions. CPU only.

Every run is corrected by post2 with the cameras that it was generated with. Then the
improved teacher scores all runs, and so does the reviewed one, at the same times. No
option can give two conditions different labels. Every number stands before and after
post2, because its weights come from the reviewed teacher (see ``NOTES``). A side table
repeats ``C minus B`` without one registered view and never changes the decision.
``--reproduce`` adds the reviewed teacher with its own times, only to check the numbers
of earlier reports.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.io import save_json

from ..ball.audit import TEACHER
from ..ball.store import DP_SHA, DP_VERSION, BallStore
from ..ball.store import MANIFEST_SHA as BALL_SHA
from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from ..postprocess import Post2
from ..postprocess.ankles import WEIGHTS_SHA
from ..skeleton.store import MANIFEST_SHA as SKELETON_SHA
from ..skeleton.store import SkeletonStore
from ..training.data import (
    COMMON_NEW,
    COMMON_OLD,
    CommonTeacher,
    Example,
    read_teacher,
)
from .body import Motion
from .compare import BOOTSTRAP_SEED, REPLICATES, interval95, paired
from .metrics import (
    DEVELOPMENT,
    PRIMARY,
    arm_motion,
    avg,
    ball_velocity,
    below_floor,
    distance,
    score,
)
from .postprocess import load_prediction
from .report import aggregate

# The condition, its experiment (seed 43 has the suffix -43) and its teacher.
CONDITIONS = {
    "A": ("e029-vjepa-comb", None),
    "A-pair": ("e033-apair", COMMON_OLD),
    "B": ("e033-b", COMMON_NEW),
    "C-S": ("e033-m", COMMON_NEW),
    "C-M": ("e033-s", COMMON_NEW),
    "C": ("e033-ms", COMMON_NEW),
}
SEEDS = (42, 43)
STAGES = ("raw", "post2")
# Conditions that are added, and those taken off. A negative error favours the first.
CONTRASTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "B minus A-pair": (("B",), ("A-pair",)),
    "C minus B": (("C",), ("B",)),
    "C-S minus B": (("C-S",), ("B",)),
    "C-M minus B": (("C-M",), ("B",)),
    "C minus C-M": (("C",), ("C-M",)),
    "C minus C-S": (("C",), ("C-S",)),
    "interaction": (("C", "B"), ("C-M", "C-S")),
    "C minus A": (("C",), ("A",)),
}
MAIN = "C minus B"
MEASURES = (
    *DEVELOPMENT,
    "pelvis_located_m",
    "ball_m_p90",
    "pelvis_m_p90",
    "mpjpe_mm_p90",
    "ball_height_m",
    "ball_depth_m",
    "id_switches",
    "ball_over_70_fraction",
    "ball_velocity_mps",
    "arm_motion_mm",
    "below_floor_mm",
    "below_floor_teacher_mm",  # the same for every condition
)
# 30 Hz frames in a row without a detection of the ball.
GAPS = {"unseen_1_4": (1, 4), "unseen_5_15": (5, 15), "unseen_16_up": (16, None)}
# The input skeleton of one player there is another person. Registered in E033 before
# C minus B was known, so no option can change the view.
LEFT_OUT = ("clip_002", "cam0")
NOTES = dict(
    post2=(
        "post2 の足首の重みは、旧教師の train と旧校正の骨格で学習したもの（weights_sha256）で、"
        "全条件で同じ。C−B などレシピの比較には影響しないが、B−A-pair の post2 後の姿勢は"
        "旧教師に寄る可能性がある。生（raw）と post2 後を並べて読む。"
    ),
    post2_val=(
        "post2 の球の補正の係数と、その入力に a1024 を使うことは、この採点と同じ val で決めた。"
        "全条件で同じだが、post2 後の値は val に寄っている。"
    ),
    fixed_2d=(
        "骨格・球の2D・映像の特徴は全条件で同じ。骨格の選手の枠は旧校正で割り当てたまま。"
        "条件の間で替わるのはカメラの K/R/t と3Dの教師だけ。"
    ),
)
EVENT_FRAMES = 4  # of cam0 at 60 Hz: two frames of the 30 Hz timetable
# Of C minus B after post2, and of the ball before it.
BALL_M, PELVIS_M, MPJPE_MM, RAW_BALL_M = -0.030, 0.020, 0.50, 0.030

Clips = dict[str, Row]  # clip -> metric -> mean over its views
Scores = dict[str, dict[int, Clips]]  # condition -> training seed


@dataclass(frozen=True)
class Run:
    condition: str
    seed: int
    predictions: Path
    version: str | None  # whose cameras the model and its feedback used
    source: Row


def read_run(directory: Path, teachers: Mapping[str, CommonTeacher]) -> Run:
    """An evaluation directory of ``scripts.flow`` with its summary and predictions."""
    summary = json_object((directory / "summary.json").read_bytes(), "summary")
    config, dataset = summary["config"], summary["dataset"]
    names = {
        name + ("" if seed == SEEDS[0] else f"-{seed}"): (condition, seed, version)
        for condition, (name, version) in CONDITIONS.items()
        for seed in SEEDS
    }
    if summary["experiment"] not in names:
        raise ValueError(f"Not a run of this comparison: {summary['experiment']}")
    condition, seed, version = names[summary["experiment"]]
    labels = TEACHER if version is None else teachers[version].sha256
    if (
        config["seed"] != seed
        or config.get("teacher_version") != version
        or dataset.get("teacher_version") != version
        or dataset["teacher_sha256"] != labels
        or dataset["inputs_sha256"] != INPUT_SHA
        or dataset["skeleton_sha256"] != SKELETON_SHA
        or dataset["ball_sha256"] != BALL_SHA
        or summary["generation_weights"] != "ema"
    ):
        raise ValueError(f"{directory}: other seed, teacher, inputs or weights")
    source = dict(
        experiment=summary["experiment"],
        features_sha256=dataset["feature_manifest_sha256"],
        run=summary["source_run"],
        checkpoint=summary["source_sha256"],
        config=config,
    )
    return Run(condition, seed, directory / "predictions", version, source)


def gap_lengths(missing: NDArray[np.bool_]) -> NDArray[np.int64]:
    """At every missing time the length of its run, elsewhere zero."""
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False].astype(np.int8)))
    result: NDArray[np.int64] = np.zeros(len(missing), np.int64)
    for start, end in edges.reshape(-1, 2):
        result[start:end] = end - start
    return result


def ball_groups(e: Example) -> dict[str, NDArray[np.bool_]]:
    """Times by the detections that the model reads, and by the annotated contacts."""
    if e.ball_2d is None:
        raise ValueError("Expected the ball detections of the input")
    length = gap_lengths(e.ball_2d.numpy()[:, 3] == 0)
    groups = {"seen": length == 0}
    for name, (least, most) in GAPS.items():
        groups[name] = (length >= least) & (most is None or length <= most)
    t = e.teacher
    for kind in ("shot", "bounce"):
        events = t["event_frame"][t["event_kind"] == kind]
        apart = np.abs(t["cam0_frame"][:, None] - events)
        groups[kind] = (apart <= EVENT_FRAMES).any(1)
    return groups


def in_play(t: Arrays) -> NDArray[np.bool_]:
    time, spans = t["cam0_frame"][:, None], t["ball_intervals"]
    inside: NDArray[np.bool_] = ((time >= spans[:, 0]) & (time <= spans[:, 1])).any(1)
    return inside


def player_sides(valid: NDArray[np.bool_]) -> dict[str, NDArray[np.bool_]]:
    """Slots 1 and 2 are on the side of the camera."""
    near = np.arange(4) < 2
    return dict(near=valid & near, far=valid & ~near)


def coverage(e: Example) -> dict[str, tuple[int, int | None]]:
    """Scored times of every group, and all of them while the ball is in play.

    The side of the ball is unknown without a label, so that number is missing.
    """
    t = e.teacher
    weight, play = t["ball_weight"] > 0, in_play(t)
    players: NDArray[np.bool_] = np.array(e.player_slots or [True] * 4)
    result: dict[str, tuple[int, int | None]] = {
        f"ball_m/{name}": (int((group & weight).sum()), int((group & play).sum()))
        for name, group in ball_groups(e).items()
    }
    near = t["ball_3d"][:, 1] < 0
    result["ball_m/near"] = int((weight & near).sum()), None
    result["ball_m/far"] = int((weight & ~near).sum()), None
    sides = player_sides(np.broadcast_to(players, (e.frames, 4)))
    for name, keep in player_sides(t["player_smpl_valid"]).items():
        for metric in ("pelvis_m", "mpjpe_mm"):
            result[f"{metric}/{name}"] = int(keep.sum()), int(sides[name].sum())
    return result


def strata(e: Example, truth: Motion, prediction: Motion) -> dict[str, float | None]:
    """``prediction`` is already in the order of the teacher's players."""
    t = e.teacher
    weight, near = t["ball_weight"] > 0, truth.ball[:, 1] < 0
    ball = distance(prediction.ball, truth.ball)
    groups = ball_groups(e) | dict(near=near, far=~near)
    result = {
        f"ball_m/{name}": avg(ball[group & weight]) for name, group in groups.items()
    }
    pelvis = distance(prediction.pelvis, truth.pelvis)
    joints = distance(prediction.relative, truth.relative).mean(-1) * 1000
    for name, keep in player_sides(t["player_smpl_valid"]).items():
        result[f"pelvis_m/{name}"] = avg(pelvis[keep])
        result[f"mpjpe_mm/{name}"] = avg(joints[keep])
    return result


def measure(e: Example, truth: Motion, prediction: Motion, groups: bool) -> Row:
    row = score(e, truth, prediction, development=True)
    ordered = prediction.ordered(row["order"])
    posed = e.teacher["player_smpl_valid"]
    located = e.teacher["player_pelvis_weight"] > 0
    metrics = dict(
        row["metrics"],
        # Also the times that have a position but no pose.
        pelvis_located_m=avg(distance(ordered.pelvis, truth.pelvis)[located]),
        ball_velocity_mps=ball_velocity(ordered, truth, e.teacher["ball_weight"] > 0),
        arm_motion_mm=arm_motion(ordered, truth, posed),
        below_floor_mm=below_floor(ordered, posed),
        below_floor_teacher_mm=below_floor(truth, posed),
    )
    return dict(
        clip=row["clip"],
        camera=row["camera"],
        order=row["order"],
        metrics={key: metrics[key] for key in MEASURES},
        strata=strata(e, truth, ordered) if groups else {},
    )


def collect(rows: Iterable[Row], stage: str, field: str) -> Scores:
    """Views to clips, for one teacher and stage."""
    chosen = [r for r in rows if r["stage"] == stage]
    if len({r["teacher_sha256"] for r in chosen}) != 1:
        raise ValueError("One teacher has to score every condition")
    groups: dict[tuple[str, int], list[Row]] = defaultdict(list)
    for row in chosen:
        groups[row["condition"], row["seed"]].append(row)
    result: Scores = {}
    for (condition, seed), views in groups.items():
        if len({(v["clip"], v["camera"]) for v in views}) != len(views):
            raise ValueError(f"{condition} seed {seed}: a view was scored twice")
        result.setdefault(condition, {})[seed] = aggregate(views, field)["clips"]
    return result


def combined(items: Sequence[Clips], divide: int = 1) -> Clips:
    """Sums per clip and metric. A value that is missing once is missing."""
    first = items[0]
    if any(
        item.keys() != first.keys()
        or any(item[clip].keys() != first[clip].keys() for clip in first)
        for item in items
    ):
        raise ValueError("Scores of other clips or metrics")
    result: Clips = {}
    for clip, metrics in first.items():
        result[clip] = {}
        for key in metrics:
            values = [item[clip][key] for item in items]
            missing = any(v is None for v in values)
            result[clip][key] = None if missing else sum(values) / divide
    return result


def over_rallies(left: Clips, right: Clips) -> Row:
    """As ``paired``, over the rallies that have such times at all."""
    result = {}
    for key in sorted({key for row in left.values() for key in row}):
        delta = {
            clip: left[clip][key] - right[clip][key]
            for clip in sorted(left)
            if left[clip][key] is not None and right[clip][key] is not None
        }
        x = np.array(list(delta.values()), np.float64)
        result[key] = dict(
            clips=delta,
            rallies=len(x),
            mean=avg(x),
            ci95=interval95(x) if len(x) > 1 else None,
        )
    return result


def difference(
    scores: Scores,
    left: tuple[str, ...],
    right: tuple[str, ...],
    compare: Callable[[Clips, Clips], Row],
) -> Row:
    """The mean of the training seeds comes before the difference of the clips."""
    absent = [
        f"{condition} seed {seed}"
        for condition in (*left, *right)
        for seed in SEEDS
        if seed not in scores.get(condition, {})
    ]
    if absent:
        return dict(missing=absent)

    def side(conditions: tuple[str, ...], seeds: tuple[int, ...]) -> Clips:
        items = [scores[c][seed] for c in conditions for seed in seeds]
        return combined(items, len(seeds))

    return dict(
        mean=compare(side(left, SEEDS), side(right, SEEDS)),
        by_seed={
            seed: compare(side(left, (seed,)), side(right, (seed,))) for seed in SEEDS
        },
    )


def contrast(
    scores: Scores, name: str, compare: Callable[[Clips, Clips], Row] = paired
) -> Row:
    return difference(scores, *CONTRASTS[name], compare)


def decide(improved: Row, reviewed: Row, status: str) -> Row:
    """Whether C replaces B. Each argument holds the contrast of every stage.

    ``improved`` and ``reviewed`` name the teacher that scored. One failure keeps B.
    """
    reasons = sorted(
        {
            f"missing {item}"
            for scored in (improved, reviewed)
            for stage in STAGES
            for item in scored[stage].get("missing", ())
        }
    )
    if status != "confirmed":
        reasons.append(f"the teachers are {status}")
    if reasons:
        return dict(choice=None, reasons=reasons)
    raw, post2 = (improved[stage]["mean"] for stage in STAGES)
    seeds = [row["ball_m"]["mean"] for row in improved["post2"]["by_seed"].values()]
    other = reviewed["post2"]["mean"]["ball_m"]["mean"]
    values = [
        *(post2[key]["mean"] for key in PRIMARY),
        raw["ball_m"]["mean"],
        *seeds,
        other,
    ]
    if any(value is None for value in values):
        return dict(choice=None, reasons=["a rally without a score"])
    checks = dict(
        ball_mean=post2["ball_m"]["mean"] <= BALL_M,
        ball_each_seed=all(value < 0 for value in seeds),
        ball_upper_end=post2["ball_m"]["ci95"][1] < 0,
        pelvis=post2["pelvis_m"]["mean"] <= PELVIS_M,
        mpjpe=post2["mpjpe_mm"]["mean"] <= MPJPE_MM,
        raw_ball=raw["ball_m"]["mean"] <= RAW_BALL_M,
        reviewed_teacher_agrees=other < 0,
    )
    failed = [name for name, passed in checks.items() if not passed]
    return dict(choice="B" if failed else "C", checks=checks, reasons=failed)


def without_view(rows: Iterable[Row]) -> list[Row]:
    """The rows of every other view. Each run has to have the one that is left out."""
    rows = list(rows)

    def keys(found: Iterable[Row]) -> set[tuple[Any, ...]]:
        return {tuple(r[k] for k in ("condition", "seed", "stage")) for r in found}

    left_out = [r for r in rows if (r["clip"], r["camera"]) == LEFT_OUT]
    if not left_out or keys(left_out) != keys(rows):
        raise ValueError(f"A run without the view {'-'.join(LEFT_OUT)}")
    return [r for r in rows if (r["clip"], r["camera"]) != LEFT_OUT]


def side_table(
    teachers: Mapping[str, Sequence[Row]],
    main: Mapping[str, Row],
    decision: Row,
    status: str,
) -> Row:
    """C minus B without the registered view, by the functions of the main comparison.

    ``main`` and ``decision`` are only compared with it: the sign of the ball after
    post2 under the improved teacher, and each condition of ``decide``.
    """
    rows = {name: without_view(teachers[name]) for name in (COMMON_NEW, COMMON_OLD)}
    scores = {
        name: {stage: collect(own, stage, "metrics") for stage in STAGES}
        for name, own in rows.items()
    }
    found = {
        name: {stage: contrast(scores[name][stage], MAIN) for stage in STAGES}
        for name in rows
    }
    again = decide(found[COMMON_NEW], found[COMMON_OLD], status)
    differs = None
    if "checks" in decision and "checks" in again:
        signs = {
            float(np.sign(c[COMMON_NEW]["post2"]["mean"]["ball_m"]["mean"]))
            for c in (main, found)
        }
        passed = decision["checks"]
        differs = dict(
            ball_sign=len(signs) > 1,
            checks=[key for key in passed if passed[key] != again["checks"][key]],
        )
    return dict(
        left_out="-".join(LEFT_OUT),
        views=len({(r["clip"], r["camera"]) for r in rows[COMMON_NEW]}),
        used_for_decision=False,
        scores={n: {s: means(scores[n][s]) for s in STAGES} for n in rows},
        contrasts={n: {s: {MAIN: found[n][s]} for s in STAGES} for n in rows},
        checks=again.get("checks"),
        unavailable=sorted(
            {r for d in (decision, again) if "checks" not in d for r in d["reasons"]}
        ),
        differs=differs,
    )


def means(scores: Scores, conditions: Iterable[str] = CONDITIONS) -> Row:
    """Mean over clips of every run, and over the seeds if all are there."""
    result: Row = {}
    for condition in (c for c in conditions if c in scores):
        by_seed = scores[condition]
        rows = {str(seed): aggregate_clips(by_seed[seed]) for seed in sorted(by_seed)}
        if set(by_seed) == set(SEEDS):
            both = combined([by_seed[s] for s in SEEDS], len(SEEDS))
            rows["mean"] = aggregate_clips(both)
        result[condition] = rows
    return result


def aggregate_clips(clips: Clips) -> Row:
    """Each metric over the clips that have it, with their number if some do not."""
    result: Row = {}
    for key in next(iter(clips.values())):
        values = [row[key] for row in clips.values() if row[key] is not None]
        result[key] = float(np.mean(values)) if values else None
        if len(values) != len(clips):
            result[key + "_rallies"] = len(values)
    return result


def ranking(table: Row) -> list[str]:
    """Conditions with all seeds, the smallest ball error first."""
    complete = [c for c in table if "mean" in table[c]]
    return sorted(complete, key=lambda c: float(table[c]["mean"]["ball_m"]))


def report(rows: list[Row], cover: dict[str, list[Row]], status: str) -> Row:
    """``rows`` holds one row per teacher, run, stage and view."""
    teachers: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        teachers[row["teacher"]].append(row)
    result: Row = dict(notes=NOTES, scores={}, contrasts={}, strata={}, coverage={})
    for name, own in teachers.items():
        scores = {stage: collect(own, stage, "metrics") for stage in STAGES}
        result["scores"][name] = {s: means(scores[s]) for s in STAGES}
        if name not in cover:
            continue  # its own times: only to reproduce earlier numbers
        groups = {stage: collect(own, stage, "strata") for stage in STAGES}
        result["contrasts"][name] = {
            s: {c: contrast(scores[s], c) for c in CONTRASTS} for s in STAGES
        }
        result["strata"][name] = {
            s: dict(
                scores=means(groups[s]),
                contrasts={c: contrast(groups[s], c, over_rallies) for c in CONTRASTS},
            )
            for s in STAGES
        }
        result["coverage"][name] = summed(cover[name])
    main = {
        name: {s: result["contrasts"][name][s][MAIN] for s in STAGES}
        for name in (COMMON_NEW, COMMON_OLD)
    }
    result["decision"] = decide(main[COMMON_NEW], main[COMMON_OLD], status)
    orders = {n: ranking(result["scores"][n]["post2"]) for n in main}
    result["ball_order"] = dict(
        orders, reversed=orders[COMMON_NEW] != orders[COMMON_OLD]
    )
    result["without_view"] = side_table(teachers, main, result["decision"], status)
    return result


def side_verdict(side: Row, checks: Row | None) -> str:
    """The last line of the output: whether the left out view changes a conclusion."""
    head = f"{side['left_out']} を除いた{side['views']}視点（採否には使わない）"
    differs = side["differs"]
    if differs is None or checks is None:
        return f"{head}: 主の比較と比べられない {side['unavailable']}"
    if not differs["ball_sign"] and not differs["checks"]:
        return f"{head}: 球の差の符号も7条件の合否も、主の比較と同じ"

    def word(passed: bool) -> str:
        return "合格" if passed else "不合格"

    found = ["球の差の符号が逆"] if differs["ball_sign"] else []
    found += [
        f"{name} が{word(checks[name])}→{word(side['checks'][name])}"
        for name in differs["checks"]
    ]
    return f"!!! 食い違い !!! {head}: {'、'.join(found)}。結論と必ず並べて書く"


def lines(result: Row) -> list[str]:
    """The three main errors of every run and contrast, before beside after post2."""
    side = result["without_view"]
    return [
        ", ".join(PRIMARY),
        *table(result),
        *(f"{side['left_out']} を除く {line}" for line in table(side)),
        *result["notes"].values(),
        str(result["decision"]),
        side_verdict(side, result["decision"].get("checks")),
    ]


def table(result: Row) -> list[str]:
    def beside(rows: Row) -> str:
        return " | ".join(
            f"{stage} {[None if row[k] is None else round(row[k], 4) for k in PRIMARY]}"
            for stage, row in rows.items()
        )

    text = []
    for name, stages in result["scores"].items():
        for condition, scored in stages["raw"].items():
            for seed in scored:
                rows = {s: stages[s][condition][seed] for s in STAGES}
                text.append(f"{name} {condition} {seed}: {beside(rows)}")
    for name, stages in result["contrasts"].items():
        for item, found in stages["raw"].items():
            if "missing" in found:
                text.append(f"{name} {item}: missing {found['missing']}")
                continue
            rows = {
                s: {k: stages[s][item]["mean"][k]["mean"] for k in PRIMARY}
                for s in STAGES
            }
            text.append(f"{name} {item}: {beside(rows)}")
    return text


def summed(rows: list[Row]) -> Row:
    """Coverage over the views. Without any scored time the group has no error."""
    result: Row = {}
    for key in rows[0]["groups"]:
        found = [(r["clip"], *r["groups"][key]) for r in rows]
        scored = sum(n for _, n, _ in found)
        total = None if found[0][2] is None else sum(n for *_, n in found)
        result[key] = dict(
            rallies=len({clip for clip, n, _ in found if n}),
            views=sum(n > 0 for _, n, _ in found),
            scored=scored,
            total=total,
            excluded_fraction=1 - scored / total if total else None,
        )
    return result


@dataclass(frozen=True)
class Stores:
    source: VideoInputs
    poses: SkeletonStore
    balls: BallStore  # what the models read
    corrections: BallStore  # what post2 reads


def score_view(
    row: Row,
    runs: Sequence[Run],
    stores: Stores,
    post: Post2,
    teachers: Mapping[str, CommonTeacher],
    reviewed: Row | None,
    output: Path,
) -> tuple[list[Row], dict[str, Row]]:
    if row["split"] != "val":
        raise ValueError("Only the validation views are scored")
    table = stores.source.read(row)
    points = stores.balls.read(row, table)
    detector = stores.corrections.read(row, table).numpy()
    fixed: list[tuple[Run, dict[str, Motion]]] = []
    for run in runs:
        own = table if run.version is None else teachers[run.version].camera(row, table)
        raw = load_prediction(run.predictions / row["file"], row["frames"])
        refined, motion = post(
            raw,
            Example(row, own, {}, ()).camera(),
            stores.poses.read(row, own),
            detector,
        )
        name = run.source["experiment"]
        np.savez(output / name / row["file"], **refined.arrays())
        fixed.append((run, dict(raw=post.body(raw), post2=motion)))

    # The teachers are read only after every prediction has been fixed.
    examples = {
        name: (
            teacher.sha256,
            Example(
                row,
                teacher.camera(row, table),
                teacher.read(row, table),
                (),
                ball_2d=points,
            ),
        )
        for name, teacher in teachers.items()
    }
    new, old = (examples[v][1].weights() for v in (COMMON_NEW, COMMON_OLD))
    if not all(torch.equal(a, b) for a, b in zip(new, old, strict=True)):
        raise ValueError(f"{row['file']}: the teachers have other times")
    cover = {
        name: dict(clip=row["clip"], groups=coverage(e))
        for name, (_, e) in examples.items()
    }
    if reviewed is not None:
        directory = stores.source.inputs.parent / "teacher"
        labels = read_teacher(directory, reviewed, row, table)
        examples["reviewed"] = (
            TEACHER,
            Example(row, table, labels, (), ball_2d=points),
        )
    rows: list[Row] = []
    for name, (digest, e) in examples.items():
        truth = post.body(e.target())
        rows.extend(
            dict(
                teacher=name,
                teacher_sha256=digest,
                condition=run.condition,
                seed=run.seed,
                stage=stage,
                **measure(e, truth, stages[stage], name in cover),
            )
            for run, stages in fixed
            for stage in STAGES
        )
    return rows, cover


def distinct(runs: Sequence[Run]) -> None:
    """One run per condition and seed, all of them on the same video features."""
    if len({(r.condition, r.seed) for r in runs}) != len(runs):
        raise ValueError("Expected distinct runs")
    if len({r.source["features_sha256"] for r in runs}) != 1:
        raise ValueError("The runs read other video features")


def one_pair(teachers: Mapping[str, CommonTeacher]) -> Row:
    """What both teachers share: their times, statistics, inputs and status."""
    keys = (
        "status",
        "masks_sha256",
        "statistics_sha256",
        "sources",
        "excluded",
        "fixed_2d",
    )
    new, old = ({k: teachers[v].doc[k] for k in keys} for v in (COMMON_NEW, COMMON_OLD))
    if new != old:
        raise ValueError("The two teachers were not built together")
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--old", type=Path, required=True, help=COMMON_OLD)
    parser.add_argument("--new", type=Path, required=True, help=COMMON_NEW)
    parser.add_argument("--weights", type=Path, required=True, help="ankles of post2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--skeleton-dir", type=Path)
    parser.add_argument("--ball-dir", type=Path, help="i935, the input of the models")
    parser.add_argument("--correction-dir", type=Path, help="a1024, read by post2")
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = VideoInputs(args.data)
    stores = Stores(
        source,
        SkeletonStore(source, args.skeleton_dir),
        BallStore(source, args.ball_dir),
        BallStore(source, args.correction_dir, version=DP_VERSION),
    )
    teachers = {
        COMMON_NEW: CommonTeacher(args.new, COMMON_NEW),
        COMMON_OLD: CommonTeacher(args.old, COMMON_OLD),
    }
    pair = one_pair(teachers)
    runs = [read_run(directory, teachers) for directory in args.runs]
    distinct(runs)
    views = [r for r in source.rows if r["split"] == "val"]
    hashes = {}
    for run in runs:
        if {p.name for p in run.predictions.glob("*.npz")} != {
            r["file"] for r in views
        }:
            raise ValueError(f"{run.predictions}: expected the {len(views)} val views")
        hashes[run.source["experiment"]] = {
            r["file"]: file_sha256(run.predictions / r["file"]) for r in views
        }
    records = None
    if args.reproduce:
        manifest = FileRef(source.inputs.parent / "teacher/manifest.json", TEACHER)
        records = {r["file"]: r for r in manifest.read_json()["examples"]}
    post = Post2(args.ckpt, args.weights)
    rows: list[Row] = []
    cover: dict[str, list[Row]] = {name: [] for name in teachers}
    with publish(args.output) as directory:
        for run in runs:
            (directory / "post2" / run.source["experiment"]).mkdir(parents=True)
        for row in views:
            found, groups = score_view(
                row,
                runs,
                stores,
                post,
                teachers,
                None if records is None else records[row["file"]],
                directory / "post2",
            )
            rows.extend(found)
            for name, group in groups.items():
                cover[name].append(group)
            print(row["file"], flush=True)
        result = dict(
            development_only=True,
            **pair,
            teachers={name: t.sha256 for name, t in teachers.items()},
            runs={r.source["experiment"]: r.source for r in runs},
            predictions_sha256=hashes,
            inputs_sha256=INPUT_SHA,
            skeleton_sha256=SKELETON_SHA,
            ball_sha256=BALL_SHA,
            correction_sha256=DP_SHA,
            weights_sha256=WEIGHTS_SHA,
            body_sha256=post.body_sha256,
            code_sha256=file_sha256(Path(__file__)),
            replicates=REPLICATES,
            bootstrap_seed=BOOTSTRAP_SEED,
            **report(rows, cover, pair["status"]),
        )
        save_json(rows, directory / "views.json")
        save_json(result, directory / "common.json")
    print("\n".join(lines(result)))


if __name__ == "__main__":
    main()
