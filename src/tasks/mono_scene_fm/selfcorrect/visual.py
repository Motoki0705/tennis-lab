"""What the drawn estimates give to the finished network of E035. CPU only.

``--run`` is the evaluation with the registered samplers. ``--geometry`` is one of the
same weights with ``GEOMETRY_ONLY``: every step gets the same projected points and
displacements as in the registered one, and no step reads a drawing.

Nothing is written if the two jobs do not generate the same. ``--geometry`` holds the
registered sampler again, which has to be within ``ACROSS`` of that of ``--run`` in every
view. Without its drawings it is compared with this one, of its own job, and there the
four steps before the first drawing have to be the same within ``LIMITS``. The errors of
the study stay those of ``--run``.

``--halfway`` puts the registered sampler with the weights after ``HALFWAY`` updates
beside them, for reference. It replaces nothing.

``--estimates`` is where the job of ``--geometry`` left what every step saw. Then the
output has what ``steps`` finds in them, too, and with ``--halfway-estimates`` that of the
weights on the way.

E035.md fixed the limits, the comparison and what it may say before any of its numbers.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..allmatch import tables
from ..allmatch.contacts import Contacts
from ..allmatch.inputs import AllMatchInputs, occupied
from ..allmatch.tables import (
    FAILURES_IN,
    Run,
    file_of,
    predicted,
    score_view,
)
from ..evaluation.body import Body
from ..evaluation.common import over_rallies
from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..evaluation.metrics import PRIMARY
from ..evaluation.postprocess import load_prediction
from ..evaluation.report import aggregate
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..models.state import Statistics
from .config import NAME
from .contacts import EventTable
from .data import Views
from .run import saved_statistics
from .schedule import drawing_steps
from .scope import scope_of
from .score import GEOMETRY_ONLY, REGISTERED, SEED, Sampler
from .steps import (
    ACROSS,
    GEOMETRY,
    LIMITS,
    MAIN,
    ON_THE_WAY,
    Generation,
    Reader,
    Steps,
    between,
    require_same,
    same_bits,
    steps_of,
)
from .steps_summary import MEASURED_BY, WORDS, across_jobs, gaps, write
from .summary import (
    ABSENT,
    ERRORS,
    IN_THE_IMAGE,
    METRICS,
    TITLES,
    Column,
    dropped,
    grid,
    number,
    numbers,
)
from .tables import (
    CODE,
    PACKAGE,
    against_the_job,
    counts,
    finished,
    in_the_image,
    read_runs,
)

# From the evaluation, beside the registered one.
BESIDE = (Sampler(16, "none"), Sampler(16, "every"))
LABELS = {
    REGISTERED: "主（Geometry と Visual。4 歩ごとに描く）",
    GEOMETRY_ONLY: "Geometry だけ（Visual なし）",
    BESIDE[0]: "Visual なし・変位もなし",
    BESIDE[1]: "Geometry と Visual。毎歩描く",
}
COLUMNS: tuple[Column, ...] = (
    *ERRORS,
    *IN_THE_IMAGE,
    ("ID の入れ替わり（1 視点、2 人分）", "id_switches", 3),
)
SAME = ("run", "training_commit", "config", "features")
AGAIN = f"{NAME}-again"  # the registered sampler in the job of ``GEOMETRY_ONLY``
AGAIN_LABEL = "主をもう一度（「Geometry だけ」と同じジョブ）"
TOGETHER = f"{AGAIN} minus {GEOMETRY_ONLY.name}"
# What was expected of the drawings: percent of the pelvis, and mm of the pose.
PELVIS, POSE = 5.0, 1.0
HALFWAY = 20_000
HALFWAY_LABEL = f"参考: 途中の重み（{HALFWAY:,} 更新）で、主と同じ生成"
HALFWAY_NOTE = (
    f"{HALFWAY:,} 更新の重みは、後から足した参考。主の値は最後の重み（50,000 更新）のまま変えない。"
    f"{HALFWAY:,} は、途中の検証の損失が一番小さかった更新なので選んだ。その検証は 001 val の 44 視点で、"
    "ここで採点する 001 の視点と同じ。だから 001 では、選んだ分だけ良く出うる。006 は途中の検証に"
    "使っていない。検証は学習中の生の重み、ここでの生成は、どちらの更新でも EMA 0.999。"
)
NOTES = dict(
    added=(
        "この比較は後から足した。C の評価の登録にはなく、C の評価の結果を見る前に、予想と判定の"
        "決まりを E035.md に書いた。"
    ),
    geometry_only=(
        "「Geometry だけ」は、投影した点の 7 つの値（u, v, 深度, Δu, Δv, 2 つの有効）を主と同じに"
        "渡す。変位の基準も同じ 4・8・12 歩で取り直す。描画も、描いた映像を読む cross-attention も、"
        "一度も呼ばない。ほかの入力と初期ノイズは主と同じ。"
    ),
    none=(
        "「Visual なし・変位もなし」は、変位も全部の歩で無効になる。描き直しだけの効果ではない。"
        "4 歩目より後で変位が全部無効になる入力は、学習に出ない。"
    ),
    zero=(
        "「Geometry だけ」の 5・9・13 歩は、変位がちょうど 0 で有効なのに、描いた映像がない。"
        "この組み合わせは C の学習に出ない（変位 0 の組は、いつも描いた映像と一緒だった）。"
        "差には、この不慣れの分も入りうる。"
    ),
    trained=(
        "学習済みの 1 つのモデルが、生成の時に描いた映像をどれだけ使っているかを見る。"
        "描き直しを入れて学習した方が良くなるかは、A・B・C の比較で見る。"
    ),
    again=(
        "「Geometry だけ」との差は、いつも同じジョブの中の主（主をもう一度）と取る。主の値として"
        "報告するのは、先の評価のジョブの値（1 行目）。"
    ),
    depth=(
        "`visual.json` の `ball_depth_m` は、カメラの光軸の向きの大きさ。`steps.md`・`rise.md` の"
        "「視線方向」とは別の値。"
    ),
    rallies=tables.NOTES["rallies"],
    match_006=tables.NOTES["match_006"],
)


def apart(run: Path, again: Path, row: Row, body: Body) -> Row:
    """Two predictions of the registered sampler for one view."""
    a, b = (load_prediction(p, row["frames"]) for p in (run, again))
    return dict(
        view=row["file"],
        frames=row["frames"],
        same_bits=same_bits(a, b),
        **between(body(a), body(b), np.flatnonzero(occupied(row)).tolist()),
    )


def repeated(run: Path, geometry: Path, data: Views, body: Body) -> Row:
    """The registered sampler in both jobs."""
    found = []
    for part, rows in data.scored_rows().items():
        first, again = (
            job / REGISTERED.name / part / "predictions" for job in (run, geometry)
        )
        found += [apart(first / r["file"], again / r["file"], r, body) for r in rows]
    checked = require_same(found, "The registered sampler again", ACROSS)
    return checked | dict(same_bits=all(r["same_bits"] for r in found), views=found)


def before_any_drawing(main: Steps, geometry: Steps) -> Row:
    """The steps that no drawing has reached yet have the same input in both. They are
    of one job."""
    first = drawing_steps(REGISTERED.steps, REGISTERED.drawings)[0]
    found = []
    for part, views in main.items():
        for file, steps in views.items():
            for a, b in zip(steps[:first], geometry[part][file][:first], strict=True):
                x, y = a["metrics"], b["metrics"]
                if any((x[k] is None) != (y[k] is None) for k in LIMITS):
                    raise ValueError(f"{file}: other labels")
                gaps = {k: 0.0 if x[k] is None else abs(x[k] - y[k]) for k in LIMITS}
                found.append(dict(view=file, step=a["step"], **gaps))
    checked = require_same(found, f"The first {first} steps")
    return checked | dict(same=not any(r[k] for r in found for k in LIMITS))


def step_by_step(main: Steps, geometry: Steps, clips: dict[str, str]) -> Row:
    """The paired differences of the estimates of every step, over the clips."""

    def scores(views: dict[str, list[Row]], i: int) -> Row:
        rows = [
            dict(clip=clips[file], metrics=steps[i]["metrics"])
            for file, steps in views.items()
        ]
        return dict(aggregate(rows))

    result: Row = {}
    for part in main:
        steps = next(iter(main[part].values()))
        result[part] = []
        for i, step in enumerate(steps):
            a, b = scores(main[part], i), scores(geometry[part], i)
            differences = over_rallies(a["clips"], b["clips"])
            for cell in differences.values():
                del cell["clips"]
            result[part].append(
                dict(
                    step=step["step"],
                    s=step["s"],
                    drawing_read=step["redrawn"],
                    main=a["mean"],
                    geometry_only=b["mean"],
                    main_minus_geometry_only=differences,
                )
            )
    return result


def made_together(rows: Sequence[Row], result: Row, *cover: Mapping[str, Row]) -> None:
    """In place of the difference between two jobs that of the one with both."""
    own = [r for r in rows if r["condition"] in (AGAIN, GEOMETRY_ONLY.name)]
    inside = tables.report(own, *cover, AGAIN, {})["sets"]
    for part, its in result["sets"].items():
        for field, found in its["differences"].items():
            del found[f"{NAME} minus {GEOMETRY_ONLY.name}"]
            found[TOGETHER] = inside[part]["differences"][field][TOGETHER]


def expected(sets: Row) -> list[Row]:
    """The predictions of E035.md for the drawings, in both sets."""
    found = []
    for part in FAILURES_IN:
        its = sets[part]
        gaps = its["differences"]["scores"][TOGETHER]
        base = its["scores"][GEOMETRY_ONLY.name]["pelvis_m"]["mean"]
        better = -100 * gaps["pelvis_m"]["mean"] / base
        span, pose = gaps["ball_m"]["ci95"], gaps["mpjpe_mm"]["mean"]
        found += [
            dict(
                set=part, metric="pelvis_m", value=better, right=0 <= better <= PELVIS
            ),
            dict(
                set=part,
                metric="ball_m",
                value=gaps["ball_m"]["mean"],
                right=None if span is None else span[0] <= 0 <= span[1],
            ),
            dict(set=part, metric="mpjpe_mm", value=pose, right=abs(pose) <= POSE),
        ]
    return found


def in_one_line(found: Sequence[Row]) -> str:
    what = dict(
        pelvis_m=(f"骨盤は主が 0〜{PELVIS:g}% 良い", 1, "%"),
        ball_m=("球は差の区間が 0 をまたぐ", 3, " m"),
        mpjpe_mm=(f"MPJPE の差は ±{POSE:g} mm 以内", 2, " mm"),
    )

    def of(metric: str) -> str:
        title, digits, unit = what[metric]
        its = "、".join(
            f"{r['set'].removeprefix('match_')} は {r['value']:+.{digits}f}{unit} で"
            f"{WORDS[r['right']]}"
            for r in found
            if r["metric"] == metric
        )
        return f"{title}（{its}）"

    return f"予想（結果の前に決めた）が当たったか: {'。'.join(map(of, what))}。"


def verdict(sets: Row) -> Row:
    """By the rule of E035.md, on the main errors: lower is better in all of them."""
    better, worse = [], []
    for part in FAILURES_IN:
        its = sets[part]["differences"]["scores"]
        cells = its[TOGETHER]
        for metric in PRIMARY:
            interval = cells[metric]["ci95"]
            if interval is None:
                continue
            found = dict(set=part, metric=metric, mean=cells[metric]["mean"])
            if interval[1] < 0:
                better.append(found)
            elif interval[0] > 0:
                worse.append(found)
    return dict(works=bool(better), better=better, worse=worse)


def said(found: Row) -> list[str]:
    def listed(rows: Sequence[Row]) -> str:
        return "、".join(f"{r['set']} の{METRICS[r['metric']][0]}" for r in rows)

    text = [
        "**この学習済みモデルでは、描き直しが精度に効いている**"
        f"（区間が 0 を含まず主が良い: {listed(found['better'])}）。"
        if found["works"]
        else "**この学習済みモデルで、描き直しが精度に効いているとは言えない**"
        "（球・骨盤・MPJPE のどれも、001 でも 006 でも、主が良く区間が 0 を含まない差はない）。"
    ]
    if found["worse"]:
        text += [
            "",
            f"逆に、主の方が悪い（区間が 0 を含まない）: {listed(found['worse'])}。",
        ]
    return [
        *text,
        "",
        f"{len(PRIMARY)} 指標 × {len(FAILURES_IN)} 試合で見るので、効果がなくても 14% は"
        " 1 つ以上当たる（互いに独立とした時）。",
        "",
    ]


def of_set(name: str, result: Row) -> list[str]:
    found = result["sets"][name]
    labels, scores = result["labels"], found["scores"]
    clips = max(cell["rallies"] for cell in scores[NAME].values())
    differences = found["differences"]["scores"]
    others = [run for run in labels if run != NAME]
    geometry = GEOMETRY_ONLY.name
    names = {r: TOGETHER if r == geometry else f"{NAME} minus {r}" for r in others}
    relative = [ABSENT] * len(COLUMNS)
    for i, (_, key, _) in enumerate(COLUMNS):
        mean, base = differences[TOGETHER][key], scores[geometry][key]
        if mean["mean"] is not None and base["mean"]:
            relative[i] = f"{100 * mean['mean'] / base['mean']:+.1f}%"
    heads = [head for head, *_ in COLUMNS]
    text: list[str] = [
        f"## {TITLES.get(name, name)}",
        "",
        f"{clips} クリップ・{found['views']} 視点。",
        "",
        "### 誤差",
        "",
        *grid(
            ["生成", *heads],
            ([labels[r], *numbers(scores[r], COLUMNS, clips)] for r in labels),
        ),
        "差（主 − 相手。負なら主が良い）。「Geometry だけ」だけは、同じジョブの主と比べる:",
        "",
        *grid(
            ["相手", *heads],
            [
                *(
                    [
                        labels[r],
                        *numbers(differences[names[r]], COLUMNS, clips, sign=True),
                    ]
                    for r in others
                ),
                [f"{labels[geometry]} に対する割合", *relative],
            ],
        ),
        *dropped(
            {label: found["projected"][r] for r, label in labels.items()},
            [*labels.values()],
        ),
        "### 歩ごとの推定",
        "",
        "その歩で終わらせた時の誤差と、差（主 − Geometry だけ）。主は、太字の歩で描いた映像を読む。"
        "4 歩目までは、2 つの生成の入力が同じ。どちらも、描き直しだけを外すジョブの値。",
        "",
    ]
    cells = []
    for step in result["steps"][name]:
        row = [f"**{step['step']}**" if step["drawing_read"] else str(step["step"])]
        for _, key, digits in ERRORS:
            for value in (step["main"][key], step["geometry_only"][key]):
                row.append(ABSENT if value is None else f"{value:.{digits}f}")
            gap = step["main_minus_geometry_only"][key]
            row.append(number(gap, digits, clips, sign=True))
        cells.append(row)
    steps = [f"{h}、{x}" for h, *_ in ERRORS for x in ("主", "Geometry だけ", "差")]
    return [*text, *grid(["歩", *steps], cells)]


def markdown(result: Row) -> str:
    again, before = result["repeated"], result["before_any_drawing"]
    text = ["# 描き直し（Visual Feedback）は、学習済みの C に効いているか", ""]
    text += [
        *said(result["verdict"]),
        in_one_line(result["expected"]),
        "",
        "値はクリップの平均で、[ ] は 95% 区間。2 つの試合は合わせて平均しない。",
        "",
        "同じはずの生成の確かめ:",
        "",
        f"- 別のジョブで主をもう一度した {again['compared']} 視点の予測: "
        + across_jobs(again),
        "- 同じジョブの主と「Geometry だけ」の、最初の描画を読む前の歩の誤差、"
        f"{before['compared']} か所: "
        + ("全部同じ。" if before["same"] else f"差の最大は {gaps(before)}。"),
        "",
    ]
    for name in FAILURES_IN:
        text += of_set(name, result)
    if result["estimates"]:
        text += [
            "歩ごとの修正と動きの自然さは `steps.md`、途中の重みとの比較は `rise.md`。",
            "",
        ]
    text += ["## 読み方", "", *(f"- {note}" for note in result["notes"].values()), ""]
    return "\n".join(text)


def require_kin(run: Run, other: Run, more: Sequence[str] = ()) -> None:
    wrong = [k for k in (*SAME, *more) if run.source[k] != other.source[k]]
    if wrong:
        raise ValueError(f"{other.directory}: another {', '.join(wrong)}")


def read_halfway(directory: Path, data: Views, main: Run) -> tuple[Run, Row]:
    scope = replace(scope_of(NAME), samplers=(REGISTERED,))
    (found,), _, errors = read_runs(directory, data, scope, HALFWAY)
    require_kin(main, found)
    name = f"updates-{HALFWAY}"
    return replace(found, name=name), {name: errors[found.name]}


def read_both(
    run: Path, geometry: Path, data: Views
) -> tuple[dict[Sampler, Run], Run, Row]:
    """The four compared runs, the registered one first, this one again in the other job,
    and the errors of the jobs."""
    scope = scope_of(NAME)
    first, _, errors = read_runs(run, data, scope)
    both = replace(scope, samplers=(REGISTERED, GEOMETRY_ONLY))
    (again, second), _, more = read_runs(geometry, data, both)
    require_kin(first[0], second, ("checkpoint", "updates"))
    more[AGAIN] = more.pop(NAME)  # that of ``run`` is the result
    made = {r.source["sampler"]: r for r in (*first, second)}
    chosen = {s: made[s.name] for s in (REGISTERED, GEOMETRY_ONLY, *BESIDE)}
    errors |= more
    again = replace(again, name=AGAIN)
    kept = (*chosen.values(), again)
    return chosen, again, {r.name: errors[r.name] for r in kept}


def moments_of(path: Path, run: Run) -> Statistics:
    """From any checkpoint of this training: they never change."""
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    source = run.source
    if (saved["config"], saved["commit"]) != (
        source["config"],
        source["training_commit"],
    ):
        raise ValueError(f"{path}: of another training")
    return saved_statistics(saved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--halfway", type=Path, help="with the weights on the way")
    parser.add_argument("--estimates", type=Path, help="of the steps of GEOMETRY")
    parser.add_argument("--halfway-estimates", type=Path, help="of those of HALFWAY")
    parser.add_argument("--events", type=Path, help="the event table, for ESTIMATES")
    parser.add_argument("--moments", type=Path, help="a checkpoint, for ESTIMATES")
    parser.add_argument("--root", type=Path, required=True, help="the versions")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len({x is None for x in (args.estimates, args.events, args.moments)}) > 1:
        parser.error("--estimates, --events and --moments go together")
    if args.halfway_estimates and not (args.halfway and args.estimates):
        parser.error("--halfway-estimates needs --halfway and --estimates")
    torch.set_num_threads(1)
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = scope_of(NAME).views(args.root, source, args.frames)
    contacts = Contacts(args.contacts, source)
    chosen, repeat, errors = read_both(args.run, args.geometry, data)
    runs = [*chosen.values(), repeat]
    labels = {chosen[s].name: LABELS[s] for s in chosen} | {AGAIN: AGAIN_LABEL}
    notes = NOTES
    if args.halfway:
        reference, more = read_halfway(args.halfway, data, runs[0])
        runs.append(reference)
        errors |= more
        labels[reference.name] = HALFWAY_LABEL
        notes = NOTES | dict(halfway=HALFWAY_NOTE)
    body, body_sha256 = Body.load(args.ckpt, torch.device("cpu"))
    views = {r["file"]: r for rows in data.scored_rows().values() for r in rows}
    reader = None
    if args.estimates:
        made = {MAIN: (args.geometry, args.estimates, REGISTERED)}
        made[GEOMETRY] = (args.geometry, args.estimates, GEOMETRY_ONLY)
        if args.halfway_estimates:
            made[ON_THE_WAY] = (args.halfway, args.halfway_estimates, REGISTERED)
        reader = Reader(
            data,
            body,
            EventTable(args.events, file_sha256(args.events), source.manifest_sha),
            {k: Generation(run, seen, s) for k, (run, seen, s) in made.items()},
            args.run,
            moments_of(args.moments, runs[0]),
        )
    identity = dict(
        main=NAME,
        labels=labels,
        generation_seed=SEED,
        replicates=REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED,
        runs={r.name: r.source for r in runs},
        predictions_sha256={
            r.name: {f: file_sha256(r.prediction(v)) for f, v in views.items()}
            for r in runs
        },
        inputs_sha256=source.manifest_sha,
        teacher_sha256=data.teacher.sha256,
        contacts_sha256=contacts.sha256,
        body_sha256=body_sha256,
        code_sha256={
            str(p.relative_to(PACKAGE)): file_sha256(p)
            for p in (Path(__file__), *CODE, *(MEASURED_BY if reader else ()))
        },
        estimates=reader.identity() if reader else None,
    )
    if finished(args.output, "visual.json", identity):
        return
    first, second = (
        steps_of(args.geometry, sampler, data)
        for sampler in (REGISTERED, GEOMETRY_ONLY)
    )
    # Before any score: whether the two jobs may be compared at all.
    checks = dict(
        repeated=repeated(args.run, args.geometry, data, body),
        before_any_drawing=before_any_drawing(first, second),
    )
    rows: list[Row] = []
    cover: dict[str, Row] = {}
    with publish(args.output) as directory:
        if reader:
            names = LABELS[REGISTERED], LABELS[GEOMETRY_ONLY], HALFWAY_LABEL
            write(directory, reader, dict(zip(reader.made, names, strict=False)))
        for file, row in views.items():
            fixed = predicted(row, runs, [], None, data, body)
            found, cover[file] = score_view(
                row, fixed, data, contacts, body, in_the_image
            )
            rows.extend(found)
            print(file, flush=True)
        records = data.teacher.records
        clips = {file: row["clip"] for file, row in views.items()}
        result: Row = (
            identity
            | checks
            | tables.report(rows, cover, views, records, NAME, notes)
            | dict(steps=step_by_step(first, second, clips))
        )
        made_together(rows, result, cover, views, records)
        for name, its in result["sets"].items():
            own = [r for r in rows if name in tables.sets_of(views[file_of(r)])]
            its |= counts(own, NAME)
        result["job"] = against_the_job(result["sets"], errors)
        result["verdict"] = verdict(result["sets"])
        result["expected"] = expected(result["sets"])
        save_json(rows, directory / "views.json")
        save_json(result, directory / "visual.json")
        text = markdown(result)
        (directory / "visual.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
