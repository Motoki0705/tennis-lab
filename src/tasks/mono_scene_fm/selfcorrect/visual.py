"""What the drawn estimates give to the finished network of E035. CPU only.

``--run`` is the evaluation with the registered samplers. ``--geometry`` is one of the
same weights with ``GEOMETRY_ONLY``: every step gets the same projected points and
displacements as in the registered one, and no step reads a drawing.

Both have to be the same but for that, or nothing is written. ``--geometry`` holds the
registered sampler again, and the four steps before the first drawing are those of the
registered one. Both have to come out within ``LIMITS`` in every view.

``--halfway`` puts the registered sampler with the weights after ``HALFWAY`` updates
beside them, for reference. It replaces nothing.

E035.md fixed the limits, the comparison and what it may say before any of its numbers.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import load_json, save_json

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
from ..evaluation.metrics import PRIMARY, distance
from ..evaluation.postprocess import load_prediction
from ..evaluation.report import aggregate
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from .config import NAME
from .data import Views
from .schedule import drawing_steps
from .scope import scope_of
from .score import GEOMETRY_ONLY, REGISTERED, SEED, Sampler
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

# Mean distances between two predictions of a view, of the ball, of the pelvis and of the
# 22 joints around it. The errors of the steps before any drawing get the same limits.
LIMITS = dict(ball_m=0.005, pelvis_m=0.005, mpjpe_mm=0.5)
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
    rallies=tables.NOTES["rallies"],
    match_006=tables.NOTES["match_006"],
)


def apart(run: Path, again: Path, row: Row, body: Body) -> Row:
    """Two predictions of the registered sampler for one view."""
    a, b = (load_prediction(p, row["frames"]) for p in (run, again))
    x, y = body(a), body(b)
    who = np.flatnonzero(occupied(row))
    return dict(
        view=row["file"],
        frames=row["frames"],
        same_bits=all(p.equal(q) for p, q in zip(a, b, strict=True)),
        ball_m=float(distance(x.ball, y.ball).mean()),
        pelvis_m=float(distance(x.pelvis, y.pelvis)[:, who].mean()),
        mpjpe_mm=1000 * float(distance(x.relative, y.relative)[:, who].mean()),
    )


def require_same(found: Sequence[Row], what: str) -> Row:
    """Within ``LIMITS``. Also refuses what is no number."""
    wrong = [r for r in found if any(not r[k] <= limit for k, limit in LIMITS.items())]
    if wrong or not found:
        raise ValueError(f"{what}: not those of the evaluation: {wrong}")
    largest = {k: max(r[k] for r in found) for k in LIMITS}
    return dict(compared=len(found), limits=LIMITS, largest=largest)


def repeated(run: Path, geometry: Path, data: Views, body: Body) -> Row:
    """The registered sampler in both jobs."""
    found = []
    for part, rows in data.scored_rows().items():
        first, again = (
            job / REGISTERED.name / part / "predictions" for job in (run, geometry)
        )
        found += [apart(first / r["file"], again / r["file"], r, body) for r in rows]
    checked = require_same(found, "The registered sampler again")
    return checked | dict(same_bits=all(r["same_bits"] for r in found), views=found)


Steps = dict[str, dict[str, list[Row]]]  # by set and then by file, the errors of a step


def steps_of(directory: Path, sampler: Sampler, data: Views) -> Steps:
    result: Steps = {}
    for part, rows in data.scored_rows().items():
        views = load_json(directory / sampler.name / part / "views.json")
        result[part] = {file_of(v): v["steps"] for v in views}
        if result[part].keys() != {r["file"] for r in rows} or any(
            [s["step"] for s in steps] != [*range(1, sampler.steps + 1)]
            for steps in result[part].values()
        ):
            raise ValueError(f"{directory}: expected every step of every view")
    return result


def before_any_drawing(main: Steps, geometry: Steps) -> Row:
    """The steps that no drawing has reached yet have the same input in both."""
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


def verdict(sets: Row) -> Row:
    """By the rule of E035.md, on the main errors: lower is better in all of them."""
    better, worse = [], []
    for part in FAILURES_IN:
        its = sets[part]["differences"]["scores"]
        cells = its[f"{NAME} minus {GEOMETRY_ONLY.name}"]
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
    return [*text, ""]


def of_set(name: str, result: Row) -> list[str]:
    found = result["sets"][name]
    labels, scores = result["labels"], found["scores"]
    clips = max(cell["rallies"] for cell in scores[NAME].values())
    differences = found["differences"]["scores"]
    others = [run for run in labels if run != NAME]
    geometry = GEOMETRY_ONLY.name
    relative = [ABSENT] * len(COLUMNS)
    for i, (_, key, _) in enumerate(COLUMNS):
        mean, base = differences[f"{NAME} minus {geometry}"][key], scores[geometry][key]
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
        "差（主 − 相手。負なら主が良い）:",
        "",
        *grid(
            ["相手", *heads],
            [
                *(
                    [
                        labels[r],
                        *numbers(
                            differences[f"{NAME} minus {r}"], COLUMNS, clips, sign=True
                        ),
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
        "4 歩目までは、2 つの生成の入力が同じ。",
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

    def gaps(found: Row) -> str:
        largest, limits = found["largest"], found["limits"]
        return "、".join(
            f"{METRICS[k][0]} {largest[k]:.2g}（上限 {limits[k]:g}）" for k in LIMITS
        )

    text = ["# 描き直し（Visual Feedback）は、学習済みの C に効いているか", ""]
    text += [
        *said(result["verdict"]),
        "値はクリップの平均で、[ ] は 95% 区間。2 つの試合は合わせて平均しない。",
        "",
        "2 つのジョブが同じ生成をしたことの確かめ:",
        "",
        f"- 主の生成をもう一度した {again['compared']} 視点の予測: "
        + (
            "ビット単位で同じ。"
            if again["same_bits"]
            else f"差の最大は {gaps(again)}。"
        ),
        f"- 最初の描画を読む前の歩の誤差、155 視点の {before['compared']} か所: "
        + ("全部同じ。" if before["same"] else f"差の最大は {gaps(before)}。"),
        "",
    ]
    for name in FAILURES_IN:
        text += of_set(name, result)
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


def read_both(run: Path, geometry: Path, data: Views) -> tuple[dict[Sampler, Run], Row]:
    """The four compared runs, the registered one first, and the errors of the jobs."""
    scope = scope_of(NAME)
    first, _, errors = read_runs(run, data, scope)
    both = replace(scope, samplers=(REGISTERED, GEOMETRY_ONLY))
    (_, second), _, more = read_runs(geometry, data, both)
    require_kin(first[0], second, ("checkpoint", "updates"))
    del more[NAME]  # that of ``run`` is the result
    made = {r.source["sampler"]: r for r in (*first, second)}
    chosen = {s: made[s.name] for s in (REGISTERED, GEOMETRY_ONLY, *BESIDE)}
    errors |= more
    return chosen, {r.name: errors[r.name] for r in chosen.values()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--halfway", type=Path, help="with the weights on the way")
    parser.add_argument("--root", type=Path, required=True, help="the versions")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = scope_of(NAME).views(args.root, source, args.frames)
    contacts = Contacts(args.contacts, source)
    chosen, errors = read_both(args.run, args.geometry, data)
    runs = list(chosen.values())
    labels, notes = {chosen[s].name: LABELS[s] for s in chosen}, NOTES
    if args.halfway:
        reference, more = read_halfway(args.halfway, data, runs[0])
        runs.append(reference)
        errors |= more
        labels[reference.name] = HALFWAY_LABEL
        notes = NOTES | dict(halfway=HALFWAY_NOTE)
    body, body_sha256 = Body.load(args.ckpt, torch.device("cpu"))
    views = {r["file"]: r for rows in data.scored_rows().values() for r in rows}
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
            str(p.relative_to(PACKAGE)): file_sha256(p) for p in (Path(__file__), *CODE)
        },
    )
    if finished(args.output, "visual.json", identity):
        return
    first = steps_of(args.run, REGISTERED, data)
    second = steps_of(args.geometry, GEOMETRY_ONLY, data)
    # Before any score: whether the two jobs may be compared at all.
    checks = dict(
        repeated=repeated(args.run, args.geometry, data, body),
        before_any_drawing=before_any_drawing(first, second),
    )
    rows: list[Row] = []
    cover: dict[str, Row] = {}
    with publish(args.output) as directory:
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
        for name, its in result["sets"].items():
            own = [r for r in rows if name in tables.sets_of(views[file_of(r)])]
            its |= counts(own, NAME)
        result["job"] = against_the_job(result["sets"], errors)
        result["verdict"] = verdict(result["sets"])
        save_json(rows, directory / "views.json")
        save_json(result, directory / "visual.json")
        text = markdown(result)
        (directory / "visual.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
