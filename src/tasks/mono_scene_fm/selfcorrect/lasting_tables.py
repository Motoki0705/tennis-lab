"""Whether the gain of a drawing can be kept: the generations of ``LASTING``. CPU only.

``--lasting`` is their job. Its ``CARRIED`` also has the errors of the path without what
was added to it, which is the registered generation again. All differences are to that
one, of the same job. ``--geometry`` is an earlier job with the registered one and the
errors of all its steps. Nothing is written if the two are further apart than
``steps.ACROSS``, or steps that have to be the same in one job than ``steps.LIMITS``.

Views are averaged within their clip, and then the clips. The intervals draw the clips
again. The two matches are never averaged with one another.

One generation is chosen from the validation of match_001 alone, and match_006 then says
whether that one is adopted. The line, the choice and the predictions are those that
E035.md has fixed before the job. With ``--partial``, a job that has not finished
match_006 gives the choice alone.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import load_json, save_json

from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from .cause_tables import (
    HELD_OUT,
    PLACES,
    SAME,
    SETS,
    TITLES,
    VAL,
    Generation,
    apart,
    mean_of,
    name_of,
    require_kin,
)
from .score import BEFORE, LASTING, REGISTERED, SHOWN, STEADY, Sampler
from .steps import ACROSS, LIMITS
from .steps_summary import gaps
from .summary import grid, number

CARRIED, DRAWN, MOVING, SHORT = LASTING
LABELS = {
    REGISTERED: "主",
    CARRIED: "P1 持ち越し",
    DRAWN: "P2a 持ち続ける、描いた時のまま",
    MOVING: "P2b 持ち続ける、今の推定",
    SHORT: "P3 4 ステップで毎回読む",
}
STEADINESS = ("shake_px", "smpl22_accel_mm")
KEYS = (*SHOWN, *STEADINESS)
COLUMNS = (
    ("球 m", "ball_m", 3),
    ("骨盤 m", "pelvis_m", 3),
    ("MPJPE mm", "mpjpe_mm", 1),
    ("画面の揺れ px", "shake_px", 2),
    ("22関節の加速度の誤差 mm/フレーム²", "smpl22_accel_mm", 1),
)
# The line of E035.md.
WORSE_POSE = 0.5  # mm
WORSE_MOTION = 1.2  # times that of the registered one
CRITERIA = {
    "ball_m": "球が良い",
    "pelvis_m": "骨盤が良い",
    "mpjpe_mm": "MPJPE の悪化が 0.5 mm 以内",
    "shake_px": "揺れの悪化が 20% 以内",
    "smpl22_accel_mm": "加速度の誤差の悪化が 20% 以内",
}
# Its predictions: the errors, the difference of the pose, and the shake as a ratio.
EXPECTED: dict[Sampler, dict[str, dict[str, tuple[float, float]]]] = {
    CARRIED: {
        VAL: dict(ball_m=(0.64, 0.66), pelvis_m=(0.355, 0.375)),
        HELD_OUT: dict(ball_m=(0.415, 0.43), pelvis_m=(0.255, 0.27)),
    },
    DRAWN: {
        VAL: dict(ball_m=(0.64, 0.665), pelvis_m=(0.36, 0.385)),
        HELD_OUT: dict(ball_m=(0.415, 0.435), pelvis_m=(0.252, 0.275)),
    },
    MOVING: {
        VAL: dict(ball_m=(0.655, 0.69), pelvis_m=(0.375, 0.41)),
        HELD_OUT: dict(ball_m=(0.43, 0.46), pelvis_m=(0.265, 0.295)),
    },
    SHORT: {
        VAL: dict(ball_m=(0.64, 0.67), pelvis_m=(0.36, 0.39)),
        HELD_OUT: dict(ball_m=(0.42, 0.44), pelvis_m=(0.255, 0.275)),
    },
}
BESIDE_MAIN = {
    CARRIED: dict(mpjpe_mm=(0.0, 0.0), shake_px=(1.03, 1.12)),
    DRAWN: dict(mpjpe_mm=(-0.6, 0.3), shake_px=(0.9, 1.1)),
    MOVING: dict(mpjpe_mm=(-0.6, 0.5), shake_px=(0.9, 1.2)),
    SHORT: dict(mpjpe_mm=(-3.3, -1.7), shake_px=(1.5, 1.8)),
}


def finished(directory: Path) -> list[str]:
    """The sets that all generations have. A job writes the file of a set at its end."""
    return [
        part
        for part in SETS
        if all((directory / s.name / part / "views.json").exists() for s in LASTING)
    ]


def read(directory: Path, sampler: Sampler, parts: list[str]) -> Generation:
    place = directory / sampler.name
    return Generation(
        sampler,
        {p: {name_of(r): r for r in load_json(place / p / "views.json")} for p in parts},
    )


def with_all(rows: Mapping[str, Row]) -> dict[str, Row]:
    """One record of all that a scene is measured by."""
    return {k: r | dict(metrics=r["metrics"] | r[STEADY]) for k, r in rows.items()}


def path_of(carried: Generation) -> Generation:
    """The registered generation, as ``CARRIED`` has it before it adds anything."""
    views = {
        part: with_all({name: r | r[BEFORE] for name, r in rows.items()})
        for part, rows in carried.views.items()
    }
    return Generation(REGISTERED, views)


def generations(
    directory: Path, parts: list[str]
) -> tuple[Generation, dict[Sampler, Generation]]:
    """The registered one, and those of ``LASTING``."""
    made = {s: read(directory, s, parts) for s in LASTING}
    return path_of(made[CARRIED]), {
        s: Generation(s, {p: with_all(rows) for p, rows in g.views.items()})
        for s, g in made.items()
    }


# The rules of E035.md


def on_the_line(gap: Row, times: Row) -> dict[str, bool]:
    """What of the line holds in one match. ``gap`` are the differences to the registered
    one, and ``times`` how many times its mean a mean is."""

    def better(cell: Row) -> bool:
        return cell["ci95"] is not None and cell["ci95"][1] < 0

    return dict(
        {key: better(gap[key]) for key in PLACES},
        mpjpe_mm=gap["mpjpe_mm"]["mean"] <= WORSE_POSE,
        **{key: times[key] <= WORSE_MOTION for key in STEADINESS},
    )


def choose(sets: Row) -> Row:
    """The least error in the ball and in the pelvis, as shares of the registered one, of
    those on the line in match_001. Then the line again, for this one in match_006."""
    here = sets[VAL]["generations"]
    passed = {
        name: sum(its["times"][k] for k in PLACES) / len(PLACES)
        for name, its in here.items()
        if all(its["line"].values())
    }
    chosen = min(passed, key=lambda name: passed[name]) if passed else None
    adopted = None
    if chosen is None:
        adopted = False
    elif HELD_OUT in sets:
        adopted = all(sets[HELD_OUT]["generations"][chosen]["line"].values())
    return dict(on_the_line=passed, chosen=chosen, adopted=adopted)


def guesses(sets: Row) -> list[Row]:
    found = []

    def guess(name: str, part: str, key: str, value: float, span: Row) -> None:
        low, high = span[key]
        row = dict(generation=name, set=part, metric=key, value=value, span=[low, high])
        found.append(row | dict(right=low <= value <= high))

    for sampler, expected in EXPECTED.items():
        for part, its in sets.items():
            own = its["generations"][sampler.name]
            for key in PLACES:
                value = own["scores"][key]["mean"]
                guess(sampler.name, part, key, value, expected[part])
            beside = BESIDE_MAIN[sampler]
            pose = own["minus_main"]["mpjpe_mm"]["mean"]
            guess(sampler.name, part, "mpjpe_mm", pose, beside)
            guess(sampler.name, part, "shake_px", own["times"]["shake_px"], beside)
    return found


def of_the_set(part: str, main: Generation, made: Mapping[Sampler, Generation]) -> Row:
    generations = {}
    for sampler, its in made.items():
        gap = {k: mean_of(its.end(part, k) - main.end(part, k)) for k in KEYS}
        scores = {k: mean_of(its.end(part, k)) for k in KEYS}
        times = {
            k: scores[k]["mean"] / float(main.end(part, k).mean())
            for k in (*PLACES, *STEADINESS)
        }
        generations[sampler.name] = dict(
            scores=scores,
            seconds=its.seconds(part),
            minus_main=gap,
            times=times,
            line=on_the_line(gap, times),
            steps={
                k: [float(x) for x in its.curve(part, k).mean(0)] for k in SHOWN[:3]
            },
        )
    return dict(
        views=len(main.views[part]),
        clips=len(main.end(part, "pelvis_m")),
        main=dict(
            scores={k: mean_of(main.end(part, k)) for k in KEYS},
            steps={
                k: [float(x) for x in main.curve(part, k).mean(0)] for k in SHOWN[:3]
            },
        ),
        generations=generations,
    )


def summarize(lasting: Path, geometry: Path, *, partial: bool) -> Row:
    places = dict(lasting=lasting, geometry=geometry)
    summaries = {
        name: json_object((path / "summary.json").read_bytes(), name)
        for name, path in places.items()
    }
    require_kin(summaries)
    names = [s.name for s in LASTING]
    if summaries["lasting"]["planned"] != names:
        raise ValueError(f"{lasting}: planned other generations")
    parts = finished(lasting)
    if parts != [*SETS] and not (partial and parts == [VAL]):
        raise ValueError(f"{lasting}: only {parts or 'nothing'} is complete: --partial?")

    earlier = read(geometry, REGISTERED, parts)
    main, made = generations(lasting, parts)
    if any(
        g.views[p].keys() != earlier.views[p].keys() for g in made.values() for p in parts
    ):
        raise ValueError(f"{lasting}: other views than in {geometry}")
    # The first drawing is read in step 5, and the first step sees nothing before it.
    whole = range(1, REGISTERED.steps + 1)
    checks = dict(
        main_again=apart(main, earlier, whole, ACROSS),
        main_again_end=apart(main, earlier, (), ACROSS),
        **{
            s.name: apart(made[s], main, whole[:steps], LIMITS)
            for s, steps in {DRAWN: 5, MOVING: 5, SHORT: 1}.items()
        },
    )
    sets = {part: of_the_set(part, main, made) for part in parts}
    return dict(
        runs={
            name: dict(
                commit=s["commit"],
                job=s.get("job"),
                summary_sha256=file_sha256(places[name] / "summary.json"),
            )
            for name, s in summaries.items()
        },
        source={k: summaries["lasting"][k] for k in SAME if k != "config"},
        replicates=REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED,
        labels={s.name: label for s, label in LABELS.items()},
        checks=checks,
        sets=sets,
        verdict=choose(sets),
        guesses=guesses(sets),
    )


# What is written


def verdict(result: Row) -> list[str]:
    found, labels = result["verdict"], result["labels"]
    if found["chosen"] is None:
        return ["- **001 の val で線を満たした生成はない。採用なし。**", ""]
    passed = "、".join(
        f"{labels[name]}（{100 * (value - 1):+.1f}%）"
        for name, value in sorted(found["on_the_line"].items(), key=lambda x: x[1])
    )
    chosen = labels[found["chosen"]]
    end = {
        None: "006 はまだ終わっていないので、採用するかは決めない。",
        True: "006 でも線を満たしたので、**「検証で選んだ生成」として採用する。**",
        False: "006 で線を満たさないので、**採用なし。** 2 番目の生成には移らない。",
    }[found["adopted"]]
    return [
        f"- 001 の val で線を満たした生成（球と骨盤の誤差の、主からの変化の平均）: {passed}。",
        f"- **選んだ生成: {chosen}。** {end}",
        "",
    ]


def of_set(part: str, result: Row) -> list[str]:
    labels, its = result["labels"], result["sets"][part]
    main, made, clips = its["main"], its["generations"], its["clips"]
    heads = [head for head, _, _ in COLUMNS]

    def row(title: str, cells: Row, sign: bool = False) -> list[str]:
        return [title, *(number(cells[k], d, clips, sign) for _, k, d in COLUMNS)]

    lines = [f"## {TITLES[part]}（{clips} クリップ、{its['views']} 視点）", ""]
    lines += grid(
        ["生成", *heads, "秒／視点"],
        [
            [*row(labels[REGISTERED.name], main["scores"]), "–"],
            *(
                [*row(labels[name], x["scores"]), f"{x['seconds']:.1f}"]
                for name, x in made.items()
            ),
        ],
    )
    lines += ["主との対の差（負なら良い）:", ""]
    lines += grid(
        ["生成", *heads],
        (row(labels[name], x["minus_main"], sign=True) for name, x in made.items()),
    )
    lines += ["採用の線:", ""]
    lines += grid(
        ["生成", *CRITERIA.values(), "揺れ、主の何倍", "加速度の誤差、主の何倍"],
        (
            [
                labels[name],
                *("○" if x["line"][key] else "×" for key in CRITERIA),
                *(f"{x['times'][key]:.2f}" for key in STEADINESS),
            ]
            for name, x in made.items()
        ),
    )
    for head, key, digits in COLUMNS[:3]:
        lines += [f"### ステップごとの{head}", ""]
        curves = {REGISTERED.name: main} | {
            name: x for name, x in made.items() if name != SHORT.name
        }
        lines += grid(
            ["ステップ", *(labels[name] for name in curves)],
            (
                [str(k + 1), *(f"{x['steps'][key][k]:.{digits}f}" for x in curves.values())]
                for k in range(REGISTERED.steps)
            ),
        )
        short = "、".join(f"{x:.{digits}f}" for x in made[SHORT.name]["steps"][key])
        lines += [f"{labels[SHORT.name]}の 1〜4 ステップ目: {short}。", ""]
    return lines


def markdown(result: Row) -> str:
    lines = [
        "# 描き直しを読んだ後の直しを保つ生成",
        "",
        "- 平均は、クリップの中の視点を平均してから、クリップで平均した値。[ ] はクリップを"
        "再抽出した 95% 区間。2 つの試合は合わせて平均しない。",
        "- 主は、同じジョブの中の、P1 が足す前の値。",
        "- 001 の val と 006 を見て考えた生成なので、良くても「検証で選んだ生成」。P1 の 006 は、"
        "ほぼ同じ計算を先に見ている。",
        "",
        "## 登録した判定",
        "",
        *verdict(result),
        "## 予想が当たったか",
        "",
    ]
    names = dict(
        ball_m="球 m",
        pelvis_m="骨盤 m",
        mpjpe_mm="MPJPE、主との差 mm",
        shake_px="揺れ、主の何倍",
    )
    lines += grid(
        ["生成", "試合", "指標", "予想", "値", ""],
        (
            [
                result["labels"][g["generation"]],
                TITLES[g["set"]],
                names[g["metric"]],
                "〜".join(f"{x:g}" for x in g["span"]),
                f"{g['value']:.3f}",
                "当たり" if g["right"] else "外れ",
            ]
            for g in result["guesses"]
        ),
    )
    for part in result["sets"]:
        lines += of_set(part, result)
    lines += ["## 同じはずの生成の確かめ", ""]
    titles = {
        "main_again": "P1 が足す前と、先のジョブの主、全部のステップ",
        "main_again_end": "同じ、最後の値",
        DRAWN.name: "P2a と主、1〜5 ステップ目、同じジョブ",
        MOVING.name: "P2b と主、1〜5 ステップ目、同じジョブ",
        SHORT.name: "P3 と主、1 ステップ目、同じジョブ",
    }
    for name, found in result["checks"].items():
        text = "全部同じ" if found["same"] else f"誤差の違いの最大は {gaps(found)}"
        lines.append(f"- {titles[name]}（{found['compared']} か所）: {text}。")
    return "\n".join([*lines, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lasting", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.lasting, args.geometry, partial=args.partial)
    with publish(args.output) as pending:
        save_json(result, pending / "lasting.json")
        text = markdown(result)
        (pending / "lasting.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
