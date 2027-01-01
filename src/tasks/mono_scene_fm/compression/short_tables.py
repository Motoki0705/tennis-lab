"""Do decoded features change a short training more than another seed does? CPU only.

python -m src.tasks.mono_scene_fm.compression.short_tables JOB --output DIRECTORY

``JOB`` has the results of ``short``. The lines and how to read them are in E037, written
before any value: a scheme passes where its mean growth of the error is within ``R``, the
larger end of the interval between the two trainings on the stored features, or where the
upper end of its own interval is at most the line. It has to pass in both segments and for
all three errors, without a surge of the gradients. Where only ``R`` lets it pass and is
above the line itself, the table says that a harm as large as the line would not be seen.

The losses of the updates stand apart from those of the validation views. They have no part
in the decision.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import load_json, save_json

from ..evaluation.common import over_rallies
from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..features.inputs import Row
from ..selfcorrect.cause_tables import VAL
from ..selfcorrect.job import SUMMARY
from ..selfcorrect.score import GEOMETRY_ONLY, SHOWN
from . import fixed_tables as fixed
from .fixed import BASE
from .fixed_tables import PLACES, TITLES, UNITS, by_clip, cell, name_of, plain
from .short import LOSSES, METRICS, SAME, SEED, START, VIEWS, on_stored

# The upper end of the interval may not be above these.
LINES = dict(ball_m=0.02, pelvis_m=0.02, mpjpe_mm=2.0)
SURGE = 2.0  # times the larger of the two trainings on the stored features
PARTS = 4  # of a segment, for the losses of its updates
TERMS = ("total", "first/ball", "first/pelvis", "first/root", "first/body")
NAMES = dict(zip(TERMS, ("全体", "球", "骨盤", "体の向き", "関節の回転"), strict=True))


def grid(heads: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    found: list[str] = fixed.grid(heads, rows)
    return found


def lines(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines()]


class Trained:
    """The updates and the scores of one segment."""

    def __init__(self, directory: Path, planned: Row, scheme: str):
        self.directory, self.planned, self.scheme = directory, planned, scheme
        self.labels = (BASE, SEED, scheme)
        self.rows = {x: lines(directory / x / METRICS) for x in self.labels}
        start, count = planned["start"], planned["updates"]
        for label, rows in self.rows.items():
            if [r["step"] for r in rows] != list(range(start + 1, start + count + 1)):
                raise ValueError(f"{directory.name}, {label}: not all of its updates")
        for usual, other, its in zip(*self.rows.values(), strict=True):
            # What is drawn differs in the other seed alone.
            for row, keys in ((other, SAME[:-1]), (its, SAME)):
                if wrong := [k for k in keys if row[k] != usual[k]]:
                    raise ValueError(f"Update {usual['step']}: another {wrong}")

    def errors(self, label: str, sampler: str) -> Row:
        rows = lines(self.directory / label / sampler / VIEWS)
        names = [name_of(r) for r in rows]
        clips = {r["clip"] for r in rows}
        if (len(set(names)), len(clips)) != fixed.SIZES[VAL]:
            raise ValueError(f"{label}: {len(rows)} views of {len(clips)} clips")
        return by_clip(rows, [r["metrics"] for r in rows])

    def gradients(self) -> Row:
        found = {}
        for label, rows in self.rows.items():
            norms = [r["grad_norm_before_clip"] for r in rows]
            found[label] = dict(
                median=float(np.median(norms)),
                p99=float(np.quantile(norms, 0.99)),
                max=max(norms),
            )
        limits = {
            k: SURGE * max(found[BASE][k], found[SEED][k]) for k in ("p99", "max")
        }
        surge = any(found[self.scheme][k] > limit for k, limit in limits.items())
        return dict(norms=found, limits=limits, surge=surge)

    def losses(self) -> Row:
        """The same view for all three in every update, and for the scheme the same draws."""
        result: Row = {}
        usual = self.rows[BASE]
        for term in TERMS:
            parts = []
            for chosen in np.array_split(np.arange(len(usual)), PARTS):
                stored = np.array([usual[i]["train"][term] for i in chosen])
                part: Row = dict(
                    updates=[usual[chosen[0]]["step"], usual[chosen[-1]]["step"]],
                    stored=float(stored.mean()),
                )
                for name, label in (("seed", SEED), ("scheme", self.scheme)):
                    rows = self.rows[label]
                    its = np.array([rows[i]["train"][term] for i in chosen]) - stored
                    part[name] = dict(
                        mean=float(its.mean()), size=float(np.abs(its).mean())
                    )
                part["scheme_over_seed"] = part["scheme"]["size"] / part["seed"]["size"]
                parts.append(part)
            result[term] = parts
        return result

    def weights(self) -> list[Row]:
        looks = [r for r in self.rows[BASE] if "weights_moved" in r]
        others = (
            {r["step"]: r["weights_apart"] for r in rows if "weights_apart" in r}
            for rows in (self.rows[SEED], self.rows[self.scheme])
        )
        seed, scheme = others
        return [
            dict(
                step=r["step"],
                moved=r["weights_moved"],
                seed=seed[r["step"]],
                scheme=scheme[r["step"]],
            )
            for r in looks
        ]

    def log(self, scheme: str) -> Row:
        """The training on the stored features beside that of E035. It is the same one, so
        their distance is what the GPU changes by itself. That of the scheme to the stored
        features is measured the same way."""
        found = [r["of_the_log"] for r in self.rows[BASE] if "of_the_log" in r]
        totals = (
            [r["train"]["total"] for r in self.rows[label][: len(found)]]
            for label in (BASE, scheme)
        )
        apart = [abs(c - a) / abs(a) for a, c in zip(*totals, strict=True)]
        looks = lines(self.directory / LOSSES)
        before = [r for r in looks if "of_the_log" in r]
        return dict(
            updates=len(found),
            same_bits=sum(r["same_bits"] for r in found),
            largest_relative=max(r["relative"] for r in found),
            first_relative=found[0]["relative"],
            same_loss=sum(r["relative"] == 0 for r in found),
            median_relative=float(np.median([r["relative"] for r in found])),
            scheme=dict(largest=max(apart), median=float(np.median(apart))),
            val_same=[r["losses"][BASE] == r["of_the_log"] for r in before],
        )


def decided(seed: Row, scheme: Row) -> Row:
    """By the lines of E037 alone, for one segment."""
    found = {}
    for key, line in LINES.items():
        for its in (seed[key], scheme[key]):
            if its["ci95"] is None or its["rallies"] != fixed.SIZES[VAL][1]:
                raise ValueError("A line needs the interval over all clips")
        limit = max(abs(x) for x in seed[key]["ci95"])
        mean, high = scheme[key]["mean"], scheme[key]["ci95"][1]
        below, within = high <= line, mean <= limit
        found[key] = dict(
            mean=mean,
            high=high,
            line=line,
            range=limit,
            below_the_line=below,
            within_the_range=within,
            passed=below or within,
            unseen=within and not below and limit > line,
        )
    return found


def of_a_segment(directory: Path, planned: Row, scheme: str, complete: bool) -> Row:
    """Without the reference of the scheme on the stored features, if the job has ended
    before it was ``complete``."""
    its = Trained(directory / planned["name"], planned, scheme)
    scores: Row = {}
    for sampler in planned["samplers"]:
        labels = [*its.labels]
        if complete:
            labels.append(on_stored(scheme))
        if planned["start"] and sampler == GEOMETRY_ONLY.name:
            labels.append(START)
        errors = {x: its.errors(x, sampler) for x in labels}
        scores[sampler] = dict(
            errors={x: {k: e["mean"][k] for k in SHOWN} for x, e in errors.items()},
            differences={
                x: over_rallies(e["clips"], errors[BASE]["clips"])
                for x, e in errors.items()
                if x != BASE
            },
        )
    chosen = planned["samplers"][-1]
    differences = scores[chosen]["differences"]
    gradients = its.gradients()
    found = decided(differences[SEED], differences[scheme])
    return dict(
        planned=planned,
        scores=scores,
        decided_by=chosen,
        lines=found,
        gradients=gradients,
        passed=all(x["passed"] for x in found.values()) and not gradients["surge"],
        losses=its.losses(),
        val=lines(directory / planned["name"] / LOSSES),
        weights=its.weights(),
        log=its.log(scheme),
    )


def summarize(directory: Path) -> Row:
    """Of every segment that has been scored. Only all of them are a decision."""
    summary = load_json(directory / SUMMARY)
    done = summary["segments"]
    if not done:
        raise ValueError(f"{directory}: no segment has been scored")
    scheme = summary["scheme"]
    segments = {
        planned["name"]: of_a_segment(
            directory, planned, scheme, "all" in done[planned["name"]]
        )
        for planned in summary["planned"]
        if planned["name"] in done
    }
    whole = len(segments) == len(summary["planned"])
    return dict(
        scheme=scheme,
        job={k: summary.get(k) for k in ("commit", "job", "gpu", "seconds", "memory")},
        seconds=done,
        ema=summary["ema"],
        another_seed=summary["another_seed"],
        summary_sha256=file_sha256(directory / SUMMARY),
        bootstrap=dict(replicates=REPLICATES, seed=BOOTSTRAP_SEED),
        segments=segments,
        passed=all(s["passed"] for s in segments.values()) if whole else None,
    )


def signed(x: float, key: str) -> str:
    _, factor, digits = UNITS[key]
    return f"{factor * x:+.{digits}f}"


def of_the_lines(segment: Row, scheme: str) -> list[str]:
    its = segment["scores"][segment["decided_by"]]["differences"]
    rows = []
    for key, x in segment["lines"].items():
        unit = UNITS[key][0]
        how = "線の内" if x["below_the_line"] else "範囲の内"
        if x["unseen"]:
            how += f"。{signed(x['line'], key)} {unit} の悪化は見分けられない"
        rows.append(
            [
                f"{TITLES[key]} {unit}",
                cell(its[SEED][key], key),
                signed(x["range"], key),
                cell(its[scheme][key], key),
                signed(x["line"], key),
                f"合格（{how}）" if x["passed"] else "不合格",
            ]
        )
    heads = ["", "(b)−(a)", "範囲 R", "(c)−(a)", "線", "判定"]
    return grid(heads, rows)


def of_the_errors(segment: Row) -> list[str]:
    rows = [
        [f"{label}、{sampler}", *(plain(e[k], 3 if k in PLACES else 2) for k in LINES)]
        for sampler, found in segment["scores"].items()
        for label, e in found["errors"].items()
    ]
    return grid(["", "球 m", "骨盤 m", "MPJPE mm"], rows)


def of_the_others(segment: Row, scheme: str) -> list[str]:
    rows = []
    for sampler, found in segment["scores"].items():
        for label, its in found["differences"].items():
            if sampler == segment["decided_by"] and label in (SEED, scheme):
                continue
            row = [f"{label} − {BASE}、{sampler}", *(cell(its[k], k) for k in LINES)]
            rows.append(row)
    heads = [f"{TITLES[k]} {UNITS[k][0]}" for k in LINES]
    return grid(["", *heads], rows)


def of_the_losses(segment: Row) -> list[str]:
    rows = []
    for term, parts in segment["losses"].items():
        for part in parts:
            first, last = part["updates"]
            rows.append(
                [
                    f"{NAMES[term]}、{first}〜{last}",
                    plain(part["stored"], 4),
                    f"{part['seed']['mean']:+.4f}",
                    f"{part['scheme']['mean']:+.4f}",
                    plain(part["seed"]["size"], 4),
                    plain(part["scheme"]["size"], 4),
                    plain(part["scheme_over_seed"], 3),
                ]
            )
    heads = [
        "損失、更新",
        "(a)",
        "(b)−(a) の平均",
        "(c)−(a) の平均",
        "(b)−(a) の大きさ",
        "(c)−(a) の大きさ",
        "大きさの比",
    ]
    return grid(heads, rows)


def of_the_val(segment: Row, labels: Sequence[str]) -> list[str]:
    rows = [
        [
            str(look["step"]),
            *(plain(look["losses"][x]["total"], 4) for x in labels),
            *(plain(look["losses"][x]["second/total"], 4) for x in labels),
        ]
        for look in segment["val"]
    ]
    heads = [f"{kind}、{x}" for kind in ("全体", "戻しあり") for x in labels]
    return grid(["更新", *heads], rows)


def of_the_gradients(segment: Row) -> list[str]:
    found = segment["gradients"]
    rows = [
        [label, *(plain(x[k], 2) for k in ("median", "p99", "max"))]
        for label, x in found["norms"].items()
    ]
    limits = found["limits"]
    rows.append(["線", "–", plain(limits["p99"], 2), plain(limits["max"], 2)])
    return grid(["勾配の大きさ（切り詰める前）", "中央値", "p99", "最大"], rows)


def of_the_weights(segment: Row) -> list[str]:
    looks = segment["weights"]
    chosen = sorted({0, *np.linspace(0, len(looks) - 1, 8).round().astype(int)})
    rows = [
        [
            str(looks[i]["step"]),
            plain(looks[i]["moved"], 4),
            plain(looks[i]["seed"], 4),
            plain(looks[i]["scheme"], 4),
        ]
        for i in chosen
    ]
    heads = ["更新", "(a) の動いた長さ", "(b) の離れ ÷ それ", "(c) の離れ ÷ それ"]
    return grid(heads, rows)


def of_the_log(segment: Row) -> str:
    log = segment["log"]
    val = {(): "", (True,): "始めの val の損失も同じ。"}.get(
        tuple(log["val_same"]), "**始めの val の損失は違う。**"
    )
    return (
        f"- 旧 C の記録との照合: (a) の {log['updates']} 更新のうち、損失と勾配の全部の桁が"
        f"同じ物は {log['same_bits']}。損失の差は、最初の更新で相対 "
        f"{log['first_relative']:.1e}、最大 {log['largest_relative']:.1e}。{val}"
        f"損失の合計が全部の桁で同じ更新は {log['same_loss']}。差の中央値は "
        f"{log['median_relative']:.1e}。同じ数え方で、(c)−(a) は中央値 "
        f"{log['scheme']['median']:.1e}、最大 {log['scheme']['largest']:.1e}。"
    )


def of_one(segment: Row, scheme: str) -> list[str]:
    planned = segment["planned"]
    labels = (BASE, SEED, scheme)
    verdict = "合格" if segment["passed"] else "不合格"
    surge = "あり" if segment["gradients"]["surge"] else "なし"
    title = "区間 2 描き直しの更新" if planned["start"] else "区間 1 基本 FM"
    first = planned["start"] + 1
    began = [
        f"`{START}` は {planned['start']} 更新目。正なら、その後の更新で良くなった。",
        "",
    ]
    return [
        f"## {title}（{first}〜{planned['start'] + planned['updates']} 更新）: {verdict}",
        "",
        f"- 判定に使う生成は `{segment['decided_by']}`。勾配の急増は{surge}。",
        of_the_log(segment),
        "",
        *of_the_lines(segment, scheme),
        "### 誤差（001 の val）",
        "",
        *of_the_errors(segment),
        "### ほかの差（参考）",
        "",
        *(began if planned["start"] else []),
        *of_the_others(segment, scheme),
        "### 勾配と重み",
        "",
        *of_the_gradients(segment),
        *of_the_weights(segment),
        "### 学習の例の損失（参考）",
        "",
        "3 本とも同じ例。「大きさ」は、更新ごとの差の絶対値の平均。(a) と (c) は抽選も同じ。"
        "**(b) は時刻とノイズも違うので、重みが同じでも差が出る。** 比が小さくても、"
        "重みの差が小さいとは言えない。重みの違いは、次の val の損失で見る。",
        "",
        *of_the_losses(segment),
        "### 001 の val の損失（参考、生の重み）",
        "",
        "時刻とノイズは、3 本とも全部の回で同じ。",
        "",
        *of_the_val(segment, labels),
    ]


def markdown(result: Row) -> str:
    scheme = result["scheme"]
    verdict = {
        True: "合格",
        False: "不合格",
        None: "まだ決められない（途中の区間まで）",
    }
    lines = [
        f"# 短い学習の比較: {scheme}",
        "",
        f"**{verdict[result['passed']]}**。(a) は {BASE}、(b) は {SEED}（抽選の seed "
        f"{result['another_seed']}）、(c) は {scheme}。EMA {result['ema']}。"
        "001 の val、11 クリップ・44 視点。[ ] は、クリップ単位の対応つき 95% 区間"
        "（1 万回）。正は悪化。",
        "",
    ]
    if result["job"]["seconds"] is None:
        text = "**ジョブは最後まで終わっていない。** 判定に使う値がそろった区間だけを載せる。"
        lines += [text, ""]
    for segment in result["segments"].values():
        lines += of_one(segment, scheme)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="a new directory")
    args = parser.parse_args()
    result = summarize(args.job)
    text = markdown(result)
    args.output.mkdir(parents=True)
    save_json(result, args.output / "short.json")
    (args.output / "short.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
