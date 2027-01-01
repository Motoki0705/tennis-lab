"""The generation that was chosen with C, for C, D and E, and beside the registered one.

E036.md has fixed all of this before D, E and A had any score. ``lasting_tables`` chooses
the generation, and here it is only taken, so none that failed on match_006 comes through.
The registered generation stays the result. Its comparison, of the same weights and made
by the same code, is needed first, and its main errors stand beside those of the chosen
one. A draws nothing. It keeps the registered generation, and is the only condition that
is compared with another one than its own.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object

from ..allmatch.tables import Run
from ..features.inputs import Row
from ..selfcorrect.config import NAME
from ..selfcorrect.lasting_tables import CARRIED, DRAWN, LABELS, MOVING, SHORT
from ..selfcorrect.score import LASTING, REGISTERED, Sampler
from ..selfcorrect.summary import ERRORS, grid, number

ALONE = "e036-a"
# Of the same weights, whatever was generated from them.
WEIGHTS = ("run", "checkpoint", "training_commit", "updates", "config", "features")
SAME = (
    "settings",
    "replicates",
    "bootstrap_seed",
    "inputs_sha256",
    "teacher_sha256",
    "event_table_sha256",
    "body_sha256",
    "code_sha256",
)
# What else is in C − A than the drawings.
MIXED = {
    CARRIED: "絵の直しを、絵を読まないステップにも持ち越して足す効果",
    DRAWN: "投影を、描いた時のまま止める効果",
    MOVING: "絵を、描いた後のステップでも読み続ける効果",
    SHORT: "4 ステップと 16 ステップの違い",
}
READS = "最後のステップが絵を読むので、絵を読んだ値（主の最後のステップは読まない）"
HEADS = {
    CARRIED: "主と同じ値。足すのは球と骨盤の位置だけで、ヘッドの出力は変わらない",
    DRAWN: READS,
    MOVING: f"{READS}。しかも、絵と投影の位置がずれた、学習で見ていない組から出る",
    SHORT: f"{READS}。最後のステップの時刻も s = 0.75 で、主の 0.94 と違う",
}
# The error of the acceleration of the ball, as a multiple of that of the registered
# generation: C on 9 views of match_001, before any choice. See E036.md.
ACCELERATION = {CARRIED: "1.04", SHORT: "1.64"}


def adopted(directory: Path, runs: Mapping[str, Path]) -> tuple[Sampler, str]:
    """The generation of the verdict of ``lasting_tables``, and the digest of the file.
    ``runs`` are the evaluations by condition. That of C has to be the one of the choice."""
    path = directory / "lasting.json"
    result = json_object(path.read_bytes(), "lasting")
    verdict = result["verdict"]
    if not verdict["adopted"]:
        raise ValueError(f"{path}: no generation was adopted: {verdict}")
    (sampler,) = (s for s in LASTING if s.name == verdict["chosen"])
    if NAME in runs:
        found = file_sha256(runs[NAME] / "summary.json")
        if found != result["runs"]["lasting"]["summary_sha256"]:
            raise ValueError(f"{runs[NAME]}: not the generations of {path}")
    return sampler, file_sha256(path)


def require_same_weights(main: Row, runs: Iterable[Run], identity: Row) -> None:
    """``main`` is the comparison of the registered generations, of the same conditions."""
    apart = [key for key in SAME if main[key] != identity[key]]
    if apart:
        raise ValueError(f"the main comparison has other {', '.join(apart)}")
    for run in runs:
        its = main["runs"].get(run.name)
        if its is None:
            raise ValueError(f"the main comparison is without {run.name}")
        if its["sampler"] != REGISTERED.name or any(
            its[key] != run.source[key] for key in WEIGHTS
        ):
            raise ValueError(f"{run.name}: other weights than in the main comparison")
        if run.source["sampler"] == REGISTERED.name:
            digests = identity["predictions_sha256"][run.name]
            if main["predictions_sha256"][run.name] != digests:
                raise ValueError(f"{run.name}: other predictions than in the main one")


def generation(result: Row) -> Sampler:
    name = result["chosen"]["generation"]
    return next(s for s in LASTING if s.name == name)


def letters(result: Row) -> dict[str, str]:
    """As the tables name the runs. A has another generation there than the others."""
    its: dict[str, str] = result["letters"]
    if "chosen" not in result:
        return its
    return its | {ALONE: f"{its[ALONE]}、主の生成"}


def beside_the_pairs(result: Row) -> dict[str, str]:
    """What a reader of each difference has to know, beyond what it measures."""
    if "chosen" not in result:
        return {}
    sampler = generation(result)
    known = {
        "C − A": "**A は主の生成のまま**なので、生成の違いも混ざる"
        f"（{MIXED[sampler]}）。生成は C の結果で選んだので、C に有利",
        "D − C": "生成は C の 001 の val で選んだので、001 では C に有利になりうる",
    }
    if times := ACCELERATION.get(sampler):
        known["E − D"] = (
            f"球の加速度の誤差は、この生成だけで主の {times} 倍になる（C、手元の 9 視点）。"
            "物理の損失はその分を縛らないので、加速度と jerk の差は主での差より小さく見えうる"
        )
    return known


def markdown(result: Row) -> list[str]:
    """The main errors of both generations, before all that is of the chosen one alone."""
    sampler, names = generation(result), result["letters"]
    text = [
        "**主の値ではない。** 主の生成は「16 ステップ・4 ステップごと」のまま変えない。主の判定も、"
        "主どうしの差でする。ここは、E036.md の決まりで C から選んだ生成"
        f"「{LABELS[sampler]}」（{sampler.name}）を、D・E にもそのまま当てた値。"
        "D・E・A の結果では選び直さない。",
        "",
    ]
    if result["thresholds"]:
        text += [f"接触と打った人（D・E のヘッド）は、{HEADS[sampler]}。", ""]
    text += ["## 主と、選んだ生成", ""]
    for part, found in result["beside_main"].items():

        def row(
            title: str, its: Row, sign: bool, clips: int = found["clips"]
        ) -> list[str]:
            return [title, *(number(its[k], d, clips, sign) for _, k, d in ERRORS)]

        rows = []
        for name, its in found["scores"].items():
            rows.append(row(f"{names[name]}、主", its["main"], False))
            if "chosen" in its:  # not for A
                rows.append(row(f"{names[name]}、選んだ生成", its["chosen"], False))
                rows.append(row(f"{names[name]}、選んだ生成 − 主", its["gain"], True))
        for pair, its in found["differences"].items():
            rows.append(row(f"{pair}、主", its["main"], True))
            mixed = "（A は主のまま）" * pair.endswith(names[ALONE])
            rows.append(row(f"{pair}、選んだ生成{mixed}", its["chosen"], True))
        heads = [head for head, _, _ in ERRORS]
        text += [f"### {part}", "", *grid(["", *heads], rows)]
    return text
