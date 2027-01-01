"""The scores of E035 or a condition of E036, from the predictions that ``score`` saved.
CPU only. RUN says itself which of them it is.

The tables, their sets, strata, intervals and failures are those of ``allmatch.tables``.
Beside the registered sampler stand the other ones: they started from the same noise, so
each has its differences over the same clips. None of them replaces the registered one.
E035 needs all of them. A condition of E036 may have the registered one alone.

``--reference`` puts E005 and E029 beside them on match_001, as in ``allmatch.tables``.
``shown`` in the result names the views that ``movies`` draws, by the rule that E035.md
fixed before the first score. ``--smoke`` reads the predictions of the trial, which mean
nothing, and says so in the result. Nothing else takes them.

The job has scored the same predictions on the GPU. Without the same errors nothing is
written. An OUTPUT that is already there stays if the same files made it, and stops the
call if not.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..allmatch import tables
from ..allmatch.contacts import Contacts
from ..allmatch.inputs import AllMatchInputs
from ..allmatch.tables import (
    FAILURES,
    FAILURES_IN,
    Run,
    by_error,
    file_of,
    label,
    predicted,
    require_views,
    score_view,
)
from ..evaluation.body import Body, Motion
from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..evaluation.metrics import Metrics, reprojection, shake
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..training.data import Example
from .config import NAME, SMOKE, Config
from .data import MODEL_INPUTS, Views
from .scope import Scope, scope_of
from .score import LASTING, REGISTERED, SEED, Sampler
from .score import SHOWN as MEASURED
from .summary import markdown

NOTES = tables.NOTES | dict(
    inputs=(
        "モデルの入力は、映像、シングルスかダブルスか、自分の途中の予測。外部の2D検出は読まない。"
        "カメラの校正は、自分の予測を投影して描くためだけに使い、採点と同じ校正である。"
        "予測は補正も平滑化もせずに採点する。"
    ),
    samplers=(
        f"主の値は {REGISTERED.name}（16歩、4歩ごとに描画）で、結果を見る前に固定した。ほかの歩数と頻度は、"
        "同じ重み・同じ初期ノイズで生成した。どれが良くても主の値は替えない。"
    ),
    drawing_only=(
        "投影した点を渡さずに描いた映像だけを戻す入力は、学習に一度も出ない。ここでも生成していない。"
    ),
    cost=(
        "秒と最大メモリは、生成の全部の歩と描き直しの分。元の映像の特徴の抽出と、映像の復号は含まない。"
    ),
    steps=(
        "steps は、各歩で推定した最終状態の誤差。学習では同じ時刻の予測を戻し、生成では1歩前の予測を戻す。"
    ),
)
ALONE = f"{REGISTERED.name} だけを生成した。結果を見る前に固定した主の設定で、ほかの歩数と頻度の値はない。"
WITHOUT_DRAWINGS = dict(
    inputs=(
        "モデルの入力は、映像、シングルスかダブルスか、自分の途中の予測の投影。予測は描画せず、映像として読み返さない。"
        "外部の2D検出は読まない。カメラの校正は、自分の予測を投影するためだけに使い、採点と同じ校正である。"
        "予測は補正も平滑化もせずに採点する。"
    ),
    samplers=f"16歩で、4歩ごとに変位の基準を取り直し、何も描かない。{ALONE}",
)
REFERENCE_NOTE = (
    "E005 と E029 は参考。同じ教師・同じ時刻で採点したが、どちらも match_001 だけを旧教師と旧校正で学習し、"
    "映像の特徴は V-JEPA 2.1 の ViT-G（E035 は ViT-B）。E005 の入力は映像だけ。E029 は選手と球の2D検出と"
    "カメラも読み、post2 はそれを使って予測を直す。post2 の係数はこの val で決めた。"
    "1視点あたりの学習の回数も違う（E005・E029 は約170回、E035 は反転を別に数えず約78回）。"
    "差には、データ・教師・校正・特徴・構成・回数の違いが全部入り、どれの効果かは分けられない。"
    "E005 と E029 の生成の時間とメモリは記録がない。"
)
AGREE = 1e-5  # relative, with the errors of the job
PACKAGE = Path(__file__).parents[1]
CODE = tuple(  # what makes the numbers and their text
    PACKAGE / name
    for name in (
        "selfcorrect/tables.py",
        "selfcorrect/summary.py",
        "allmatch/tables.py",
        "evaluation/common.py",
        "evaluation/compare.py",
        "evaluation/metrics.py",
        "evaluation/report.py",
    )
)
SMOKE_NOTE = "通し確認の予測。80更新の重みなので、どの数値にも意味はない。"


def left_out(
    camera: PinholeCamera, pred: np.ndarray, truth: np.ndarray, valid: np.ndarray
) -> Row:
    """The points that have no error in px: one behind the camera has no place in the
    image, and ``reprojection`` drops it."""
    _, front = camera.project(pred)
    _, seen = camera.project(truth)
    return dict(
        points=int(valid.sum()),
        behind=int((valid & seen & ~front).sum()),
        teacher_behind=int((valid & ~seen).sum()),
    )


def in_the_image(
    e: Example, truth: Motion, prediction: Motion
) -> tuple[Metrics, dict[str, Row]]:
    """What the tables of E034 leave out. ``prediction`` has the teacher's order."""
    valid = e.teacher["player_smpl_valid"]
    ball = e.teacher["ball_weight"] > 0
    found, right = (m.relative + m.pelvis[..., None, :] for m in (prediction, truth))
    every = np.broadcast_to(valid[..., None], found.shape[:-1])
    camera = e.camera()
    places: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = dict(
        ball=(prediction.ball, truth.ball, ball),
        pelvis=(prediction.pelvis, truth.pelvis, valid),
        smpl22=(found, right, every),
    )
    metrics = dict(
        ball_px=reprojection(camera, *places["ball"], "ball")["ball_px"],
        smpl22_px=reprojection(camera, *places["smpl22"], "smpl22")["smpl22_px"],
        shake_px=shake(e, prediction, valid),
        shake_teacher_px=shake(e, truth, valid),
    )
    located = e.teacher["player_pelvis_weight"] > 0
    return metrics, dict(
        projected={name: left_out(camera, *place) for name, place in places.items()},
        pelvis_times=dict(
            posed=int(valid.sum()), only_located=int((located & ~valid).sum())
        ),
    )


def summed(rows: Iterable[Row]) -> Row:
    """Whole numbers over the views."""
    total: dict[str, int] = defaultdict(int)
    for row in rows:
        for key, value in row.items():
            total[key] += value
    return dict(total)


def counts(rows: Sequence[Row], main: str) -> Row:
    """``projected`` is of every run. ``pelvis_times`` are those of the teacher."""
    runs: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        runs[label(row["condition"], row["stage"])].append(row)
    projected: Row = {
        name: {
            place: summed(r["projected"][place] for r in own)
            for place in own[0]["projected"]
        }
        for name, own in runs.items()
    }
    for places in projected.values():
        for found in places.values():
            found["behind_fraction"] = (
                found["behind"] / found["points"] if found["points"] else None
            )
    times = summed(r["pelvis_times"] for r in runs[main])
    return dict(projected=projected, pelvis_times=times)


def against_the_job(sets: Row, errors: Row) -> Row:
    """The errors of the job have to come back from its predictions."""
    gaps: list[Row] = []
    for run, its in errors.items():
        for part in FAILURES_IN:
            for metric in MEASURED:
                a, b = sets[part]["scores"][run][metric]["mean"], its[part][metric]
                gap = 0.0
                if a is None or b is None:
                    gap = 0.0 if a is b else math.inf
                elif a != b:
                    gap = abs(a - b) / max(abs(a), abs(b))
                gaps.append(dict(run=run, set=part, metric=metric, relative=gap))
    apart = [g for g in gaps if not g["relative"] <= AGREE]  # also what is no number
    if apart:
        raise ValueError(f"Other errors than those of the job: {apart}")
    largest = max(gaps, key=lambda g: float(g["relative"]))
    return dict(limit=AGREE, compared=len(gaps), largest=largest)


def finished(output: Path, name: str, identity: Row) -> bool:
    """Whether an earlier call made ``output`` from the same files. ``publish`` leaves no
    half of one. Anything else there has to be moved away by hand."""
    if not output.exists():
        return False
    found = json_object((output / name).read_bytes(), name)
    known = json.loads(json.dumps(identity))
    other = [key for key, value in known.items() if found.get(key) != value]
    if other:
        raise ValueError(f"{output} is there, with other {', '.join(other)}")
    print(f"{output} is there, made from the same files", flush=True)
    return True


def to_show(rows: Iterable[Row], main: str) -> dict[str, list[Row]]:
    """The views to look at: the largest errors, the one in the middle and the smallest.

    ``rank`` counts from the largest error of the ``of`` views that have one.
    """
    result = {}
    for metric, views in by_error(rows, main).items():
        n = len(views)
        ranks = sorted(
            {*range(1, min(n, FAILURES) + 1), *((n // 2 + 1, n) if n else ())}
        )
        result[metric] = [dict(rank=r, of=n, **views[r - 1]) for r in ranks]
    return result


def condition_of(directory: Path, smoke: bool) -> str:
    """Whose run it is. ``read_runs`` compares the settings with those of this condition,
    so the trial is refused where nobody asked for it, and so is the run in its place."""
    summary = json_object((directory / "summary.json").read_bytes(), "summary")
    name = SMOKE if smoke else summary["config"]["name"]
    return str(NAME if name == SMOKE and not smoke else name)


def notes_of(cfg: Config, runs: int) -> dict[str, str]:
    """What the readers of a run have to know, which has ``runs`` samplers."""
    notes = dict(NOTES)
    if runs == 1:
        notes["samplers"] = ALONE
    if not cfg.visual:
        notes |= WITHOUT_DRAWINGS
        del notes["drawing_only"]
    return notes


def samplers_of(
    directory: Path, summary: Row, scope: Scope, chosen: Sampler | None
) -> tuple[Sampler, ...]:
    """Those that the job had to make, or of them the ``chosen`` one."""
    cfg, made = scope.cfg, set(summary["result"])
    if chosen is not None:
        # E035 makes all of LASTING at once, and a condition of E036 the chosen one alone.
        whole = {s.name for s in LASTING} if cfg.name == NAME else {chosen.name}
        if chosen not in LASTING or made != whole:
            raise ValueError(
                f"{directory}: expected {', '.join(sorted(whole))}, and has "
                f"{', '.join(sorted(made)) or 'nothing'}"
            )
        return (chosen,)
    samplers: tuple[Sampler, ...] = scope.samplers
    if cfg.name not in (NAME, SMOKE) and len(made) == 1:
        samplers = (REGISTERED,)
    if made != {s.name for s in samplers}:
        raise ValueError(f"{directory}: expected every registered sampler")
    return samplers


def read_runs(
    directory: Path,
    data: Views,
    scope: Scope,
    updates: int | None = None,
    chosen: Sampler | None = None,
) -> tuple[list[Run], Row, Row]:
    """One for each sampler, the registered one first, what each of them cost, and the
    errors that the job found. The weights are those after all updates, or ``updates``.

    With ``chosen``, a generation of ``LASTING``, it is that one alone. It has the name of
    its condition, and its source says which generation it is."""
    cfg = scope.cfg
    summary = json_object((directory / "summary.json").read_bytes(), "summary")
    # The first evaluations did not name them, and could only take the last weights.
    done = summary.get("updates", cfg.total)
    dataset = summary["dataset"]
    expected = dict(
        inputs_sha256=data.source.manifest_sha,
        teacher_sha256=data.teacher.sha256,
        frames=data.frames.identity(),
        # As the summary holds it.
        model_inputs=json.loads(json.dumps(MODEL_INPUTS)),
        smoke=cfg.name == SMOKE,
    )
    versions = {cfg.features.version, cfg.flipped}
    if (
        summary["config"] != cfg.record()
        or any(dataset.get(k) != v for k, v in expected.items())
        or dataset["features"].keys() != versions
        or summary["generation_weights"] != f"ema {cfg.scored_ema}"
        or done != (updates or cfg.total)
    ):
        raise ValueError(f"{directory}: other settings, versions or weights")
    samplers = samplers_of(directory, summary, scope, chosen)
    source = dict(
        run=summary["source_run"],
        checkpoint=summary["source_sha256"],
        training_commit=summary["training_commit"],
        evaluation_commit=summary["commit"],
        updates=done,
        config=summary["config"],
        features=dataset["features"],
    )
    runs = []
    for sampler in samplers:
        root = directory / sampler.name
        for part, rows in data.scored_rows().items():
            require_views(root / part / "predictions", (r["file"] for r in rows))
        name = cfg.name if sampler in (REGISTERED, chosen) else sampler.name
        how = dict(sampler=sampler.name, steps=sampler.steps, drawings=sampler.drawings)
        runs.append(Run(name, cfg.seed, root, source | how))
    results = {run.name: summary["result"][run.source["sampler"]] for run in runs}
    cost = {
        name: {
            part: {k: v for k, v in found.items() if k != "errors"}
            for part, found in parts.items()
        }
        for name, parts in results.items()
    }
    errors = {
        name: {part: found["errors"] for part, found in parts.items()}
        for name, parts in results.items()
    }
    return runs, cost, errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="the versions")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    tables.add_references(parser)
    parser.add_argument("--smoke", action="store_true", help="the run is the trial")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    references, earlier = tables.open_references(parser, args)
    scope = scope_of(condition_of(args.run, args.smoke))
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = scope.views(args.root, source, args.frames)
    contacts = Contacts(args.contacts, source)
    runs, cost, errors = read_runs(args.run, data, scope)
    main_run = runs[0].name
    notes: Mapping[str, str] = {
        **(dict(smoke=SMOKE_NOTE) if args.smoke else {}),
        **notes_of(scope.cfg, len(runs)),
        **(dict(reference=REFERENCE_NOTE) if earlier else {}),
    }
    body, body_sha256 = Body.load(args.ckpt, torch.device("cpu"))
    views = {r["file"]: r for rows in data.scored_rows().values() for r in rows}
    identity = dict(
        smoke=args.smoke,
        main=main_run,
        generation_seed=SEED,
        replicates=REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED,
        runs={r.name: r.source for r in (*runs, *earlier)},
        predictions_sha256={
            r.name: {f: file_sha256(r.prediction(v)) for f, v in views.items()}
            for r in runs
        },
        inputs_sha256=source.manifest_sha,
        teacher_sha256=data.teacher.sha256,
        contacts_sha256=contacts.sha256,
        body_sha256=body_sha256,
        code_sha256={str(p.relative_to(PACKAGE)): file_sha256(p) for p in CODE},
        cost=cost,
        **tables.reference_records(references, earlier),
    )
    if finished(args.output, "tables.json", identity):
        return
    rows: list[Row] = []
    cover: dict[str, Row] = {}
    with publish(args.output) as directory:
        for file, row in views.items():
            fixed = predicted(row, runs, earlier, references, data, body)
            found, cover[file] = score_view(
                row, fixed, data, contacts, body, in_the_image
            )
            rows.extend(found)
            print(file, flush=True)
        records = data.teacher.records
        result = identity | tables.report(rows, cover, views, records, main_run, notes)
        for name, found in result["sets"].items():
            own = [r for r in rows if name in tables.sets_of(views[file_of(r)])]
            found |= counts(own, main_run)
            if name in FAILURES_IN:
                found["shown"] = to_show(own, main_run)
        result["job"] = against_the_job(result["sets"], errors)
        save_json(rows, directory / "views.json")
        save_json(result, directory / "tables.json")
        text = markdown(result)
        (directory / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
