"""The scores of E035, from the predictions that ``score`` saved. CPU only.

The tables, their sets, strata, intervals and failures are those of ``allmatch.tables``.
Beside the registered sampler stand the other ones: they started from the same noise, so
each has its differences over the same clips. None of them replaces the registered one.

``--reference`` puts E005 and E029 beside them on match_001, as in ``allmatch.tables``.
``shown`` in the result names the views that ``movies`` draws, by the rule that E035.md
fixed before the first score. ``--smoke`` reads the predictions of the trial, which mean
nothing, and says so in the result. Nothing else takes them.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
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
    predicted,
    require_views,
    score_view,
)
from ..evaluation.body import Body, Motion
from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..evaluation.metrics import Metrics, avg, reprojection
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..training.data import Example
from .config import NAME, SMOKE
from .data import MODEL_INPUTS, Views
from .scope import Scope, scope_of
from .score import REGISTERED, SEED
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
REFERENCE_NOTE = (
    "E005 と E029 は参考。同じ教師・同じ時刻で採点したが、どちらも match_001 だけを旧教師と旧校正で学習し、"
    "映像の特徴は V-JEPA 2.1 の ViT-G（E035 は ViT-B）。E005 の入力は映像だけ。E029 は選手と球の2D検出と"
    "カメラも読み、post2 はそれを使って予測を直す。post2 の係数はこの val で決めた。"
    "1視点あたりの学習の回数も違う（E005・E029 は約170回、E035 は反転を別に数えず約78回）。"
    "差には、データ・教師・校正・特徴・構成・回数の違いが全部入り、どれの効果かは分けられない。"
    "E005 と E029 の生成の時間とメモリは記録がない。"
)
SMOKE_NOTE = "通し確認の予測。80更新の重みなので、どの数値にも意味はない。"


def shake(e: Example, motion: Motion, valid: np.ndarray) -> float | None:
    """Mean length in px of the second difference in time of the 22 joints in the image.

    Only where all three times have a pose and the joint is before the camera.
    """
    points, front = e.camera().project(motion.relative + motion.pelvis[..., None, :])
    seen = front & valid[..., None]
    keep = seen[:-2] & seen[1:-1] & seen[2:]
    second = np.diff(np.where(seen[..., None], points, 0.0), n=2, axis=0)
    found: float | None = avg(np.linalg.norm(second[keep], axis=-1))
    return found


def in_the_image(e: Example, truth: Motion, prediction: Motion) -> Metrics:
    """What the tables of E034 leave out. ``prediction`` has the teacher's order."""
    valid = e.teacher["player_smpl_valid"]
    ball = e.teacher["ball_weight"] > 0
    joints = [m.relative + m.pelvis[..., None, :] for m in (prediction, truth)]
    every = np.broadcast_to(valid[..., None], joints[0].shape[:-1])
    camera = e.camera()
    return dict(
        ball_px=reprojection(camera, prediction.ball, truth.ball, ball, "ball")[
            "ball_px"
        ],
        smpl22_px=reprojection(camera, joints[0], joints[1], every, "smpl22")[
            "smpl22_px"
        ],
        shake_px=shake(e, prediction, valid),
        shake_teacher_px=shake(e, truth, valid),
    )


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


def read_runs(directory: Path, data: Views, scope: Scope) -> tuple[list[Run], Row]:
    """One for each sampler, the registered one first, and what each of them cost."""
    cfg = scope.cfg
    summary = json_object((directory / "summary.json").read_bytes(), "summary")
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
        summary["config"] != cfg.model_dump(mode="json")
        or any(dataset.get(k) != v for k, v in expected.items())
        or dataset["features"].keys() != versions
        or summary["generation_weights"] != f"ema {cfg.scored_ema}"
    ):
        raise ValueError(f"{directory}: other settings, versions or weights")
    samplers = scope.samplers
    if set(summary["result"]) != {s.name for s in samplers}:
        raise ValueError(f"{directory}: expected every registered sampler")
    source = dict(
        run=summary["source_run"],
        checkpoint=summary["source_sha256"],
        training_commit=summary["training_commit"],
        evaluation_commit=summary["commit"],
        updates=cfg.total,
        config=summary["config"],
        features=dataset["features"],
    )
    runs = []
    for sampler in samplers:
        root = directory / sampler.name
        for part, rows in data.scored_rows().items():
            require_views(root / part / "predictions", (r["file"] for r in rows))
        name = cfg.name if sampler == REGISTERED else sampler.name
        how = dict(sampler=sampler.name, steps=sampler.steps, drawings=sampler.drawings)
        runs.append(Run(name, cfg.seed, root, source | how))
    return runs, {
        run.name: {
            part: {k: v for k, v in found.items() if k != "errors"}
            for part, found in summary["result"][run.source["sampler"]].items()
        }
        for run in runs
    }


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
    scope = scope_of(SMOKE if args.smoke else NAME)
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = scope.views(args.root, source, args.frames)
    contacts = Contacts(args.contacts, source)
    runs, cost = read_runs(args.run, data, scope)
    main_run = runs[0].name
    notes: Mapping[str, str] = {
        **(dict(smoke=SMOKE_NOTE) if args.smoke else {}),
        **NOTES,
        **(dict(reference=REFERENCE_NOTE) if earlier else {}),
    }
    body, body_sha256 = Body.load(args.ckpt, torch.device("cpu"))
    views = {r["file"]: r for rows in data.scored_rows().values() for r in rows}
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
        result = dict(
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
            code_sha256=file_sha256(Path(__file__)),
            cost=cost,
            **tables.reference_records(references, earlier),
            **tables.report(rows, cover, views, records, main_run, notes),
        )
        for name in FAILURES_IN:
            own = [r for r in rows if name in tables.sets_of(views[file_of(r)])]
            result["sets"][name]["shown"] = to_show(own, main_run)
        save_json(rows, directory / "views.json")
        save_json(result, directory / "tables.json")
        text = markdown(result)
        (directory / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
