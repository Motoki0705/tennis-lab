"""Propose the points of each clip and list the frames that a person has to look at.

Reads one published ball version. Nothing here is an annotation: every release and
every listed end still needs a decision.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.ingest.annotation import AnnotatedEvent
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json
from src.utils.schema.court import HALF_SINGLES_WIDTH

from ..generate_dataset.contacts import contact_runs
from ..generate_dataset.dataset import publish
from .events import Array, Contact, Mask, contacts
from .rally import Check, Doubt, Point, Step, follow, serve_order
from .source import CAMERAS
from .toss import Toss, find_toss

VERSION = "events-v1"
RADIUS = 8  # as the first search window of the match_001 releases
END_RADIUS = 6
LANDING_REACH = 15
# From the serve back to the release: the range on match_001, if no flight is seen.
RELEASE_RANGE = (85, 45)
CLEAR_FRAMES = 40
CLEAR_RESIDUAL = 0.04
VISIBLE = 0.8

QUESTIONS: dict[Doubt, str] = {
    "line": "ラインの近くのバウンド。インか、アウトか",
    "played_on": "アウトに見えるが打ち合いが続いた。インか、アウトか",
    "net_cord": "ネットに触れて越えた。ここで終わりか",
    "same_side": "同じ側の打球が続く。間に終わりがないか",
    "bounce_or_shot": "2回目のバウンドか、直前の打球か",
    "own_side": "打った側のコートに落ちた。ここで終わりか",
    "end_unseen": "最後の接触が3Dで見えない。落ちたコマはどこか",
    "replayed": "入ったサーブの後に、もう一度サーブがある。やり直しか",
    "gap": "接触の前後の球が見えない。接触のコマはどこか",
    "order": "次も同じ側からのサーブ。ネットに触れたやり直しか",
}


@dataclass(frozen=True)
class Ball:
    clip: str
    points: Array  # (F, 3), cam0 clip frames
    valid: Mask
    observed: Mask  # (V, F)
    view_frame: Array  # (V, F)


def load_ball(version: Path, row: dict[str, Any]) -> Ball:
    path = version / row["file"]
    if file_sha256(path) != row["sha256"]:
        raise ValueError(f"{path} differs from its manifest")
    with np.load(path) as data:
        return Ball(
            row["clip"],
            data["ball_3d"][0].astype(np.float64),
            data["valid"][0],
            data["observed"][0],
            data["view_frame"][0],
        )


def view(
    ball: Ball, cameras: dict[str, Any], near: Contact, low: int, high: int
) -> dict[str, Any]:
    """The closest camera among those that see the ball, and its own frames."""
    count = ball.observed[:, low : high + 1].sum(1)
    scale = [
        cameras[c]["K"][0][0]
        / float(np.linalg.norm(np.subtract(cameras[c]["center"], near.position)))
        for c in CAMERAS
    ]
    seen = [i for i in range(len(CAMERAS)) if count[i] >= VISIBLE * count.max()]
    order = sorted(seen, key=lambda i: -scale[i])
    order += sorted(set(range(len(CAMERAS))) - set(order), key=lambda i: -scale[i])
    limit = ball.view_frame.shape[1] - 1
    frames = {}
    for i in order:
        a, b = ball.view_frame[i, low], ball.view_frame[i, high]
        own = [int(np.floor(a)), int(np.ceil(b))]
        frames[CAMERAS[i]] = [min(max(f, 0), limit) for f in own]
    return dict(
        camera=CAMERAS[order[0]],
        pixels_per_m=round(scale[order[0]]),
        ball_labels=int(count[order[0]]),
        camera_frames=frames,
    )


def release(point: Point, toss: Toss | None) -> dict[str, Any]:
    serve = point.serve.frame
    if toss is None:
        low, high = (max(0, serve - f) for f in RELEASE_RANGE)
        return dict(frame=None, before_clip=None, window=[low, high], clear=False)
    frame = round(toss.release)
    high = min(max(frame + RADIUS, RADIUS), point.serve.low)
    return dict(
        frame=max(frame, 0),
        before_clip=frame < 0,
        window=[max(frame - RADIUS, 0), high],
        clear=frame >= 0
        and toss.frames >= CLEAR_FRAMES
        and toss.residual < CLEAR_RESIDUAL,
    )


def check_window(
    check: Check, point: Point, steps: Sequence[Step], frames: int
) -> list[int]:
    low, high = check.contact.low - END_RADIUS, check.contact.high + END_RADIUS
    if check.reason == "order":  # did the serve touch the net?
        low, high = point.serve.frame, steps[1].contact.high
    elif check.reason == "end_unseen":
        low, high = point.last.low, point.end_frame + LANDING_REACH
    return [max(low, 0), min(high, frames - 1)]


def events(
    steps: Sequence[Step], points: Sequence[Point]
) -> tuple[list[dict[str, Any]], tuple[AnnotatedEvent, ...]]:
    rows: list[dict[str, Any]] = []
    for step in steps:
        c = step.contact
        rows.append(
            dict(
                frame=c.frame,
                kind="shot" if c.kind == "serve" else c.kind,
                subtype="serve_overhead" if c.kind == "serve" else None,
                in_point=step.point is not None,
                point=step.point,
                seen_between=[c.low, c.high],
                position_m=np.round(c.position, 2).tolist(),
                doubts=list(step.doubts),
            )
        )
    for i, point in enumerate(points):
        if point.end == "landing" and point.end_frame > point.last.frame:
            rows.append(
                dict(
                    frame=point.end_frame,
                    kind="bounce",
                    subtype=None,
                    in_point=True,
                    point=i,
                    seen_between=None,
                    position_m=None,
                    doubts=["end_unseen"],
                )
            )
    rows.sort(key=lambda r: int(r["frame"]))
    typed = []
    for i, row in enumerate(rows):
        row["id"] = f"e{i:03d}"
        typed.append(
            AnnotatedEvent(
                source_event_id=row["id"],
                frame=row["frame"],
                kind=row["kind"],
                subtype=row["subtype"],
                status=None,
                frame_uncertainty=None,
                court_side=None,
                adopted=True,
                in_point=row["in_point"],
                excluded_reason=None,
                evidence={},
            )
        )
    return rows, tuple(typed)


def propose(version: Path) -> dict[str, Any]:
    manifest = json.loads((version / "manifest.json").read_text())
    calibration = json.loads((version / "calibration.json").read_text())
    balls = [load_ball(version, row) for row in manifest["clips"]]
    found: dict[str, tuple[list[Step], list[Point]]] = {}
    for ball in balls:
        found[ball.clip] = follow(
            contacts(ball.points, ball.valid),
            ball.points,
            ball.valid,
            half_width=HALF_SINGLES_WIDTH,
            box_half_width=HALF_SINGLES_WIDTH,
        )
    mismatch = []
    for _, group in groupby(balls, key=lambda b: b.clip.split("/")[0]):
        # A clip without a serve hides who served there: the order starts again.
        for known, stretch in groupby(group, key=lambda b: bool(found[b.clip][1])):
            if not known:
                continue
            own = [(b.clip, i) for b in stretch for i in range(len(found[b.clip][1]))]
            ordered, wrong = serve_order([found[n][1][i] for n, i in own])
            for (name, i), point in zip(own, ordered, strict=True):
                found[name][1][i] = point
            mismatch += [dict(clip=own[k][0], point=own[k][1]) for k in wrong]

    rows, review, clips, excluded = [], [], {}, []
    for ball in balls:
        steps, points = found[ball.clip]
        cameras = calibration[ball.clip.split("/")[0]]
        clips[ball.clip], typed = events(steps, points)
        if not points:
            share = float(ball.valid.mean())
            excluded.append(dict(clip=ball.clip, reason="no_serve", valid=share))
            continue
        runs = contact_runs(ball.clip, typed)
        expected = [(p.serve.frame, p.end_frame) for p in points]
        if [(r.first.frame, r.end) for r in runs] != expected:
            raise ValueError(f"{ball.clip}: the events do not give the same points")
        for i, (point, run) in enumerate(zip(points, runs, strict=True)):
            toss = find_toss(ball.points, ball.valid, point.serve)
            start = release(point, toss)
            inside = [s for s in steps if s.point == i]
            row = dict(
                clip=ball.clip,
                point=i,
                serve_id=run.first.source_event_id,
                serve_frame=point.serve.frame,
                attempt=point.attempt,
                fault=point.fault,
                release=start,
                toss=None if toss is None else asdict(toss),
                end_frame=point.end_frame,
                end=point.end,
                shots=point.shots,
                contacts=len(inside),
                doubtful_contacts=sum(bool(s.doubts) for s in inside),
                checks=[c.reason for c in point.checks],
            )
            rows.append(row)
            low, high = start["window"]
            review.append(
                dict(
                    kind="release",
                    clip=ball.clip,
                    point=i,
                    question="トスの球が手から離れた最初のコマはどこか",
                    proposal=start["frame"],
                    before_clip=start["before_clip"],
                    window=[low, high],
                    clear=start["clear"],
                    **view(ball, cameras, point.serve, low, high),
                )
            )
            for check in point.checks:
                low, high = check_window(check, point, inside, len(ball.valid))
                later = [s.contact for s in steps if s.contact.frame > high]
                review.append(
                    dict(
                        kind="end",
                        clip=ball.clip,
                        point=i,
                        question=QUESTIONS[check.reason],
                        proposal=point.end_frame,
                        window=[low, high],
                        clear=False,
                        later_contacts=[[c.kind, c.frame] for c in later[:3]],
                        **view(ball, cameras, check.contact, low, high),
                    )
                )
    for i, item in enumerate(review):
        item["id"] = f"{'T' if item['kind'] == 'release' else 'E'}{i:03d}"
    return dict(
        points=rows,
        events=clips,
        review=review,
        excluded=excluded,
        serve_order_mismatch=mismatch,
    )


def summary(result: dict[str, Any]) -> dict[str, Any]:
    items, rows = result["review"], result["points"]
    steps = [e for c in result["events"].values() for e in c if e["in_point"]]
    return dict(
        points=len(rows),
        clips=len({r["clip"] for r in rows}),
        second_serves=sum(r["attempt"] == 2 for r in rows),
        faults=sum(r["fault"] is True for r in rows),
        ends=dict(Counter(r["end"] for r in rows)),
        contacts=dict(Counter(e["subtype"] or e["kind"] for e in steps)),
        doubts=dict(Counter(d for e in steps for d in e["doubts"])),
        doubtful_contacts=sum(bool(e["doubts"]) for e in steps),
        review=dict(
            release=sum(i["kind"] == "release" for i in items),
            release_unclear=sum(
                i["kind"] == "release" and not i["clear"] for i in items
            ),
            end=sum(i["kind"] == "end" for i in items),
        ),
        excluded=result["excluded"],
        serve_order_mismatch=result["serve_order_mismatch"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balls", type=Path, required=True, help="a ball version")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = propose(args.balls)
    counts = summary(result)
    with publish(args.output / VERSION) as pending:
        for name in ("points", "events", "review"):
            save_json(result[name], pending / f"{name}.json")
        code = sorted(Path(__file__).parent.glob("*.py"))
        save_json(
            dict(
                schema_version=1,
                version=VERSION,
                status="proposal",  # no person has looked at it
                time_base=CAMERAS[0],
                balls=file_sha256(args.balls / "manifest.json"),
                code_sha256={p.name: file_sha256(p) for p in code},
                files={
                    f"{n}.json": file_sha256(pending / f"{n}.json")
                    for n in ("points", "events", "review")
                },
                summary=counts,
            ),
            pending / "manifest.json",
        )
    print(json.dumps(counts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
