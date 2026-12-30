"""The conditions of E036 beside each other: the main errors, the ball between contacts
and at them, the hands of the hitters, and what the networks say of the contacts.

A RUN is the output of an evaluation. It says itself which condition it is, and only its
registered sampler is read. The difference of the two in one of ``PAIRS`` is that of the
same clips, with an interval over the clips. Every other pair is named with the reason why
it has none: a condition was never trained, or its run is not among RUNS.

The main errors are those of ``selfcorrect.tables`` and are compared with the errors that
the job found on the GPU. What is new here is in ``scores`` and ``detections``. Near a
contact these numbers are not those of ``selfcorrect.tables``: the times of the contacts
are those of the event table, which were read again from the videos.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..allmatch import tables
from ..allmatch.inputs import AllMatchInputs
from ..allmatch.tables import (
    FAILURES_IN,
    SETS,
    Run,
    file_of,
    label,
    predicted,
    score_view,
    sets_of,
)
from ..evaluation.body import Body, Motion
from ..evaluation.common import Clips, over_rallies
from ..evaluation.compare import BOOTSTRAP_SEED, REPLICATES
from ..evaluation.metrics import Metrics
from ..evaluation.report import aggregate
from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from ..selfcorrect.config import NAME
from ..selfcorrect.contacts import EventTable
from ..selfcorrect.scope import scope_of
from ..selfcorrect.tables import (
    against_the_job,
    condition_of,
    finished,
    in_the_image,
    read_runs,
    summed,
)
from ..training.data import Example
from . import detections, scores
from .detections import THRESHOLDS, best_threshold
from .report import hands, markdown
from .scores import known_in, score_contacts
from .sources import KINDS

LETTERS = {"e036-a": "A", "e036-b": "B", NAME: "C", "e036-d": "D", "e036-e": "E"}
# The first minus the second. C − A is the sum of the two before it, see E036.md.
PAIRS = (("B", "A"), ("C", "B"), ("C", "A"), ("D", "C"), ("E", "D"))
UNTRAINED = ("B",)  # its training was called off before the first update, see E036.md
CHOSEN_ON = FAILURES_IN[0]  # the thresholds. match_006 chooses nothing
PACKAGE = Path(__file__).parents[1]
CODE = tuple(
    PACKAGE / name
    for name in (
        "events/compare.py",
        "events/detections.py",
        "events/measure.py",
        "events/report.py",
        "events/scores.py",
        "selfcorrect/contacts.py",
        "selfcorrect/physics.py",
        "selfcorrect/tables.py",
        "allmatch/tables.py",
        "evaluation/common.py",
        "evaluation/compare.py",
        "evaluation/metrics.py",
        "evaluation/report.py",
    )
)


class Times:
    """The contacts of the event table, as the shared tables take them."""

    def __init__(self, clips: Mapping[str, Row]):
        self.clips = clips

    def arrays(self, clip: str) -> Arrays:
        events = self.clips[clip]["events"]
        return dict(
            event_frame=np.array([e["frame"] for e in events], np.float64),
            event_kind=np.array([e["kind"] for e in events], "<U6"),
        )


def around_contacts(
    clips: Mapping[str, Row], e: Example, truth: Motion, prediction: Motion
) -> tuple[Metrics, Row]:
    """For ``score_view``: what it does not measure itself."""
    metrics, kept = in_the_image(e, truth, prediction)
    found, counts, rows = score_contacts(e, clips[e.row["clip"]], truth, prediction)
    return metrics, dict(kept) | dict(contact=found, counts=counts, contacts=rows)


# What the networks say


def said(
    run: Run, row: Row, order: Sequence[int], clips: Mapping[str, Row], data: Row
) -> dict[str, dict[str, float]]:
    """The counts of a view: by kind and threshold, and of the hitters."""
    path = run.prediction(row).parents[1] / "events" / row["file"]
    e = Example(row, data["table"], data["labels"], ())
    known = known_in(clips[row["clip"]], e)
    seconds = e.teacher["cam0_frame"].astype(np.float64) / scores.FPS
    found = detections.read(path, seconds, order)
    return {
        f"{name}/{t}": detections.count(found, known, kind, t)
        for kind, name in enumerate(KINDS)
        for t in THRESHOLDS
    } | dict(hitter=detections.hitters(found, known))


Counted = dict[str, dict[str, dict[str, float]]]  # by file, then as in ``said``


def of_kinds(
    counted: Counted,
    files: Collection[str],
    views: Mapping[str, Row],
    at: Mapping[str, Row],
) -> dict[str, detections.Counts]:
    """The counts by kind and then by clip. ``at`` has the thresholds of every clip."""

    clips = {f: views[f]["clip"] for f in files}
    keys = {
        kind: {f: f"{kind}/{at[clip][kind]}" for f, clip in clips.items()}
        for kind in KINDS
    } | dict(hitter=dict.fromkeys(clips, "hitter"))
    return {
        part: detections.over_views((clips[f], counted[f][k]) for f, k in own.items())
        for part, own in keys.items()
    }


def thresholds(
    counted: Counted, views: Mapping[str, Row], without: str = ""
) -> dict[str, float]:
    """The best ones of match_001, or of what is left of it without one clip."""
    clips = {f: views[f]["clip"] for f in counted if CHOSEN_ON in sets_of(views[f])}
    rows = [(clip, counted[f]) for f, clip in clips.items() if clip != without]
    return {
        kind: best_threshold(
            {
                t: detections.over_views((c, row[f"{kind}/{t}"]) for c, row in rows)
                for t in THRESHOLDS
            }
        )
        for kind in KINDS
    }


def left_out(counted: Counted, views: Mapping[str, Row]) -> dict[str, dict[str, float]]:
    """For every clip of match_001 the thresholds that the other clips choose. A single
    clip has no others, and no such thresholds."""
    clips = {views[f]["clip"] for f in counted if CHOSEN_ON in sets_of(views[f])}
    if len(clips) < 2:
        return {}
    return {clip: thresholds(counted, views, clip) for clip in sorted(clips)}


# The sets


def by_run(rows: Iterable[Row]) -> dict[str, list[Row]]:
    found: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        found[label(row["condition"], row["stage"])].append(row)
    return found


def compared(names: Iterable[str]) -> dict[str, tuple[str, str]]:
    """The pairs of which both are there, by what the difference is called."""
    here = {LETTERS[n]: n for n in names if n in LETTERS}
    return {
        f"{a} − {b}": (here[a], here[b]) for a, b in PAIRS if a in here and b in here
    }


def not_compared(names: Iterable[str]) -> dict[str, Row]:
    """All other pairs, and the letters of what they lack: ``untrained`` can never be
    had, ``not_given`` was only left out of this call."""
    here = {LETTERS[n] for n in names if n in LETTERS}
    if wrong := here & {*UNTRAINED}:
        raise ValueError(f"{', '.join(sorted(wrong))}: a run of what was not trained")
    return {
        f"{a} − {b}": dict(
            untrained=[x for x in (a, b) if x in UNTRAINED],
            not_given=[x for x in (a, b) if x not in here and x not in UNTRAINED],
        )
        for a, b in PAIRS
        if not {a, b} <= here
    }


def averaged(rows: Mapping[str, list[Row]], field: str) -> Row:
    clips: dict[str, Clips] = {
        name: aggregate(own, field)["clips"] for name, own in rows.items()
    }
    return dict(
        scores={name: tables.over_clips(own) for name, own in clips.items()},
        differences={
            name: over_rallies(clips[a], clips[b])
            for name, (a, b) in compared(clips).items()
        },
    )


def true_contacts(clips: Iterable[Row]) -> Row:
    """How many there are, and where the times came from before they were read again."""
    events = [e for c in clips for e in c["events"]]
    return dict(
        kinds=dict(Counter(e["kind"] for e in events)),
        recorded_as=dict(Counter(e["recorded_as"] for e in events)),
    )


def heard(
    counted: Mapping[str, Counted],
    files: Collection[str],
    views: Mapping[str, Row],
    at: Mapping[str, Mapping[str, Row]],
) -> Row:
    """What the networks found. ``at`` has the thresholds by run and clip."""
    runs = {n: of_kinds(counts, files, views, at[n]) for n, counts in counted.items()}
    return dict(
        scores={run: detections.scores(found) for run, found in runs.items()},
        differences={
            pair: detections.scores(runs[a], runs[b])
            for pair, (a, b) in compared(runs).items()
        },
    )


def of_set(
    name: str,
    rows: Iterable[Row],
    views: Mapping[str, Row],
    clips: Mapping[str, Row],
    counted: Mapping[str, Counted],
    at: Mapping[str, Row],
    without: Mapping[str, Mapping[str, Row]],
) -> Row:
    """``at`` has the thresholds of every run, ``without`` those of ``left_out``."""
    files = [f for f, r in views.items() if name in sets_of(r)]
    own = by_run(r for r in rows if file_of(r) in files)
    main = averaged(own, "metrics")
    contacts = averaged(own, "contact")
    names = sorted({views[f]["clip"] for f in files})
    fixed = {run: dict.fromkeys(names, own) for run, own in at.items()}
    said = dict(said=heard(counted, files, views, fixed))
    if name == CHOSEN_ON and all(without.values()):
        said["said_left_out"] = heard(counted, files, views, without)
    return said | dict(
        views=len(files),
        clips=len(names),
        contacts=true_contacts(clips[c] for c in names),
        main=main,
        around=contacts,
        # The masks are those of the teacher, so all runs have the same numbers.
        counts=summed(r["counts"] for r in next(iter(own.values()))),
    )


def same_masks(rows: Iterable[Row]) -> None:
    """No run is measured at other times or contacts than another one."""
    seen: dict[str, Row] = {}
    for row in rows:
        if seen.setdefault(file_of(row), row["counts"]) != row["counts"]:
            raise ValueError(f"{file_of(row)}: measured at other times for another run")


def whole(rows: Iterable[Row]) -> None:
    """The parts of the ball are all of its main error."""
    for row in rows:
        parts = [row["contact"][f"ball_part_m/{name}"] for name in scores.PARTS]
        main = row["metrics"]["ball_m"]
        if (main is None) != (None in parts) or (
            main is not None and abs(sum(parts) - main) > 1e-5 * max(main, 1)
        ):
            raise ValueError(f"{file_of(row)}: the parts are not the error of the ball")


def settings() -> Row:
    """What a reader needs to make the same numbers."""
    return dict(
        near_s=scores.NEAR,
        stride=scores.STRIDE,
        clear_s=scores.CLEAR,
        drag=scores.DRAG,
        drag_of=scores.DRAG_OF,
        radius_m=scores.RADIUS,
        reach_m=scores.REACH,
        sides=scores.SIDE,
        heights_m=scores.HEIGHTS,
        depths_m=scores.DEPTHS,
        tolerances=detections.TOLERANCES,
        spacing_s=dict(zip(KINDS, detections.SPACING, strict=True)),
        thresholds_on=CHOSEN_ON,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="*", default=[])
    parser.add_argument("--root", type=Path, required=True, help="the versions")
    parser.add_argument("--inputs", type=Path, help="if they are not under ROOT")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True, help="the event table")
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    tables.add_references(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    references, earlier = tables.open_references(parser, args)
    if not args.runs and not earlier:
        parser.error("nothing to score")
    source = AllMatchInputs(args.inputs or args.root / "inputs")
    data = scope_of(NAME).views(args.root, source, args.frames)
    runs, errors = [], {}
    for directory in args.runs:
        scope = scope_of(condition_of(directory, smoke=False))
        (run, *_), _, found = read_runs(directory, data, scope)
        if run.name in errors:
            raise ValueError(f"{run.name}: given twice")
        runs.append(run)
        errors[run.name] = found[run.name]
    runs.sort(key=lambda r: LETTERS[r.name])
    lacking = not_compared(r.name for r in runs)
    digest = file_sha256(args.events)
    clips = EventTable(args.events, digest, source.manifest_sha).clips
    body, body_sha256 = Body.load(args.ckpt, torch.device("cpu"))
    views = {r["file"]: r for rows in data.scored_rows().values() for r in rows}
    if not runs:
        views = {f: r for f, r in views.items() if CHOSEN_ON in sets_of(r)}
    talking = [r for r in runs if r.source["config"].get("events") is not None]
    identity = dict(
        runs={r.name: r.source for r in (*runs, *earlier)},
        predictions_sha256={
            r.name: {f: file_sha256(r.prediction(v)) for f, v in views.items()}
            for r in runs
        },
        events_sha256={
            r.name: {
                f: file_sha256(r.prediction(v).parents[1] / "events" / f)
                for f, v in views.items()
            }
            for r in talking
        },
        settings=settings(),
        replicates=REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED,
        inputs_sha256=source.manifest_sha,
        teacher_sha256=data.teacher.sha256,
        event_table_sha256=digest,
        body_sha256=body_sha256,
        code_sha256={str(p.relative_to(PACKAGE)): file_sha256(p) for p in CODE},
        **tables.reference_records(references, earlier),
    )
    if finished(args.output, "compare.json", identity):
        return

    def more(e: Example, truth: Motion, prediction: Motion) -> tuple[Metrics, Row]:
        return around_contacts(clips, e, truth, prediction)

    rows: list[Row] = []
    counted: dict[str, Counted] = {r.name: {} for r in talking}
    with publish(args.output) as directory:
        for file, row in views.items():
            fixed = predicted(row, runs, earlier, references, data, body)
            found, _ = score_view(row, fixed, data, Times(clips), body, more)
            rows += found
            for run in talking:
                (order,) = (r["order"] for r in found if r["condition"] == run.name)
                table = data.source.read(row)
                read = dict(table=table, labels=data.teacher.read(row, table))
                counted[run.name][file] = said(run, row, order, clips, read)
            print(file, flush=True)
        same_masks(rows)
        whole(rows)
        at = {name: thresholds(own, views) for name, own in counted.items()}
        without = {name: left_out(own, views) for name, own in counted.items()}
        sets = {
            name: of_set(name, rows, views, clips, counted, at, without)
            for name in SETS
            if any(name in sets_of(r) for r in views.values())
        }
        result = json.loads(json.dumps(identity)) | dict(
            letters=LETTERS,
            not_compared=lacking,
            thresholds=at,
            thresholds_left_out=without,
            sets=sets,
        )
        if runs:
            scored = {
                part: dict(scores=found["main"]["scores"])
                for part, found in sets.items()
            }
            result["job"] = against_the_job(scored, errors)
        save_json(rows, directory / "views.json")
        save_json(counted, directory / "said.json")
        save_json(result, directory / "compare.json")
        chosen = by_run(r for r in rows if CHOSEN_ON in sets_of(views[file_of(r)]))
        hands(
            directory / "hands.png",
            {
                run: [c for r in own for c in r["contacts"]]
                for run, own in chosen.items()
            },
        )
        text = markdown(result)
        (directory / "compare.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
