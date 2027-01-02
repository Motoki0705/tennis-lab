"""The jobs of E038 on the server.

    check     how long an update of every kind takes and how much memory, with the real
              drawing. Then the training with few views: what the code does there, whether
              a restart goes on alike, and all that a run writes. Its weights go away
    train     the run, with the check before it

Both train by ``selfcorrect.job``, see there. ``study`` has what differs for E038.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

from torch.nn.attention import sdpa_kernel

from src.utils.io import save_json_atomic

from ..features.inputs import Row
from ..selfcorrect import job
from ..selfcorrect.packed import open_grids
from ..selfcorrect.timing import labelled
from ..training.data import statistics
from ..training.disk import SharedDisk
from ..training.ending import RECORD_SECONDS, end_failed, publish
from ..training.placement import spawn_and_join
from ..training.saving import LAST
from .config import NAME, TRIAL
from .study import Study
from .timing import time_updates

TIMING = "timing"  # the directory among the outputs
MINUTES = 40.0  # for the times. A stuck GPU never ends


def times(output: Path) -> None:
    """A process of its own, so that all of its memory is free for the training."""
    from ..scripts.flow import gpu_device

    study, device = Study(NAME), gpu_device()
    (scope,) = study.scopes()
    cfg, data = scope.cfg, scope.views(job.versions())
    identity = data.identity(open_grids(data, cfg))
    checkpoints = job.shared() / "ckpt"
    views = labelled(data, data.original_rows()[0])
    place = output / TIMING
    place.mkdir()

    def save(row: Row) -> None:
        with (place / "rows.jsonl").open("a") as file:
            print(json.dumps(row, allow_nan=False), file=file)

    with sdpa_kernel(job.BACKENDS):
        parts = job.open_parts(identity, device, SharedDisk())
        files = study.targets(cfg, identity, job.versions())
        found = time_updates(
            views,
            parts.fk,
            study.taught(files, checkpoints, parts.fk),
            device,
            cfg,
            statistics(views),
            redraw=parts.redraw,
            save=save,
        )
    found["commit"] = job.commit()
    save_json_atomic(found, place / "timing.json")
    shown = "cases", "ways", "ways_from_the_same_weights", "periods", "run", "sampler"
    print(json.dumps({k: found[k] for k in shown}, indent=1), flush=True)


def check(output: Path) -> None:
    """Neither half needs the other, so both run, and the job fails if one does. The
    weights go before the supervisor of the job sends what is left here."""
    try:
        code = spawn_and_join(times, output, limit=MINUTES * 60)
        reason = f"the times: exit code {code}" if code else ""
    except TimeoutError as exc:
        reason = f"the times: {exc}"
    if (output / TIMING).exists():
        publish([output / TIMING])  # the training may end the job by itself
    with ExitStack() as resources:
        job.training(output, Study(TRIAL), None, Study(TRIAL), resources)
    for path in (output / LAST.parent).glob(f"*{LAST.suffix}"):
        path.unlink()
    if reason:

        def records() -> None:
            report = save_json_atomic(
                dict(failed=True, reason=reason), output / "failed.json"
            )
            publish([report])

        end_failed(records, reason, RECORD_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("check")
    train = stages.add_parser("train")
    train.add_argument("--resume", metavar="RUN_ID")
    args = parser.parse_args()
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    if args.stage == "check":
        check(output)
        return
    with ExitStack() as resources:
        study = Study(NAME)
        job.training(output, study, args.resume, study, resources)


if __name__ == "__main__":
    main()
