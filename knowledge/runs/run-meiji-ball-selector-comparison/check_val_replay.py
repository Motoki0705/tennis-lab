"""Exercise the seven fixed routes on one already prepared validation clip."""

from __future__ import annotations

import argparse
import resource
from pathlib import Path
from typing import Any

from compare import git
from fixed_inputs import FixedInputs, input_arguments
from measure import score_method, scoring_inputs
from predict import CONDITIONS, predict_method, variant

from src.tennis_scene.evaluation.ball3d.storage import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    parser.add_argument("--reuse-predictions", action="store_true")
    args = parser.parse_args()
    print("descriptor limit", resource.getrlimit(resource.RLIMIT_NOFILE), flush=True)
    fixed = FixedInputs(args.evidence_root, args.geometry_root, args.archived_clips)
    clip = min(
        fixed.members("val"), key=lambda name: fixed.geometry(name).identity.num_frames
    )
    prepared = args.output / "prepared/val"
    receipt: dict[str, Any] = read_json(prepared / clip / "prepared.json")
    manifest = {"clips": {clip: receipt}}
    work = args.output / "smoke"
    commit = git("rev-parse", "HEAD")
    for name in () if args.reuse_predictions else CONDITIONS:
        predict_method(
            fixed,
            prepared,
            manifest,
            work / name,
            name,
            variant(fixed, name, {}),
            commit,
            [clip],
        )
    inputs = scoring_inputs(fixed, prepared, manifest, [clip])
    print(
        "open descriptors before scoring",
        len(list(Path("/proc/self/fd").iterdir())),
        flush=True,
    )
    for name in CONDITIONS:
        _, reports = score_method(fixed, work / name, inputs)
        for reference, widths in reports.items():
            print(
                name,
                reference,
                {
                    w: v[0].report["strata"]["observed"]["scopes"]["all_frames"][
                        "readouts_2d"
                    ]["selected"]["f1"]
                    for w, v in widths.items()
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
