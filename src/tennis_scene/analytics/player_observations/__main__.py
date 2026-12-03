"""Write one Meiji V6 player-observation document as JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from src.tennis_scene.analytics.player_observations.candidates import build_observations
from src.tennis_scene.analytics.player_observations.inputs import (
    IDENTITY_CONDITIONS,
    FrozenInputs,
)
from src.utils.tennis_scoring import CourtEnd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--identity", required=True, choices=IDENTITY_CONDITIONS)
    parser.add_argument("--auto-binding-sha256")
    parser.add_argument("--opening-a-end", required=True, type=int, choices=(-1, 1))
    args = parser.parse_args()
    inputs = FrozenInputs.read(args.benchmark, args.manifest_sha256)
    identity = inputs.identity(
        args.identity, auto_binding_sha256=args.auto_binding_sha256
    )
    document = build_observations(
        inputs, identity, opening_a_end=cast(CourtEnd, args.opening_a_end)
    )
    print(json.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
