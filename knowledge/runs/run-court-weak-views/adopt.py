"""Apply the acceptance rule that was fixed before the results; exit 3 when it fails.

Each candidate is compared with the baseline of the same seed. It passes when the Meiji
miss rate is lower for every seed and the median error on broadcast images is at most
0.3 px higher. Queued jobs that depend on the result are then started or cancelled.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from compare import rate, table
from report import errors

ALLOWED_BROADCAST_PX = 0.3


def broadcast_median(path: Path) -> float:
    rows = json.loads(path.read_text())["sets"]["tcd-val"]
    return float(np.median(errors(rows)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    passed = True
    for baseline, candidate in zip(args.baseline, args.candidate, strict=True):
        if baseline.stem.rsplit("-", 1)[1] != candidate.stem.rsplit("-", 1)[1]:
            raise ValueError(f"{baseline.stem} and {candidate.stem} differ in seed.")
        (clips, a), (other, b) = table(baseline), table(candidate)
        if clips != other or not np.array_equal(a[..., 1], b[..., 1]):
            raise ValueError("The two files do not score the same points.")
        broadcast = broadcast_median(candidate) - broadcast_median(baseline)
        ok = rate(b) < rate(a) and broadcast <= ALLOWED_BROADCAST_PX
        passed = passed and ok
        print(
            f"{baseline.stem} -> {candidate.stem}: Meiji {100 * rate(a):.1f} % -> "
            f"{100 * rate(b):.1f} %, broadcast {broadcast:+.2f} px, "
            f"{'pass' if ok else 'FAIL'}"
        )
    print("accepted" if passed else "not accepted")
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
