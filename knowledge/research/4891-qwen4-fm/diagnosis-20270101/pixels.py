"""What a metre along the ground, away from the camera, is in the image. CPU only.

The image is the one the network sees (its pixels, not those of the camera). A player who
is one metre further away and stands on the same ground moves up by a few pixels at most.
"""

from __future__ import annotations

import json

import numpy as np
from common import OUT, SETS, views
from transfer import norm

BINS = ((0, 16), (16, 23), (23, 40))


def main() -> None:
    found: dict = {p: [[] for _ in BINS] for p in SETS}
    wrong: dict = {p: [[] for _ in BINS] for p in SETS}
    for path in views():
        z = dict(np.load(path))
        use = z["posed"]
        x = z["pelvis"].astype(np.float64)
        c = x @ z["rotation"].T + z["translation"]
        ray, px = c[..., :2] / c[..., 2:], z["pelvis_px"]
        fit = [np.polyfit(ray[use][:, i], px[use][:, i], 1) for i in range(2)]
        left = max(
            np.abs(np.polyval(f, ray[use][:, i]) - px[use][:, i]).max()
            for i, f in enumerate(fit)
        )
        if left > 0.5:
            raise ValueError(f"{path}: not a pinhole camera, {left:.2f} px")

        def shown(y, fit=fit, z=z):
            c = y @ z["rotation"].T + z["translation"]
            return np.stack(
                [np.polyval(f, c[..., i] / c[..., 2]) for i, f in enumerate(fit)], -1
            )

        flat = x - z["center"]
        flat[..., 2] = 0
        flat /= norm(flat)[..., None]
        moved = norm(shown(x + 0.5 * flat) - shown(x - 0.5 * flat))
        off = norm(shown(z["pelvis_main"][16].astype(np.float64)) - shown(x))
        far = norm(x - z["center"])
        part = str(z["part"])
        for i, (a, b) in enumerate(BINS):
            here = use & (far >= a) & (far < b)
            found[part][i].append(moved[here])
            wrong[part][i].append(off[here])
    out = {}
    for part in SETS:
        out[part] = []
        for i, (a, b) in enumerate(BINS):
            m, e = np.concatenate(found[part][i]), np.concatenate(wrong[part][i])
            row = dict(
                from_m=a,
                to_m=b,
                n=len(m),
                px_per_metre=float(np.median(m)),
                error_px=float(np.median(e)),
            )
            out[part].append(row)
            print(part, row, f"1 px = {100 / row['px_per_metre']:.0f} cm")
    (OUT / "pixels.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
