"""What the last error of C is made of: a shift of a whole flight, a tilt, or wiggles.

For every flight of a view, the error of the ball gets a least-squares constant and line in
time. The shares are of the squared error. The pelvis gets the mean of the clip and a slow
part (Gaussian of 15 frames). ``gravity`` asks what the flight physics could see of a wrong
depth: a ball that looks the same in the image, but is d of D metres too far, falls with
g (1 + d / D). CPU only.
"""

from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
from common import OUT, SETS, boot, views
from transfer import by_clip, norm, ratio, sets_of, slow

LEAST = 6  # frames of a flight


def one(path) -> dict:
    z, out = dict(np.load(path)), {}
    use, seconds = z["ball_use"] & z["free"], z["seconds"]
    truth = z["ball"].astype(np.float64)
    line = truth - z["center"]
    line /= norm(line)[:, None]
    for g, step in (
        ("main", 16),
        ("main13", 12),
        ("geometry", 16),
        ("halfway", 16),
        ("first", 0),
    ):
        source = dict(main13="main", first="main").get(g, g)
        wrong = z[f"ball_{source}"][step].astype(np.float64) - truth
        parts = dict.fromkeys(
            ("all", "shift", "tilt", "rest", "depth", "shift_depth", "rest_depth"), 0.0
        )
        gravity, size = [], []
        for f in np.unique(z["flight"][z["flight"] >= 0]):
            here = use & (z["flight"] == f)
            if here.sum() < LEAST:
                continue
            e, t = wrong[here], seconds[here]
            basis = np.stack([np.ones_like(t), t - t.mean()], 1)
            fit = np.linalg.lstsq(basis, e, rcond=None)[0]
            shift, tilt = basis[:, :1] * fit[:1], basis[:, 1:] * fit[1:]
            rest = e - shift - tilt
            way = line[here]
            along = (e * way).sum(-1)
            for name, x in (
                ("all", e),
                ("shift", shift),
                ("tilt", tilt),
                ("rest", rest),
            ):
                parts[name] += float(np.square(x).sum())
            parts["depth"] += float(np.square(along).sum())
            parts["shift_depth"] += float(len(e) * np.square(along.mean()))
            parts["rest_depth"] += float(np.square((rest * way).sum(-1)).sum())
            gravity.append(9.81 * abs(along.mean()) / z["ball_depth"][here].mean())
            size.append(norm(shift[0]))
        for name, x in parts.items():
            out[f"{g}/{name}"] = x
        out[f"{g}/gravity_mps2"] = float(np.mean(gravity)) if gravity else np.nan
        out[f"{g}/shift_cm"] = float(100 * np.mean(size)) if size else np.nan
        posed = z["posed"]
        e = z[f"pelvis_{source}"][step].astype(np.float64) - z["pelvis"]
        mean = np.stack(
            [
                e[:, p][posed[:, p]].mean(0) if posed[:, p].any() else np.zeros(3)
                for p in range(4)
            ]
        )
        rest = e - mean
        easy = slow(rest, posed, 15.0)
        for name, x in (
            ("all", e),
            ("shift", np.broadcast_to(mean, e.shape)),
            ("slow", easy),
            ("rest", rest - easy),
        ):
            out[f"{g}/pelvis_{name}"] = float(np.square(x[posed]).sum())
    return dict(part=str(z["part"]), clip=str(z["clip"]), values=out)


def main() -> None:
    with Pool(10) as pool:
        rows = pool.map(one, views(), chunksize=4)
    result = {}
    for part, some in sets_of(rows).items():
        r = {}
        for g in ("first", "main", "main13", "geometry", "halfway"):
            for name in ("shift", "tilt", "rest", "depth", "shift_depth", "rest_depth"):
                r[f"{g}/{name}"] = ratio(some, f"{g}/{name}", f"{g}/all")
            for name in ("shift", "slow", "rest"):
                r[f"{g}/pelvis_{name}"] = ratio(
                    some, f"{g}/pelvis_{name}", f"{g}/pelvis_all"
                )
            for name in ("gravity_mps2", "shift_cm"):
                r[f"{g}/{name}"] = boot(by_clip(some, f"{g}/{name}"))
        result[part] = r
    (OUT / "errors.json").write_text(json.dumps(result))
    for part in SETS:
        print(part)
        for k, v in result[part].items():
            if k.startswith(("first", "main")):
                print(f"  {k:22} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]")


if __name__ == "__main__":
    main()
