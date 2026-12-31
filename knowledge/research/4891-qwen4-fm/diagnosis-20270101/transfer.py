"""What of a correction by the drawing stays: in the estimate, in the state, by frequency
and by situation. Everything from ``collect.py``. CPU only.

The path is x[k+1] = x[k] + v[k]/K with x_hat[k] = x[k] + (1 - s[k]) v[k], so

    x[k] = (1 - s) noise + s m[k],   m[k+1] = ((k-1)(K-k)/(K-k+1) m[k] + K/(K-k+1) x_hat[k]) / k

and ``m``, what the state already holds of the answer, follows from the saved estimates
without the noise. Also x_hat[k+1] - x_hat[k] = (1 - s[k+1]) (v[k+1] - v[k]).
"""

from __future__ import annotations

import json
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from common import FIRST, OUT, READ, SETS, STEPS, K, boot, views
from scipy.ndimage import gaussian_filter1d

SMOOTH = (3, 8, 15)


def held(seen: np.ndarray) -> np.ndarray:
    """m[k] for k = 2 ... K + 1, from x_hat[1 ... K]."""
    result, m = [], np.zeros_like(seen[0])
    for k in range(1, K + 1):
        left = K - k + 1
        m = ((k - 1) * (K - k) / left * m + K / left * seen[k - 1]) / k
        result.append(m)
    return np.stack(result)


def norm(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x, axis=-1)


def slow(x: np.ndarray, use: np.ndarray, sigma: float) -> np.ndarray:
    """Along the first axis, from the used times only."""
    w = gaussian_filter1d(use.astype(float), sigma, axis=0, mode="constant")
    y = gaussian_filter1d(
        np.where(use[..., None], x, 0), sigma, axis=0, mode="constant"
    )
    return y / np.maximum(w, 1e-6)[..., None]


def accel(x: np.ndarray, t: np.ndarray, use: np.ndarray) -> float:
    keep = use[:-2] & use[1:-1] & use[2:]
    a = norm(np.diff(x, 2, axis=0) - np.diff(t, 2, axis=0))[keep]
    return float(1000 * a.mean()) if a.size else np.nan


def one(path) -> dict:
    z = dict(np.load(path))
    row = dict(
        file=path.name,
        part=str(z["part"]),
        clip=str(z["clip"]),
        camera=str(z["camera"]),
    )
    out: dict[str, float] = {}
    counts: dict[str, int] = {}

    def add(name: str, values: np.ndarray) -> None:
        out[name] = float(values.mean()) if values.size else np.nan
        counts[name] = int(values.size)

    near_hit = z["near_shot"]
    things = dict(
        ball=(z["ball"], z["ball_use"]),
        pelvis=(z["pelvis"], z["posed"]),
    )
    for thing, (truth, use) in things.items():
        truth = truth.astype(np.float64)
        gens = {
            g: z[f"{thing}_{g}"].astype(np.float64)
            for g in ("main", "geometry", "halfway")
        }
        error = {g: norm(x - truth) for g, x in gens.items()}
        for g, e in error.items():
            for i in range(K + 1):
                add(f"{thing}/{g}/{i + 1}", e[i][use])
            m = held(gens[g])
            for i in range(K):
                add(f"{thing}/{g}/state/{i + 2}", norm(m[i] - truth)[use])
        # Directions: along the line of sight, and across it.
        line = truth - z["center"]
        line /= norm(line)[..., None]
        moved = gens["main"] - gens["geometry"]
        parts = dict(all=moved)
        parts["depth"] = (moved * line).sum(-1, keepdims=True) * line
        parts["across"] = moved - parts["depth"]
        for name, d in parts.items():
            for i in range(K + 1):
                out[f"{thing}/size/{name}/{i + 1}"] = float(np.square(d[i][use]).sum())
            for k in READ:
                for j in range(1, 5):
                    if k + j <= K + 1:
                        dot = (d[k - 1 + j] * d[k - 1]).sum(-1)[use].sum()
                        out[f"{thing}/dot/{name}/{k}/{j}"] = float(dot)
        # The change of the velocity at a read step, and whether the next one takes it back.
        for g in gens:
            step = np.diff(gens[g][:K], axis=0)
            for i in range(K - 2):
                a, b = step[i][use], step[i + 1][use]
                far = (norm(a) > 0.01) & (norm(b) > 0.01)
                add(
                    f"{thing}/{g}/turn/{i + 2}",
                    (a * b).sum(-1)[far] / (norm(a) * norm(b))[far],
                )
                add(f"{thing}/{g}/jump/{i + 2}", norm(a) / (1 - (i + 1) / K))
        # How fast a correction changes in time, and what its slow part is worth at the end.
        end = gens["main"][K]
        keep13 = moved[12]
        choices = dict(
            euler=end,
            read13=gens["main"][12],
            mean_read=gens["main"][[4, 8, 12]].mean(0),
            mean_last4=gens["main"][12:16].mean(0),
            carried=end + keep13,
            half=end + 0.5 * keep13,
            geometry=gens["geometry"][K],
        )
        for sigma in SMOOTH:
            part = slow(keep13, use, sigma)
            choices[f"carried_slow{sigma}"] = end + part
            for k in READ:
                d = moved[k - 1]
                out[f"{thing}/slow{sigma}/{k}"] = float(
                    np.square(slow(d, use, sigma)[use]).sum()
                )
        for name, x in choices.items():
            add(f"{thing}/end/{name}", norm(x - truth)[use])
            out[f"{thing}/accel/{name}"] = accel(x, truth, use)
        # By situation: the error, what reading gave, what was left of it, and the end.
        if thing == "ball":
            seen = use & z["free"]
            where = dict(
                all=use,
                flight=seen,
                shot=use & near_hit,
                bounce=use & z["near_bounce"],
                net=use & z["near_net"],
                behind_player=use & z["ball_behind"],
                clear=use & ~z["ball_on_player"] & ~z["ball_outside"],
                outside=use & z["ball_outside"],
                low=use & (truth[:, 2] < 1),
                high=use & (truth[:, 2] >= 2),
                far=use & (z["ball_depth"] >= 23),
                close=use & (z["ball_depth"] < 16),
            )
        else:
            covered = z["covered"]
            px = z["pelvis_px"]
            apart = np.full(use.shape, np.inf)
            for a in range(4):
                for b in range(4):
                    if a != b:
                        gap = norm(px[:, a] - px[:, b])
                        both = z["posed"][:, a] & z["posed"][:, b]
                        apart[:, a] = np.where(
                            both, np.minimum(apart[:, a], gap), apart[:, a]
                        )
            sides = np.zeros_like(use)
            sides[:, :2] = True
            speed = np.zeros(use.shape)
            speed[1:] = 30 * norm(np.diff(truth, axis=0))
            where = dict(
                all=use,
                near=use & sides,
                far=use & ~sides,
                covered=use & (covered >= 0.3),
                clear=use & (covered == 0),
                crossing=use & (apart < 40),
                apart=use & (apart >= 100),
                at_shot=use & near_hit[:, None],
                fast=use & (speed >= 3),
                still=use & (speed < 1),
            )
        for name, here in where.items():
            for g in ("main", "geometry"):
                for k in (1, 4, *(j for r in READ for j in (r, r + 1)), 17):
                    add(f"{thing}/where/{name}/{g}/{k}", error[g][k - 1][here])
    pose = z["posed"]
    for g in ("main", "geometry", "halfway"):
        for i in range(K + 1):
            add(f"mpjpe/{g}/{i + 1}", z[f"mpjpe_{g}"][i][pose])
    for i in range(K + 1):
        out[f"pose/size/all/{i + 1}"] = float(z["pose_moved"][i][pose].sum())
    for k in READ:
        out[f"pose/dot/all/{k}/1"] = float(z["pose_kept"][k - 1][pose].sum())
    return row | dict(values=out, counts=counts)


def by_clip(rows: list[dict], name: str) -> dict[str, float]:
    found = defaultdict(list)
    for r in rows:
        v = r["values"].get(name, np.nan)
        if np.isfinite(v):
            found[r["clip"]].append(v)
    return {c: float(np.mean(v)) for c, v in sorted(found.items())}


def ratio(rows: list[dict], top: str, below: str) -> tuple[float, float, float]:
    """Of sums, the clips drawn again."""
    a, b = by_clip(rows, top), by_clip(rows, below)
    clips = [c for c in a if c in b]
    x, y = (np.array([d[c] for c in clips]) for d in (a, b))
    rng = np.random.default_rng(42)
    draw = rng.integers(0, len(clips), (10_000, len(clips)))
    again = x[draw].sum(1) / y[draw].sum(1)
    return float(x.sum() / y.sum()), *(
        float(v) for v in np.percentile(again, [2.5, 97.5])
    )


def sets_of(rows: list[dict]) -> dict[str, list[dict]]:
    found = {p: [r for r in rows if r["part"] == p] for p in SETS}
    six = found["match_006"]
    found["006-first23"] = [r for r in six if not r["clip"].startswith(FIRST)]
    found["006-added14"] = [r for r in six if r["clip"].startswith(FIRST)]
    return found


def main() -> None:
    with Pool(10) as pool:
        rows = pool.map(one, views(), chunksize=4)
    (OUT / "transfer-views.json").write_text(json.dumps(rows))
    result = {}
    for part, some in sets_of(rows).items():
        names = sorted({n for r in some for n in r["values"]})
        means = {
            n: boot(by_clip(some, n))
            for n in names
            if "/size/" not in n and "/dot/" not in n
        }
        kept = {}
        for thing in ("ball", "pelvis", "pose"):
            for name in ("all", "depth", "across") if thing != "pose" else ("all",):
                for k in READ:
                    for j in range(1, 5):
                        top = f"{thing}/dot/{name}/{k}/{j}"
                        if any(top in r["values"] for r in some):
                            kept[f"{thing}/{name}/{k}/{j}"] = ratio(
                                some, top, f"{thing}/size/{name}/{k}"
                            )
        shares = {
            f"{t}/slow{s}/{k}": ratio(some, f"{t}/slow{s}/{k}", f"{t}/size/all/{k}")
            for t in ("ball", "pelvis")
            for s in SMOOTH
            for k in READ
        }
        counts = {
            n: sum(r["counts"].get(n, 0) for r in some) for n in names if "/where/" in n
        }
        result[part] = dict(
            views=len(some),
            clips=len({r["clip"] for r in some}),
            means=means,
            kept=kept,
            slow=shares,
            counts=counts,
        )
    (OUT / "transfer.json").write_text(json.dumps(result))
    old = json.loads(STEPS.read_text())["sets"]
    for part in SETS:
        worst = 0.0
        for g in ("main", "geometry"):
            for t in ("ball", "pelvis"):
                theirs = old[part]["scores"][g][f"{t}_m"]["mean"]
                mine = [result[part]["means"][f"{t}/{g}/{i + 1}"][0] for i in range(17)]
                worst = max(worst, float(np.abs(np.subtract(mine, theirs)).max()))
        print(part, "largest difference to steps.json, m:", worst)


if __name__ == "__main__":
    main()
