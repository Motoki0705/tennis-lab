"""Descriptive comparison of the single final-test outputs (baseline vs candidate)."""
import json, sys
import numpy as np
from pathlib import Path
from collections import Counter
o = Path(sys.argv[1])
def ang(a, b):
    d = np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    return np.degrees(d)
FIELDS = ["fixed_residual_px","root_valid","heading_valid","mesh_valid","root_reason","root_position_m","yaw_rad","heading_rad"]
tot = Counter(); rows = []
for f in sorted((o / "candidate").glob("*.npz")):
    c = np.load(f); b = np.load(o / "baseline" / f.name); r = np.load(o / "reference" / f.name)
    assert c["keys"].tobytes() == b["keys"].tobytes() == r["keys"].tobytes()
    P_, T = c["mesh_valid"].shape
    diff = np.zeros((P_, T), bool)
    for k in FIELDS:
        x, y = b[k], c[k]
        xb = x.reshape(P_, T, -1).view(np.uint8) if x.ndim > 2 else x.reshape(P_, T, 1).view(np.uint8)
        yb = y.reshape(P_, T, -1).view(np.uint8) if y.ndim > 2 else y.reshape(P_, T, 1).view(np.uint8)
        diff |= (xb != yb).any(axis=-1)
    bv, cv = b["mesh_valid"], c["mesh_valid"]
    rec = ~bv & cv; lost = bv & ~cv; both = bv & cv
    repl = both & diff
    other = diff & ~rec & ~repl
    strong = r["heading_score_mask"]; ref = r["reference_heading_rad"]
    weak = ~strong & np.isfinite(ref)
    eb, ec = ang(b["heading_rad"], ref), ang(c["heading_rad"], ref)
    common = both & np.isfinite(eb) & np.isfinite(ec)
    name = f.stem
    tot.update(recovered=int(rec.sum()), lost=int(lost.sum()), replaced=int(repl.sum()), other_changed=int(other.sum()),
               changed=int(diff.sum()), rows=int(diff.size))
    for kind, m in (("strong", strong), ("weak", weak)):
        mm = m & common
        tot[f"{kind}_common"] += int(mm.sum())
        for th in (45, 90, 135):
            tot[f"{kind}_b_ge{th}"] += int((mm & (eb >= th)).sum()); tot[f"{kind}_c_ge{th}"] += int((mm & (ec >= th)).sum())
        mr = m & repl & np.isfinite(eb) & np.isfinite(ec)
        tot[f"repl_{kind}"] += int(mr.sum())
        for th in (90, 135):
            tot[f"repl_{kind}_b_ge{th}"] += int((mr & (eb >= th)).sum()); tot[f"repl_{kind}_c_ge{th}"] += int((mr & (ec >= th)).sum())
        tot[f"repl_{kind}_moved10"] += int((mr & (np.abs(ec - eb) >= 10)).sum())
    # replaced segments (contiguous per player)
    for p in range(P_):
        t = np.nonzero(repl[p])[0]
        if t.size:
            segs = np.split(t, np.nonzero(np.diff(t) > 1)[0] + 1)
            for s in segs:
                sep = ang(b["heading_rad"][p, s], c["heading_rad"][p, s])
                kinds = Counter(np.where(strong[p, s], "strong", np.where(weak[p, s], "weak", "absent")))
                rows.append(dict(clip=name, player=int(c["keys"]["raw_player_id"][p, s[0]]) if "raw_player_id" in c["keys"].dtype.names else p,
                                 start=int(c["keys"]["frame"][p, s[0]]), end=int(c["keys"]["frame"][p, s[-1]]), n=int(s.size),
                                 max_change=float(np.nanmax(sep)), ref=dict(kinds),
                                 weak_err_b=float(np.nanmedian(eb[p, s][weak[p, s]])) if weak[p, s].any() else None,
                                 weak_err_c=float(np.nanmedian(ec[p, s][weak[p, s]])) if weak[p, s].any() else None,
                                 strong_err_b=float(np.nanmax(eb[p, s][strong[p, s]])) if strong[p, s].any() else None,
                                 strong_err_c=float(np.nanmax(ec[p, s][strong[p, s]])) if strong[p, s].any() else None))
json.dump({"totals": tot, "replaced_segments": rows}, open(sys.argv[2], "w"), indent=1)
print(json.dumps(tot)); [print(x) for x in rows]
