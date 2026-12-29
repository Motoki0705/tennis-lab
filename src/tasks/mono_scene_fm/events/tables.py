"""Tables and histograms of what ``values`` measured on the training clips.

``tables.csv`` has one line for each quantity and group: how many there are, how many have
a value, and the distribution. A group of fewer than 30 is marked ``few``: read the line of
all instead. ``left_out.csv`` says why the others have none, ``extremes.csv`` which contacts
and flights are at both ends, and the pictures show the quantities behind a value.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from ..features.inputs import Row
from .measure import views
from .scores import REACH
from .sources import FPS
from .values import ENOUGH, describe

INK, QUIET, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
SERIES = ("#2a78d6", "#1baf7a", "#eda100")
UNITS = dict(m="m", mps="m/s", mps2="m/s²", s="s", px="px", deg="度", hz="回/秒")
AWAY = 0.3  # seconds: the window of the time to an event
EDGES = (0, 0.017, 0.034, 0.05, 0.067, 0.1, 0.2, np.inf)


def angle(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """Degrees between two velocities."""
    x, y = a.to_numpy(), b.to_numpy()
    size = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    cosine = np.clip((x * y).sum(1) / size, -1, 1)
    return pd.Series(np.degrees(np.arccos(cosine)), a.index)


def with_changes(contacts: pd.DataFrame) -> pd.DataFrame:
    """What follows from the velocities on both sides of a contact."""
    axes = list("xyz")
    before = contacts[[f"v{a}_before" for a in axes]].set_axis(axes, axis=1)
    after = contacts[[f"v{a}_after" for a in axes]].set_axis(axes, axis=1)
    level = [np.hypot(v.x, v.y) for v in (before, after)]
    return contacts.assign(
        speed_before_mps=np.linalg.norm(before, axis=1),
        speed_after_mps=np.linalg.norm(after, axis=1),
        change_mps=np.linalg.norm(after - before, axis=1),
        turn_deg=angle(before, after),
        rebound=np.where(contacts.kind == "bounce", -after.z / before.z, np.nan),
        level_ratio=level[1] / level[0],
        falls_deg=np.degrees(np.arctan2(-before.z, level[0])),
        rises_deg=np.degrees(np.arctan2(after.z, level[1])),
    )


def with_hitters(shots: pd.DataFrame) -> pd.DataFrame:
    """Whether the hitter has the nearest wrist, and how far the others are."""
    own = shots[["wrist_left_m", "wrist_right_m"]].min(axis=1)
    known = own.notna() & shots.others_m.notna()
    return shots.assign(
        others_in_reach=(shots.others_m <= REACH[1]).astype(float).where(known),
        others_margin_m=(shots.others_m - own).where(known),
        nearest_is_hitter=(shots.others_m > own).astype(float).where(known),
    )


def between_contacts(clips: Mapping[str, Row]) -> pd.DataFrame:
    """Seconds between contacts that follow each other in a play, by their kinds."""
    rows = []
    for name, row in clips.items():
        kinds = {e["frame"]: e["kind"] for e in row["events"]}
        rows += [
            dict(clip=name, match=row["match"], seconds=(b - a) / FPS)
            | dict(players_per_side=row["players_per_side"])
            | dict(pair=f"{kinds[a]}→{kinds[b]}")
            for a, b in row["flights"]
        ]
    return pd.DataFrame(rows)


def shares(clips: Mapping[str, Row]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Of the play that is known: by clip the time that is far from every contact, and by
    view the frames whose ball is estimated."""
    times, frames = [], []
    for name, row in clips.items():
        start = {k: row[k] for k in ("match", "players_per_side")} | dict(clip=name)
        play = np.array(row["known"]["shot"]).reshape(-1, 2)
        if not len(play):
            continue
        at = np.concatenate([np.arange(a, b) for a, b in play])
        contacts = np.array([e["frame"] for e in row["events"]], np.float64)
        apart = np.abs(at[:, None] - contacts).min(1, initial=np.inf) / FPS
        times.append(start | dict(quiet_share=float((apart > AWAY).mean())))
        for view in row["views"].values():
            here = np.array(view["cam0_frame"])[:, None]
            seen = ((here >= play[:, 0]) & (here <= play[:, 1])).any(1)
            guessed = np.isin(np.arange(len(here)), view["ball_estimated"])
            frames.append(start | dict(estimated_share=float(guessed[seen].mean())))
    return pd.DataFrame(times), pd.DataFrame(frames)


def groups(
    rows: pd.DataFrame, by: tuple[str, ...]
) -> Iterator[tuple[str, pd.DataFrame]]:
    yield "all", rows
    for column in ("match", "players_per_side", *by):
        for value, own in rows.groupby(column):
            yield f"{column}={value}", own


def lines(
    section: str, rows: pd.DataFrame, columns: tuple[str, ...], by: tuple[str, ...] = ()
) -> Iterator[Row]:
    for column in columns:
        for name, own in groups(rows, by):
            found = describe(own[column].to_numpy())
            yield (
                dict(
                    section=section,
                    quantity=column,
                    unit=UNITS.get(column.rsplit("_", 1)[-1], ""),
                    group=name,
                    of=len(own),
                    valid=found["n"] / len(own),
                    few=found["n"] < ENOUGH,
                )
                | found
            )


def why_not(contact: Row, copied: Row, row: Row) -> str:
    """The first reason why a contact lacks something."""
    if contact["clip"] in copied["clips"]:
        return "2D points drawn from a curve"
    sides = [contact["before"], contact["after"]]
    joined = [any(f[1 - i] == contact["frame"] for f in row["flights"]) for i in (0, 1)]
    if not any(sides):
        return "too few measured frames on both sides"
    if contact["kind"] == "shot" and np.isnan(contact["wrist_right_m"]):
        return "no pose of the hitter at the contact"
    if all(sides):
        return ""
    if any(j and not s for j, s in zip(joined, sides, strict=True)):
        return "too few measured frames on one side"
    return "first or last of the play: one side only"


def extremes(
    section: str, rows: pd.DataFrame, columns: tuple[str, ...]
) -> Iterator[Row]:
    for column in columns:
        own = rows[rows[column].notna()].sort_values(column)
        for end, part in (("low", own.head(5)), ("high", own.tail(5)[::-1])):
            for _, r in part.iterrows():
                yield dict(
                    section=section, quantity=column, end=end, clip=r.clip_name
                ) | {
                    "id": r.get("id", ""),
                    "frame": r.get("frame", r.get("first")),
                    "value": r[column],
                }


def histogram(
    path: Path,
    title: str,
    label: str,
    series: Mapping[str, np.ndarray],
    limits: tuple[float, float],
    marks: tuple[float, ...] = (),
) -> None:
    """One row for each series, on one scale. ``marks`` are the values that were chosen."""
    figure, axes = plt.subplots(
        len(series), 1, sharex=True, figsize=(7, 1.2 + 1.5 * len(series)), squeeze=False
    )
    figure.set_facecolor(SURFACE)
    bins = np.linspace(*limits, 41)
    for axis, (name, values), color in zip(
        axes[:, 0], series.items(), SERIES, strict=False
    ):
        values = values[np.isfinite(values)]
        inside = values[(values >= limits[0]) & (values <= limits[1])]
        axis.hist(inside, bins, color=color, rwidth=0.88)
        axis.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=QUIET, length=0, labelsize=8)
        for mark in marks:
            axis.axvline(mark, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        text = f"{name}  n={len(values)}"
        if outside := len(values) - len(inside):
            text += f"  ({outside} outside)"
        axis.set_title(text, loc="left", fontsize=9, color=QUIET)
    axes[-1, 0].set_xlabel(label, color=QUIET, fontsize=9)
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--values", type=Path, required=True, help="output of values")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--copied", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True, help="views.json")
    parser.add_argument("--output", type=Path, required=True, help="a new folder")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    clips = json.loads(args.table.read_text())["clips"]
    clips = {n: clips[n] for n in views(clips, "train")}
    copied = json.loads(args.copied.read_text())
    values = json.loads((args.values / "values.json").read_text())["values"]
    contacts = with_changes(pd.read_csv(args.values / "contacts.csv"))
    contacts["clip_name"] = contacts["clip"]
    flights = pd.read_csv(args.values / "flights.csv")
    flights["clip_name"] = flights["clip"]
    shots = with_hitters(contacts[contacts.kind == "shot"])
    own = shots[shots.hitter_source.isin(("ai", "singles"))]
    own = own.assign(sides=np.where(own.before & own.after, "both", "one"))
    size = pd.qcut(own.stature_m, 3, labels=["small", "middle", "large"])
    own = own.assign(body=size.astype(str).where(size.notna()))
    bounces = contacts[contacts.kind == "bounce"]
    fall = pd.cut(-bounces.vz_before, [0, 4, 6, 8, np.inf]).astype(str)
    bounces = bounces.assign(fall_mps_in=fall)

    rows = [
        dict(clip=n, match=r["match"], players_per_side=r["players_per_side"])
        | {
            f"{kind}_hz": sum(e["kind"] == kind for e in r["events"]) / seconds
            for kind in ("shot", "bounce", "net")
        }
        for n, r in clips.items()
        if (seconds := sum(b - a for a, b in r["known"]["shot"]) / FPS)
    ]
    seen = pd.DataFrame(json.loads(args.views.read_text()))
    seen["players_per_side"] = seen["clip"].map(lambda n: clips[n]["players_per_side"])
    for i, name in enumerate(("p5", "p50", "p95", "p99")):
        seen[f"without_view_{name}_m"] = seen.moved_m.str[i]
    seen["reprojection_p50_px"] = seen.used_px.str[0]
    seen["reprojection_p95_px"] = seen.used_px.str[1]
    seen["clock_lag_s"] = seen.lag_frames / FPS
    apart = between_contacts(clips)
    quiet, guessed = shares(clips)
    contacts["time_sigma_s"] = contacts.sigma_frames / FPS
    steps = tuple(f"reach_{i:+d}_m" for i in (*range(-5, 0), *range(1, 6)))
    found = [
        *lines(
            "quality",
            seen,
            (
                "without_view_p50_m",
                "without_view_p95_m",
                "reprojection_p50_px",
                "reprojection_p95_px",
                "clock_lag_s",
            ),
        ),
        *lines("quality", guessed, ("estimated_share",)),
        *lines("event", pd.DataFrame(rows), ("shot_hz", "bounce_hz", "net_hz")),
        *lines("event", quiet, ("quiet_share",)),
        *lines("event", contacts, ("time_sigma_s",), ("kind",)),
        *lines("event", apart, ("seconds",), ("pair",)),
        *lines(
            "hitter",
            own,
            (
                "nearest_is_hitter",
                "others_margin_m",
                "others_m",
                "others_in_reach",
                "wrist_mps",
            ),
            ("stroke", "side", "hitter_source"),
        ),
        *lines(
            "reach",
            own,
            (
                "reach_m",
                "reach_triangulated_m",
                "other_hand_m",
                "shoulder_m",
                "pelvis_m",
            ),
            ("stroke", "hand", "hitter_source", "sides", "body"),
        ),
        *lines("reach", own, steps),
        *lines(
            "flight",
            flights,
            (
                "seconds",
                "speed_mps",
                "speed_end_mps",
                "slowing_mps2",
                "drag_drag",
                "spin",
                "rms_gravity_m",
                "rms_drag_m",
                "rms_spin_m",
                "rms_along_m",
                "rms_across_m",
                "rms_height_m",
            ),
            ("ball", "begins"),
        ),
        *lines(
            "bounce",
            bounces,
            (
                "height_m",
                "vz_before",
                "vz_after",
                "rebound",
                "level_ratio",
                "falls_deg",
                "rises_deg",
            ),
            ("ball", "fall_mps_in"),
        ),
        *lines(
            "contact",
            contacts,
            ("speed_before_mps", "speed_after_mps", "change_mps", "turn_deg", "gap_m"),
            ("kind",),
        ),
    ]
    with np.load(args.values / "differences.npz") as z:
        for stride in (1, 2, 3):
            size = np.linalg.norm(z[f"acceleration_{stride}"], axis=1)
            near = pd.cut(z[f"near_{stride}"], EDGES, right=False).astype(str)
            use = z[f"measured_{stride}"]
            for name in ("all", *pd.unique(near[use])):
                part = use if name == "all" else use & (near == name)
                found.append(
                    dict(section="flight", quantity=f"residual_stride_{stride}_mps2")
                    | dict(unit="m/s²", group=f"seconds_from_contact={name}")
                    | dict(of=int(part.sum()), valid=1.0, few=part.sum() < ENOUGH)
                    | describe(size[part])
                )
    pd.DataFrame(found).to_csv(args.output / "tables.csv", index=False)
    reasons = pd.Series(
        [why_not(r, copied, clips[r["clip"]]) for r in contacts.to_dict("records")]
    )
    left = pd.crosstab([contacts.match, contacts.kind], reasons.to_numpy())
    left.rename(columns={"": "both sides, and a pose"}).to_csv(
        args.output / "left_out.csv"
    )
    pd.DataFrame(
        [
            *extremes("reach", own, ("reach_m",)),
            *extremes("bounce", bounces, ("height_m", "rebound", "gap_m")),
            *extremes("shot", shots, ("gap_m", "others_margin_m")),
            *extremes("flight", flights, ("seconds", "drag_drag", "rms_spin_m")),
        ]
    ).to_csv(args.output / "extremes.csv", index=False)

    balls = {"soft tennis (001-003)": "soft", "tennis (004, 005, 007)": "hard"}
    histogram(
        args.output / "reach.png",
        "From the ball to the wrist of the hand with the racket",
        "m",
        {
            s: own.reach_m[own.stroke == s].to_numpy()
            for s in ("groundstroke", "serve", "volley")
        },
        (0.2, 1.2),
        tuple(values["reach"]["value"]),
    )
    histogram(
        args.output / "drag.png",
        "Drag of each flight of 0.3 s or more",
        "per metre",
        {n: flights.drag_drag[flights.ball == b].to_numpy() for n, b in balls.items()},
        (-0.01, 0.08),
        (values["drag"]["value"],),
    )
    histogram(
        args.output / "rebound.png",
        "Vertical speed after a bounce over that before it",
        "",
        {n: bounces.rebound[bounces.ball == b].to_numpy() for n, b in balls.items()},
        (0.4, 1.1),
        tuple(values["restitution"]["value"]),
    )
    histogram(
        args.output / "height.png",
        "Height of the centre of the ball at a bounce",
        "m",
        {n: bounces.height_m[bounces.ball == b].to_numpy() for n, b in balls.items()},
        (-0.04, 0.08),
        (values["radius"]["value"],),
    )
    histogram(
        args.output / "gap.png",
        "Distance between the flights before and after a contact",
        "m",
        {k: contacts.gap_m[contacts.kind == k].to_numpy() for k in ("shot", "bounce")},
        (0, 0.8),
        (values["contact_scale"]["value"],),
    )
    print((args.output / "left_out.csv").read_text())


if __name__ == "__main__":
    main()
