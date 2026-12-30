"""``allmatch-events-v1``: every contact in play, and where none can be missing.

The recorded contacts, corrected by what an AI read from the videos. Nobody confirmed them
by hand. The README says what each field means.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Row
from .native import Native, disorder
from .readings import Readings
from .sources import FPS, KINDS, ClipRecord, Contact, Kind, RecordedContacts, Side
from .tasks import stroke

VERSION = "allmatch-events-v1"
SHARPEST = 0.2  # frames of cam0: no look is better
BEYOND = 6  # frames behind the last contact of a play that a look covers
SAME = 4.0  # frames: a kink that close to a contact of its kind is that contact
AGREE = 2.0  # frames between two readers
TURNS = 2.5  # frames that a look may move the last contact behind the end of its play


@dataclass(frozen=True)
class Found:
    """A contact as the table has it. ``recorded`` is where it came from, if anywhere."""

    id: str
    kind: Kind
    frame: float
    sigma: float
    confidence: str
    evidence: str
    recorded: Contact | None
    side: Side | None = None
    player: int | None = None


def width(half: float) -> float:
    """The contact lies within ``half`` frames, anywhere."""
    return max(SHARPEST, half / math.sqrt(3))


def recorded_sigma(
    records: Mapping[str, ClipRecord], readings: Readings
) -> dict[str, float]:
    """RMS between the recorded times of a match and those of a second reader.

    From looks that were chosen without a view of the 3D ball.
    """
    apart: dict[str, list[float]] = {}
    for (clip, name), read in readings.moments.items():
        if read["why"] not in ("after", "control"):
            continue
        contact = next(c for c in records[clip].contacts if c.id == name)
        if contact.kind == read["kind"]:
            match = records[clip].match
            apart.setdefault(match, []).append(read["frame"] - contact.frame)
    return {m: float(np.sqrt(np.mean(np.square(d)))) for m, d in apart.items()}


def _settled(row: Row, contact: Contact | None) -> Found:
    side = row["side"] or (contact.side if contact is not None else None)
    return Found(
        contact.id if contact is not None else f"new{row['frame']:g}",
        row["kind"],
        row["frame"],
        width(row["half_width"]),
        "low" if row.get("doubtful") else "medium",
        "settled",
        contact,
        side if row["kind"] == "shot" else None,
        row.get("player"),
    )


def contacts(
    record: ClipRecord, readings: Readings, sigma: Mapping[str, float]
) -> list[Found]:
    """The contacts in the plays of a clip."""
    clip, found = record.clip, []
    settled = readings.settled.get(clip, [])
    again = {row["id"]: row for row in settled if row["id"] is not None}
    names = {c.id for c in record.contacts}
    if again.keys() - names:
        raise ValueError(f"{clip}: settled contacts that are not recorded")
    for contact in record.contacts:
        if not any(a <= contact.frame <= b for a, b in record.play):
            continue
        read = readings.moments.get((clip, contact.id))
        if (row := again.get(contact.id)) is not None:
            if row["kind"] in KINDS:
                found.append(_settled(row, contact))
        elif read is None:
            if not contact.in_play:
                continue
            if contact.source == "computed":
                raise ValueError(f"{clip}: nobody looked at {contact.id}")
            found.append(
                Found(
                    contact.id,
                    contact.kind,
                    float(contact.frame),
                    sigma[record.match],
                    "medium" if contact.certain else "low",
                    "record",
                    contact,
                    contact.side,
                )
            )
        elif read["kind"] == "none" and not contact.in_play:
            continue  # the look agrees with the record
        elif read["kind"] == contact.kind:
            close = abs(read["frame"] - contact.frame) <= AGREE
            found.append(
                Found(
                    contact.id,
                    contact.kind,
                    round(read["frame"], 3),
                    width(read["half_width"]),
                    "high" if close else "medium",
                    read["tag"],
                    contact,
                    contact.side,
                )
            )
        else:
            raise ValueError(
                f"{clip}: {contact.id} is recorded as {contact.kind} and read as "
                f"{read['kind']}, and nobody settled it"
            )
    placed = [row for row in settled if row["id"] is None]
    found += [_settled(row, None) for row in placed if row["kind"] in KINDS]
    for read in readings.kinks.get(clip, []):
        if read["kind"] == "none":
            continue
        if read["kind"] not in KINDS:
            raise ValueError(f"{clip}: {read['tag']} is not settled")
        frame = round(read["frame"], 3)
        if not any(
            f.kind == read["kind"] and abs(f.frame - frame) < SAME for f in found
        ):
            found.append(
                Found(
                    f"new{frame:g}",
                    read["kind"],
                    frame,
                    width(read["half_width"]),
                    "medium",
                    read["tag"],
                    None,
                )
            )
    found.sort(key=lambda f: f.frame)
    if any(b.frame <= a.frame for a, b in zip(found, found[1:], strict=False)):
        raise ValueError(f"{clip}: two contacts at one time")
    return found


def plays(
    record: ClipRecord, readings: Readings, found: Sequence[Found]
) -> list[tuple[list[Found], float, float, str]]:
    """Of each play the contacts, the first and last frame without a gap, and why there."""
    clip, result, taken = record.clip, [], 0
    spans = readings.spans.get(clip, [])
    ends = [row for row in spans if row["kind"] == "end"]
    clear = {(r["first"], r["last"]) for r in spans if r["kind"] != "end"}
    for first, last in record.play:
        own = [f for f in found if first <= f.frame <= last + TURNS]
        taken += len(own)
        # The play ends with a recorded contact, even if there turned out to be none.
        names = [c.id for c in record.contacts if c.frame == last and c.in_play]
        looks = [r for n in names if (r := readings.moments.get((clip, n))) is not None]
        if (end := next((r for r in ends if r["first"] == last), None)) is not None:
            until, why = float(end["last"]), end["reason"]
        elif looks:
            after = max(float(last), own[-1].frame + BEYOND if own else 0)
            until = float(min(after, looks[0]["seen_until"], record.frames - 1))
            why = f"{looks[0]['tag']}: nothing more behind the last contact"
        elif not names:
            until, why = float(last), "the adopted labels stop before the next contact"
        else:
            raise ValueError(f"{clip}: nobody looked behind the play until {last}")
        done = own[-1].frame if own else float(first)
        for a, b in record.unlabelable:
            if a > until or b < first or (a, b) in clear:
                continue
            if a <= done:
                raise ValueError(f"{clip}: the annotator could not judge {a} to {b}")
            until, why = a - 1.0, f"{why}. The annotator could not judge the rest"
        if done > until:
            raise ValueError(f"{clip}: a contact behind the known stretch at {until}")
        result.append((own, float(first), until, why))
    if taken != len(found):
        raise ValueError(f"{clip}: contacts outside of the plays")
    return result


def _hitter(
    found: Found, record: ClipRecord, readings: Readings, native: Native
) -> Row:
    """Who hit it, as a slot of cam0, and the hand on the racket."""
    clip, contact = record.clip, found.recorded
    slots = [int(p) for p in native.slots]
    if found.side is None:
        raise ValueError(f"{clip}: the side of {found.id} is not known")
    first = 0 if found.side == "near" else 2
    seen = None
    if contact is not None:
        seen = readings.hits.get((clip, contact.id))
    player, source = found.player, "ai"
    if player is None and record.players_per_side == 1:
        player, source = slots[first], "singles"
    elif player is None and seen is not None:
        player = seen.player
    elif player is None and contact is not None and contact.kind == "shot":
        rule = native.hitter(contact)
        if rule.resolution_status == "resolved":
            player, source = rule.local_player_index, "rule"
    if player is None:
        return dict(hitter=None, hitter_state="side_only", hitter_source=None) | dict(
            hand="unknown", hand_source=None
        )
    slot = slots.index(player)
    if not first <= slot < first + record.players_per_side:
        raise ValueError(f"{clip}: {found.id} is hit from the other side")
    hand, hand_source = "unknown", None
    if seen is not None and seen.hand != "unknown":
        hand, hand_source = seen.hand, "shot"
    elif (held := readings.racket_hand(record.match, clip, player)) is not None:
        hand, hand_source = held, "player"
    return dict(
        hitter=slot,
        hitter_state="person",
        hitter_source=source,
        hand=hand,
        hand_source=hand_source,
    )


def _stroke(
    found: Found, before: Found | None, clip: str, readings: Readings
) -> tuple[str, str]:
    """The kind of the shot, and whether an AI saw it or the contact before tells it."""
    for (name, frame), kind in readings.strokes.items():
        if name == clip and abs(frame - found.frame) < 0.1:
            return kind, "ai"
    contact = found.recorded
    if contact is not None and contact.kind == "shot" and contact.source == "ai":
        return stroke(contact.subtype), "ai"
    if before is None:
        return "serve", "order"
    if before.kind == "bounce":
        return "groundstroke", "order"
    raise ValueError(f"{clip}: nobody said what the shot at {found.frame} is")


def of_clip(
    record: ClipRecord, readings: Readings, native: Native, sigma: Mapping[str, float]
) -> Row:
    found = contacts(record, readings, sigma)
    events, flights, ends = [], [], []
    known = []
    for own, first, until, why in plays(record, readings, found):
        known.append([first, until])
        ends.append(dict(play=own[-1].id if own else None, known_to=until, reason=why))
        for i, f in enumerate(own):
            event: Row = dict(
                id=f.id,
                kind=f.kind,
                frame=f.frame,
                seconds=f.frame / FPS,
                frame_sigma=round(f.sigma, 3),
                source="ai",
                confidence=f.confidence,
                evidence=f.evidence,
                recorded_as=None if f.recorded is None else f.recorded.source,
            )
            if f.kind == "shot":
                kind, told = _stroke(
                    f, own[i - 1] if i else None, record.clip, readings
                )
                event |= dict(side=f.side, stroke=kind, stroke_source=told)
                event |= _hitter(f, record, readings, native)
            events.append(event)
        flights += [[a.frame, b.frame] for a, b in zip(own, own[1:], strict=False)]
    looked = readings.kinks.get(record.clip, [])
    kinks = [read["at"] for read in looked if read["kind"] == "none"]
    return dict(
        match=record.match,
        split=record.split,
        players_per_side=record.players_per_side,
        recorded_as=record.source,
        known={kind: known for kind in KINDS},
        events=events,
        flights=flights,
        ends=ends,
        disorder=disorder(native, flights, kinks),
    )


def clocks(inputs: AllMatchInputs, teacher: Path, clip: str) -> Row:
    """The frame of cam0 at each frame of every view, and the end where the view stands.

    ``ball_estimated`` are the frames of the view whose 3D ball was bridged, not measured.
    """
    views = {}
    for row in inputs.rows:
        if row["clip"] != clip:
            continue
        with np.load(teacher / "teacher" / f"{clip}-{row['camera']}.npz") as z:
            frames = z["cam0_frame"].round(4).tolist()
            estimated = np.flatnonzero(z["ball_estimated"]).tolist()
        turned = bool(inputs.read(row)["half_turn"])
        views[row["camera"]] = dict(
            half_turn=turned, cam0_frame=frames, ball_estimated=estimated
        )
    return views


def summary(clips: Mapping[str, Row]) -> Row:
    """What there is, by split."""
    result: dict[str, Counter[str]] = {}
    for clip in clips.values():
        count = result.setdefault(clip["split"], Counter())
        count.update(clips=1, flights=len(clip["flights"]))
        count["known_seconds"] += sum(b - a for a, b in clip["known"]["shot"]) / FPS
        for e in clip["events"]:
            keys = [e["kind"], f"{e['kind']}_{e['confidence']}"]
            if e["kind"] == "shot":
                keys += [
                    e["stroke"],
                    f"hitter_{e['hitter_source']}",
                    f"hand_{e['hand']}",
                ]
            count.update(keys)
    return {split: dict(sorted(count.items())) for split, count in result.items()}


def read(ref: FileRef, inputs_sha256: str) -> dict[str, Row]:
    """The clips of a table that belongs to these inputs."""
    doc = ref.read_json()
    if doc["version"] != VERSION or doc["inputs_sha256"] != inputs_sha256:
        raise ValueError(f"{ref.path}: expected {VERSION} of the same inputs")
    clips: dict[str, Row] = doc["clips"]
    return clips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True, help="adopted version")
    parser.add_argument("--match001", type=Path, required=True, help="ball_events")
    parser.add_argument("--imports", type=Path, required=True, help="match_NNN/*.json")
    parser.add_argument("--looks", type=Path, required=True, help="the kept judgements")
    parser.add_argument("--output", type=Path, required=True, help="a new JSON file")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    lock = FileRef(
        args.teacher / "inputs-lock.json",
        file_sha256(args.teacher / "inputs-lock.json"),
    )
    inputs = AllMatchInputs(args.inputs)
    source = RecordedContacts(inputs, lock, args.match001, args.imports)
    readings = Readings(args.looks)
    records = {r.clip: r for r in source.all()}
    sigma = recorded_sigma(records, readings)
    clips = {}
    for clip, record in records.items():
        native = Native(args.teacher, record.match, clip)
        clips[clip] = of_clip(record, readings, native, sigma) | dict(
            views=clocks(inputs, args.teacher, clip)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = summary(clips)
    save_json(
        dict(
            version=VERSION,
            inputs_sha256=inputs.manifest_sha,
            lock_sha256=lock.sha256,
            pins=source.pins,
            looks_sha256=readings.sha256,
            recorded_sigma=sigma,
            counts=counts,
            clips=clips,
        ),
        args.output,
    )
    for split, count in counts.items():
        print(split, count)
    print("sigma of the records", {m: round(s, 2) for m, s in sigma.items()})
    print(file_sha256(args.output))


if __name__ == "__main__":
    main()
