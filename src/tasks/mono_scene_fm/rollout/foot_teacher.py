"""How each foot stands, and on which points of its sole: ``allmatch-feet-v1``.

A foot is in the air, still, sliding, or its state is unknown. Two things have to agree at a
frame of cam0: the soles of the adopted body, and the same soles moved to where the ankle was
triangulated. Everything else is unknown, with its reason, and is no target of any loss.

Sliding is not trusted so far. Of ten such places in the training videos one was a slide: most
were a foot that swings low, is about to land, or only moves in the estimate. They are unknown
by a reason of their own, so that somebody can go through them.

The body of the adopted version has no shoes, and its feet are some centimetres too high or too
low. So heights are from where the soles of this player stand in this clip: the median of the
lowest point over all frames at which it stays where it is. That is measured once, here.

The adopted version is only read. The values of ``Rules`` are in the file with what they gave.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.rotation_conversions import matrix_to_rotation_6d
from src.utils.io import save_json_atomic

from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Arrays, Row
from ..generate_dataset.players import body_rotations
from ..models.feedback import LimbFK
from ..models.state import Scene
from ..redraw.body import Bodies
from ..redraw.flip import flip_labels, slot_order
from ..selfcorrect.config import Strict
from ..selfcorrect.contacts import RATE, turned
from ..training.data import Example
from .feet import POINTS, MeshPoints, sole_points, vertices

VERSION = "allmatch-feet-v1"
STATES = ("air", "still", "sliding")
AIR, STILL, SLIDING = range(3)
UNKNOWN = -1
SIDES = ("left", "right")
COCO_ANKLES = (15, 16)
# Why a state is unknown, the first one that holds.
REASONS = (
    "no_body",  # here or at a frame beside it
    "no_ankle",  # not triangulated there
    "no_height",  # the soles of this player stand too rarely in this clip
    "disagree",  # the two soles are in different states, or still at different points
    "between",  # neither of them fits a state
    "short",
    "sliding_not_trusted",
)
NO_BODY, NO_ANKLE, NO_HEIGHT, DISAGREE, BETWEEN, SHORT, NOT_TRUSTED = range(7)
Vector: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]
Index: TypeAlias = NDArray[np.int64]


class Rules(Strict):
    """Metres from the height at which the soles stand, and m/s on the court."""

    near: PositiveFloat  # a point touches the floor up to so far from it
    air: PositiveFloat  # a foot is in the air if all of its points are higher
    still: PositiveFloat  # a point that touches and is slower stays where it is
    slide: PositiveFloat  # a foot slides if all of its points touch and are faster
    together: NonNegativeFloat  # and the cosine of each with their mean direction
    sliding_trusted: bool  # else such a foot is unknown
    frames: PositiveInt  # of cam0, that a state lasts
    standing: PositiveInt  # frames behind the height of a player in a clip


# Chosen for #5081 from the training clips.
RULES = Rules(
    near=0.04,
    air=0.08,
    still=0.3,
    slide=0.6,
    together=0.9,
    sliding_trusted=False,
    frames=4,
    standing=30,
)


class Tracks(NamedTuple):
    """Of one clip at all T frames of cam0, for four slots and K points of a sole."""

    soles: Vector  # T,4,2,K,3
    ankles: Vector  # T,4,2,3: of the same body, as the detector of joints has them
    measured: Vector  # T,4,2,3: triangulated
    seen: Mask  # T,4,2
    posed: Mask  # T,4


class Found(NamedTuple):
    states: Index  # T,2
    still: Mask  # T,2,K
    reasons: Index  # T,2: where the state is unknown, else -1


# The states


def speeds(points: Vector) -> Vector:
    """[T,...,2] on the court, from one frame before to one after. Zero at both ends."""
    found = np.zeros((*points.shape[:-1], 2))
    found[1:-1] = (points[2:, ..., :2] - points[:-2, ..., :2]) * RATE / 2
    return found


def beside(known: Mask) -> Mask:
    """And at the frames before and after."""
    found = np.zeros_like(known)
    found[1:-1] = known[2:] & known[1:-1] & known[:-2]
    return found


def standing(soles: Vector, known: Mask, rules: Rules) -> float | None:
    """The height of the lowest point of [T,2,K,3] where it stays where it is."""
    lowest = soles[..., 2].argmin(-1)[..., None]
    speed = np.linalg.norm(speeds(soles), axis=-1)
    use = known & (np.take_along_axis(speed, lowest, -1)[..., 0] <= rules.still)
    if use.sum() < rules.standing:
        return None
    return float(np.median(soles[..., 2].min(-1)[use]))


def classify(soles: Vector, height: float, rules: Rules) -> tuple[Index, Mask]:
    """[T,2], and the points [T,2,K] that are still. Not what lasts too short."""
    above = soles[..., 2] - height
    velocity = speeds(soles)
    speed = np.linalg.norm(velocity, axis=-1)
    touch = np.abs(above) <= rules.near
    still = touch & (speed <= rules.still)
    mean = velocity.mean(-2, keepdims=True)
    along = (velocity * mean).sum(-1)
    along = along >= rules.together * speed * np.linalg.norm(mean, axis=-1)
    states = np.full(soles.shape[:2], UNKNOWN)
    states[(above > rules.air).all(-1)] = AIR
    states[still.any(-1)] = STILL
    states[(touch & along & (speed > rules.slide)).all(-1)] = SLIDING
    return states, still


def runs(values: Sequence[object]) -> Iterable[tuple[int, int]]:
    """First and last index of every stretch of one value."""
    first = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[first]:
            yield first, i - 1
            first = i


def foot_states(
    soles: Vector, moved: Vector, posed: Mask, seen: Mask, rules: Rules
) -> Found:
    """Of one player: two times the soles [T,2,K,3], ``posed`` [T] and ``seen`` [T,2]."""
    frames = len(soles)
    body = np.repeat(beside(posed)[:, None], 2, 1)
    ankle = body & beside(seen)
    states = np.full((frames, 2), UNKNOWN)
    reasons = np.full((frames, 2), NO_HEIGHT)
    still = np.zeros(soles.shape[:3], bool)
    heights = standing(soles, body, rules), standing(moved, ankle, rules)
    if heights[0] is not None and heights[1] is not None:
        one, points = classify(soles, heights[0], rules)
        two, others = classify(moved, heights[1], rules)
        same = (one == two) & (one != UNKNOWN)
        same &= (one != STILL) | (points & others).any(-1)
        states[same] = one[same]
        still = points & others & (states == STILL)[..., None]
        reasons[:] = np.where((one == UNKNOWN) & (two == UNKNOWN), BETWEEN, DISAGREE)
    reasons[~ankle], reasons[~body] = NO_ANKLE, NO_BODY
    states[~ankle] = UNKNOWN
    for side in range(2):
        for first, last in runs(states[:, side].tolist()):
            if last - first + 1 < rules.frames and states[first, side] != UNKNOWN:
                states[first : last + 1, side] = UNKNOWN
                reasons[first : last + 1, side] = SHORT
    if not rules.sliding_trusted:
        reasons[states == SLIDING] = NOT_TRUSTED
        states[states == SLIDING] = UNKNOWN
    still &= (states == STILL)[..., None]
    return Found(states, still, np.where(states == UNKNOWN, reasons, -1))


def moved_soles(tracks: Tracks) -> Vector:
    """The soles as they are turned, under the ankles that were triangulated."""
    found: Vector = tracks.soles + (tracks.measured - tracks.ankles)[..., None, :]
    return found


# A clip


class Teacher:
    """The adopted version at the frames of cam0, with the bodies of its players."""

    def __init__(self, directory: Path, checkpoint_root: Path):
        self.directory = directory.resolve(strict=True)
        self.sha256 = str(file_sha256(self.directory / "manifest.json"))
        manifest = FileRef(self.directory / "manifest.json", self.sha256).read_json()
        self.records: dict[str, Row] = {c["id"]: c for c in manifest["clips"]}
        bodies = Bodies(checkpoint_root)
        paths = bodies.model.smpl_assets
        to_smpl, to_coco = (
            torch.load(path, map_location="cpu", weights_only=True)
            for path in (paths.smplx_to_smpl, paths.smpl_coco17_regressor)
        )
        ankles = to_coco[list(COCO_ANKLES)] @ to_smpl.to_dense()
        ankles = ankles / ankles.sum(1, keepdim=True)
        soles = vertices(sole_points(), ankles.shape[1])
        fk = LimbFK(checkpoint_root)
        self.points = MeshPoints(bodies, fk, torch.cat((soles, ankles)))

    def labels(self, clip: str, match: str) -> tuple[Arrays, Row]:
        """As the teacher of cam0 has them, but at every frame. And which are valid."""
        pin = self.records[clip]["record"]["sha256"]
        record = FileRef(self.directory / "audit" / clip / "record.json", pin)
        native = self.directory / "native" / match / "placed" / f"{clip}.npz"
        digest = record.read_json()["native"]["placed"]["sha256"]
        with np.load(FileRef(native, digest).verify()) as z:
            placed = {name: z[name] for name in z}
        with np.load(self.directory / "teacher" / f"{clip}-cam0.npz") as z:
            taken, people = z["player_slots"], z["player_track_ids"]
        frames = placed["position"].shape[1]
        posed = np.zeros((frames, 4), bool)
        seen, measured = np.zeros((frames, 4, 2), bool), np.zeros((frames, 4, 2, 3))
        labels = dict(
            ball_3d=np.zeros((frames, 3), np.float32),
            player_position=np.zeros((frames, 4, 3), np.float32),
            root_6d=np.zeros((frames, 4, 6), np.float32),
            body_6d=np.zeros((frames, 4, 21, 6), np.float32),
            smpl_betas=np.zeros((4, 10), np.float32),
            scale=np.ones(4, np.float32),
        )
        for slot in np.flatnonzero(taken):
            i = people[slot]
            kept = ~placed["off_hips"][i]
            posed[:, slot] = placed["valid"][i] & kept
            turned_body = body_rotations(
                placed["yaw"][i],
                placed["global_orient"][i],
                placed["body_pose"][i],
                posed[:, slot],
                np.eye(3, dtype=np.float32),
            )
            six = matrix_to_rotation_6d(torch.from_numpy(turned_body)).numpy()
            labels["player_position"][:, slot] = placed["position"][i]
            labels["root_6d"][:, slot], labels["body_6d"][:, slot] = (
                six[:, 0],
                six[:, 1:],
            )
            labels["smpl_betas"][slot] = placed["betas"][i]
            labels["scale"][slot] = placed["scale"][i]
            measured[:, slot] = placed["joints"][i][:, COCO_ANKLES]
            seen[:, slot] = placed["joint_valid"][i][:, COCO_ANKLES] & kept[:, None]
        return labels, dict(posed=posed, seen=seen, measured=measured)

    def mesh(self, labels: Arrays) -> tuple[Vector, Vector]:
        """The soles [T,4,2,K,3] and the ankles [T,4,2,3]."""
        with torch.no_grad():
            found = self.points(Scene.from_arrays(labels)).double().numpy()
        soles, ankles = found[:, :, :-2], found[:, :, -2:]
        return soles.reshape(*soles.shape[:2], 2, len(POINTS), 3), ankles

    def read(self, clip: str, match: str) -> tuple[Tracks, Vector]:
        """And the soles of the mirrored body. The model is not quite symmetric: these
        are up to 3 cm elsewhere, see ``redraw.flip``."""
        labels, rest = self.labels(clip, match)
        tracks = Tracks(
            *self.mesh(labels), rest["measured"], rest["seen"], rest["posed"]
        )
        # As singles, so that every player keeps the slot.
        return tracks, self.mesh(flip_labels(labels, 1))[0]


def described(found: Found) -> list[list[str]]:
    """By side, every stretch of frames that are alike, as ``first-last state points``."""
    names, result = list(POINTS), []
    for side in range(2):
        marks = []
        for state, reason, still in zip(
            found.states[:, side],
            found.reasons[:, side],
            found.still[:, side],
            strict=True,
        ):
            points = " ".join(name for name, on in zip(names, still, strict=True) if on)
            known = f"{STATES[state]} {points}".strip()
            marks.append(f"unknown {REASONS[reason]}" if state == UNKNOWN else known)
        result.append([f"{a}-{b} {marks[a]}" for a, b in runs(marks)])
    return result


def of_clip(tracks: Tracks, mirrored: Vector, rules: Rules) -> Row:
    """``floor`` and ``floor_mirrored`` are by slot of cam0, null where unknown."""
    moved, players = moved_soles(tracks), {}
    floor: dict[str, list[float | None]] = dict(floor=[], floor_mirrored=[])
    for slot in range(4):
        posed = tracks.posed[:, slot]
        body = np.repeat(beside(posed)[:, None], 2, 1)
        for name, soles in (("floor", tracks.soles), ("floor_mirrored", mirrored)):
            height = standing(soles[:, slot], body, rules)
            floor[name].append(None if height is None else round(height, 4))
        if posed.any():
            found = foot_states(
                tracks.soles[:, slot],
                moved[:, slot],
                posed,
                tracks.seen[:, slot],
                rules,
            )
            players[str(slot)] = dict(zip(SIDES, described(found), strict=True))
    return dict(frames=len(moved), **floor, players=players)


def parsed(text: str) -> tuple[int, int, int, list[int]]:
    """First frame, last frame, state, and the points that are still."""
    frames, state, *rest = text.split()
    first, last = map(int, frames.split("-"))
    if state == "unknown":
        if rest not in [[reason] for reason in REASONS]:
            raise ValueError(f"Unknown reason: {text}")
        return first, last, UNKNOWN, []
    points = [list(POINTS).index(name) for name in rest]
    if (state == "still") != bool(points):
        raise ValueError(f"Expected points of a foot that is still: {text}")
    return first, last, STATES.index(state), points


def by_frame(clip: Row) -> tuple[Index, Mask]:
    """States [T,4,2] and still points [T,4,2,K] at all frames of cam0."""
    frames = clip["frames"]
    states = np.full((frames, 4, 2), UNKNOWN)
    still = np.zeros((frames, 4, 2, len(POINTS)), bool)
    for slot, feet in clip["players"].items():
        for side, name in enumerate(SIDES):
            after = 0
            for first, last, state, points in map(parsed, feet[name]):
                if first != after or last < first:
                    raise ValueError(f"Frames of slot {slot} {name} are missing")
                states[first : last + 1, int(slot), side] = state
                still[first : last + 1, int(slot), side, points] = True
                after = last + 1
            if after != frames:
                raise ValueError(f"Frames of slot {slot} {name} are missing")
    return states, still


# For the training


class Feet(NamedTuple):
    """As one view sees them, at its own F frames."""

    states: Index  # F,4,2
    still: Mask  # F-1,4,2,K: the points that stay there from one frame to the next
    floor: Vector  # 4: the height at which the soles stand, or NaN


def as_seen(
    clip: Row,
    cam0_frame: Vector,
    *,
    half_turn: bool,
    flipped: bool,
    players_per_side: int,
) -> Feet:
    """Between two frames of cam0 both of them have to be alike."""
    states, still = by_frame(clip)
    before = np.floor(cam0_frame + 1e-4).astype(np.int64)
    after = np.ceil(cam0_frame - 1e-4).astype(np.int64)
    # Another camera may start before cam0, and end after it.
    within = (before >= 0) & (after < len(states))
    before, after = (x.clip(0, len(states) - 1) for x in (before, after))
    alike = (states[before] == states[after]) & within[:, None, None]
    seen = np.where(alike, states[before], UNKNOWN)
    # How often each point is not still, up to every frame.
    off = np.concatenate((np.zeros((1, *still.shape[1:]), int), (~still).cumsum(0)))
    stays = off[after[1:] + 1] == off[before[:-1]]
    stays &= (within[1:] & within[:-1])[:, None, None, None]
    name = "floor_mirrored" if flipped else "floor"
    floor = np.array([np.nan if h is None else h for h in clip[name]], np.float64)
    order = np.arange(4)
    if half_turn:
        # In singles the far player is in slot 2, and slots 1 and 3 are empty.
        order = np.array([turned(i, players_per_side) % 4 for i in range(4)])
    if flipped:
        order = order[list(slot_order(players_per_side))]
    sides = [1, 0] if flipped else [0, 1]
    return Feet(seen[:, order][:, :, sides], stays[:, order][:, :, sides], floor[order])


class FootTable:
    def __init__(self, path: Path, digest: str, inputs_sha256: str):
        doc = FileRef(path, digest).read_json()
        if (
            doc["version"] != VERSION
            or doc["inputs_sha256"] != inputs_sha256
            or doc["points"] != {name: list(pair) for name, pair in POINTS.items()}
        ):
            raise ValueError(
                f"{path}: expected {VERSION} of the same inputs and points"
            )
        self.sha256, self.clips = digest, doc["clips"]

    def require(self, rows: Iterable[Row]) -> None:
        if missing := sorted({row["clip"] for row in rows} - self.clips.keys()):
            raise ValueError(f"The table of the feet lacks {', '.join(missing)}")

    def of(self, example: Example) -> Feet:
        row = example.row
        return as_seen(
            self.clips[row["clip"]],
            np.asarray(example.teacher["cam0_frame"], np.float64),
            half_turn=bool(example.table["half_turn"]),
            flipped=bool(row.get("flipped")),
            players_per_side=row["players_per_side"],
        )


# The file


def summary(clips: Mapping[str, Row]) -> Row:
    """By split: clips, players without a height, and frames of a foot in each state."""
    result: dict[str, Counter[str]] = {}
    for clip in clips.values():
        count = result.setdefault(clip["split"], Counter())
        count["clips"] += 1
        for slot, feet in clip["players"].items():
            count["players"] += 1
            count["players_without_height"] += clip["floor"][int(slot)] is None
            for text in (text for name in SIDES for text in feet[name]):
                first, last, state, _ = parsed(text)
                name = "_".join(text.split()[1:]) if state == UNKNOWN else STATES[state]
                count[name] += last - first + 1
    return {split: dict(sorted(count.items())) for split, count in result.items()}


def build(teacher: Teacher, rows: Iterable[Row], rules: Rules) -> dict[str, Row]:
    found: dict[str, Row] = {}
    for row in rows:
        clip, match = row["clip"], row["match"]
        if clip not in found:
            found[clip] = dict(
                match=match,
                split=row["split"],
                **of_clip(*teacher.read(clip, match), rules),
            )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True, help="adopted version")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--rules", type=Path, help="a JSON file, not those of #5081")
    parser.add_argument("--output", type=Path, required=True, help="a new JSON file")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rules = RULES
    if args.rules is not None:
        rules = Rules.model_validate_json(args.rules.read_bytes())
    inputs, teacher = (
        AllMatchInputs(args.inputs),
        Teacher(args.teacher, args.checkpoints),
    )
    clips = build(teacher, inputs.rows, rules)
    document: dict[str, Any] = dict(
        version=VERSION,
        inputs_sha256=inputs.manifest_sha,
        teacher_sha256=teacher.sha256,
        points={name: list(pair) for name, pair in POINTS.items()},
        rules=rules.model_dump(),
        counts=summary(clips),
        clips=clips,
    )
    save_json_atomic(document, args.output)
    for split, count in document["counts"].items():
        print(split, count)
    print(file_sha256(args.output))


if __name__ == "__main__":
    main()
