"""採点に使う正解。既存の注釈に、目視で補った分だけを足す。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from geometry import BALL_DIAMETER_M, CLIPS, ball_rows, cameras_of
from player_gaps import player_boxes

from src.utils.geometry.triangulation import triangulate_multiview

ANNOTATIONS = Path(__file__).parent / "annotations"
DATASET = "archive/tennis-recordings/processed/meiji_3cam/dataset"
SIDE_GAP = 10  # 1 視点だけの球は、前後このコマ数以内で分かった位置から側を決める
OVERLAP = 0.10  # 選手の枠の面積のうち、ほかの人の枠と重なる割合
# 頭と胴が画面の外にあり、手足だけが映る区間（目視）。採点しない。
# 名前のない枠のうち、人ではなくベンチと選手をまとめて囲んだもの（目視）。ほかの名前のない枠は、選手の後ろに立つ人。
NOT_A_PERSON = {("video_002/clip_013", 1): range(74, 77)}
# 選手の後ろに立つ人の枠が、2 人をまとめて囲んだ検出になっている区間（両端のコマは本人だけの枠）。
# 後ろの人は動いていないので、両端の枠から補間する（目視で確認）。
MERGED = {("video_001/clip_001", 1): (1028, 1067)}
VISIBLE = 0.50  # 3D から作った枠のうち、画面の中にある面積の割合。これより小さいコマは採点しない
LIMBS_ONLY = {("video_000/clip_007", 2, "B"): (176, 213), ("video_001/clip_001", 2, "B"): (168, 319)}


@dataclass(frozen=True)
class BallVideo:
    """1 本の映像の球。state: visible / out_of_frame / excluded。side: near / far / unknown。

    out_of_frame は、ほかの視点と前後の軌跡から求めた球の位置が画面の外にあるコマ。
    """

    state: np.ndarray
    xy: np.ndarray
    side: np.ndarray
    diameter_px: np.ndarray
    original: np.ndarray


def ball_labels(mirror: Path) -> dict[str, BallVideo]:
    supplement = json.loads((ANNOTATIONS / "ball_supplement.json").read_text())
    result = {}
    for clip, count in CLIPS.items():
        cameras = cameras_of(mirror, clip)
        uv = np.full((count, 3, 2), np.nan)
        state = np.full((count, 3), "excluded", dtype=object)
        original = np.zeros((count, 3), bool)
        for camera in range(3):
            for row in ball_rows(mirror, clip, camera):
                if row["point"]["kind"] == "observed":
                    uv[row["frame_index"], camera] = row["point"]["xy_native"]
                    state[row["frame_index"], camera] = "visible"
                    original[row["frame_index"], camera] = True
        for row in supplement:
            if row["clip"] != clip:
                continue
            frame, camera = row["frame"], int(row["camera"][3])
            if original[frame, camera]:
                raise ValueError(f"{clip} cam{camera} frame {frame}: supplement would replace a label")
            if row["decision"] == "visible":
                uv[frame, camera], state[frame, camera] = row["xy"], "visible"
            elif row["decision"] == "out_of_frame":
                state[frame, camera] = "out_of_frame"
        seen = np.isfinite(uv[..., 0])
        solved = triangulate_multiview(
            np.nan_to_num(uv), seen.astype(float), np.stack([camera.matrix for camera in cameras])
        )
        points = np.where(solved.valid[:, None], solved.points, np.nan)
        frames, known = np.arange(count), np.flatnonzero(np.isfinite(points[:, 0]))
        distance = np.abs(frames[:, None] - known[None]).min(1)
        filled = np.stack([np.interp(frames, known, points[known, axis]) for axis in range(3)], 1)
        filled[distance > SIDE_GAP] = np.nan
        for index, camera in enumerate(cameras):
            depth = (filled @ camera.rotation.T + camera.translation)[:, 2]
            same = np.sign(filled[:, 1]) == np.sign(camera.center[1])
            side = np.where(np.isfinite(filled[:, 1]), np.where(same, "near", "far"), "unknown")
            key = f"{clip.replace('/', '+')}+cam{index}"
            result[key] = BallVideo(
                state[:, index],
                uv[:, index],
                side,
                np.where(depth > 0, camera.intrinsic[0, 0] * BALL_DIAMETER_M / depth, np.nan),
                original[:, index],
            )
    return result


@dataclass(frozen=True)
class PlayerBox:
    key: str
    frame: int
    person: str
    box: np.ndarray
    side: str
    overlap: float
    original: bool
    limbs_only: bool
    """original は、既存の注釈の枠（3D から作った枠では、姿勢をそのコマで測定したもの）。limbs_only は採点しない枠。"""


def intersection(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    low, high = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:], others[:, 2:])
    return np.clip(high - low, 0, None).prod(1)


def player_labels(mirror: Path) -> tuple[list[PlayerBox], dict[tuple[str, int], np.ndarray]]:
    """選手の枠と、同じコマの選手以外の人の枠（名前のない人も含む）。"""
    dataset = mirror / DATASET
    supplement = json.loads((ANNOTATIONS / "player_supplement.json").read_text())
    players: list[PlayerBox] = []
    bystanders: dict[tuple[str, int], np.ndarray] = {}
    for clip in CLIPS:
        cameras = cameras_of(mirror, clip)
        video, name = clip.split("/")
        record = json.loads((dataset / "videos" / video / "clips" / name / "annotations/player_association/labels.json").read_text())
        roles = {person["person_id"]: person["role"] for person in record["people"]}
        for index, camera in enumerate(cameras):
            key = f"{clip.replace('/', '+')}+cam{index}"
            boxes = {person: dict(found) for person, found in player_boxes(dataset, clip, f"cam{index}").items()}
            added = {
                (row["person"], row["frame"]): np.array(row["box_xyxy"])
                for row in supplement
                if row["clip"] == clip and row["camera"] == f"cam{index}" and row["box_xyxy"] is not None
            }
            for (person, frame), box in added.items():
                if frame in boxes[person]:
                    raise ValueError(f"{key} frame {frame}: supplement would replace a box")
                boxes[person][frame] = box
            others: dict[int, dict[str, np.ndarray]] = {}
            labels = record["cameras"][f"cam{index}"]
            for frame, person, box in zip(labels["frames"], labels["person"], labels["boxes_xyxy"], strict=True):
                if person is None:
                    if frame in NOT_A_PERSON.get((clip, index), ()):
                        continue
                    person = f"unnamed-{sum(name_.startswith('unnamed') for name_ in others.get(frame, {}))}"
                elif roles[person] == "player":
                    continue
                value, previous = np.array(box, float), others.setdefault(frame, {}).get(person)
                if previous is None or np.prod(value[2:] - value[:2]) > np.prod(previous[2:] - previous[:2]):
                    others[frame][person] = value
            if (clip, index) in MERGED:
                first, last = MERGED[clip, index]
                ends = []
                for frame in (first, last):
                    close = [box for name_, box in others[frame].items() if name_ == "X1" or name_.startswith("unnamed")]
                    if len(close) != 1:
                        raise ValueError(f"{key} frame {frame}: expected one box of the person behind the player")
                    ends.append(close[0])
                for frame in range(first + 1, last):
                    share = (frame - first) / (last - first)
                    others[frame] = {name_: box for name_, box in others[frame].items() if not name_.startswith("unnamed")}
                    others[frame]["X1"] = ends[0] + share * (ends[1] - ends[0])
            for frame, found in others.items():
                bystanders[key, frame] = np.stack(list(found.values()))
            for person, found in boxes.items():
                feet = np.array([[(box[0] + box[2]) / 2, box[3]] for box in found.values()])
                ground, valid = camera.backproject_to_plane(feet)
                same = np.sign(ground[valid, 1]) == np.sign(camera.center[1])
                side = "near" if same.mean() > 0.5 else "far"
                limbs = LIMBS_ONLY.get((clip, index, person[-1]), (1, 0))
                for frame, box in found.items():
                    rivals = [rival[frame] for name_, rival in boxes.items() if name_ != person and frame in rival]
                    rivals += list(others.get(frame, {}).values())
                    area = float(np.prod(box[2:] - box[:2]))
                    shared = float(intersection(box, np.stack(rivals)).max()) / area if rivals else 0.0
                    players.append(PlayerBox(key, frame, person, box, side, shared, (person, frame) not in added,
                                             limbs[0] <= frame <= limbs[1]))  # fmt: skip
    return players, bystanders


def reconstructed_players(folder: Path, players: list[PlayerBox], bystanders: dict[tuple[str, int], np.ndarray]) -> list[PlayerBox]:
    """3D の身体を投影した枠（pseudo_boxes.py）を正解にする。選手の名前と手前・奥だけを既存の注釈から取る。"""
    known: dict[tuple[str, str], list[PlayerBox]] = {}
    for player in players:
        known.setdefault((player.key, player.person), []).append(player)
    result = []
    for key in sorted({player.key for player in players}):
        clip, camera = key.rsplit("+cam", 1)
        with np.load(folder / f"{clip}.npz") as file:
            boxes, full, measured = (file[name][:, int(camera)].astype(float if name != "measured" else bool) for name in ("boxes", "full", "measured"))
        areas = [np.clip(value[..., 2:] - value[..., :2], 0, None).prod(-1) for value in (boxes, full)]
        people = sorted(person for name, person in known if name == key)
        if len(people) != 2:
            raise ValueError(f"{key}: expected two players, found {people}")
        frames = {person: np.array([player.frame for player in known[key, person]]) for person in people}
        middles = {person: np.stack([(player.box[:2] + player.box[2:]) / 2 for player in known[key, person]]) for person in people}
        apart = np.array([[np.median(np.hypot(*((boxes[row, frames[person], :2] + boxes[row, frames[person], 2:]) / 2 - middles[person]).T))
                           for person in people] for row in range(2)])  # fmt: skip
        order = [0, 1] if apart[0, 0] + apart[1, 1] < apart[0, 1] + apart[1, 0] else [1, 0]
        if max(apart[0, order[0]], apart[1, order[1]]) > 20:
            raise ValueError(f"{key}: the 3D players are not the labelled ones: {apart}")
        for row, person in enumerate(people[index] for index in order):
            for frame in range(boxes.shape[1]):
                box, area = boxes[row, frame], areas[0][row, frame]
                if area <= 0:
                    continue
                rivals = np.concatenate([boxes[1 - row, frame][None], bystanders.get((key, frame), np.empty((0, 4)))])
                result.append(PlayerBox(key, frame, person, box, known[key, person][0].side, float(intersection(box, rivals).max() / area),
                                        bool(measured[row, frame]), bool(area < VISIBLE * areas[1][row, frame])))  # fmt: skip
    return result
