"""Small on-disk V4 inputs for the audit and PostgreSQL ingest tests."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.human_annotation.storage import load_annotation
from src.tennis_scene.match_layout import MatchLayout
from src.utils.configuration import PathResolver, RuntimePathRoots

CLASSES = ("shot", "bounce", "net", "unknown")
STATUSES = ("certain", "probable", "uncertain")
SUBTYPES = (
    "serve_overhead",
    "serve_underhand",
    "groundstroke_forehand",
    "groundstroke_backhand",
    "volley_forehand",
    "volley_backhand",
    "volley_center",
    "smash",
    "service_let",
    "net_in",
    "net_fault",
    "bounce",
    "unknown",
)


@dataclass(frozen=True)
class IngestFixture:
    root: Path
    match_directory: Path
    data_root: Path

    @property
    def manifest_sha256(self) -> str:
        return digest(self.root / "manifest.json")

    def cli_args(self, *, alternate: bool = True) -> list[str]:
        if self.root == self.match_directory:
            paths = ["--match-directory", str(self.root)]
            if alternate:
                paths.extend(("--manifest-sha256", self.manifest_sha256))
            return paths
        paths = [
            "--release-root",
            str(self.root),
            "--match-directory",
            str(self.match_directory),
            "--data-root",
            str(self.data_root),
        ]
        if alternate:
            paths.extend(("--manifest-sha256", self.manifest_sha256))
        return paths

    @property
    def layout(self) -> MatchLayout:
        return MatchLayout(self.match_directory)

    @property
    def annotation_sha256(self) -> str:
        _, digest = load_annotation(self.layout)
        return str(digest)

    def resolver(self) -> PathResolver:
        return PathResolver(RuntimePathRoots(*(self.data_root,) * 7))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_fixture_annotation(path: Path) -> dict[str, Any]:
    layout = MatchLayout(path)
    match = json.loads(layout.match_json.read_bytes())
    offsets = json.loads(layout.sync_json.read_bytes())["offsets_sec"]
    scores = json.loads(layout.score_json.read_bytes())["scores"]
    clips = json.loads(layout.clips_json.read_bytes())["clips"]
    return {
        "match": {key: match[key] for key in ("sides", "first_server", "rules")},
        "sources": [{**source, "offset_sec": offsets[source["camera_id"]]} for source in match["cameras"]],
        "clips": [
            {**{key: value for key, value in clip.items() if key != "clip_key"}, "score": scores.get(clip["clip_key"])}
            for clip in clips
        ],
    }


def write_fixture_annotation(path: Path, project: dict[str, Any]) -> None:
    layout = MatchLayout(path)
    header = {"schema_version": 1, "created_by": "human"}
    write_json(layout.match_json, {
        **header, "match_id": layout.match_id, **project["match"],
        "cameras": [{"camera_id": source["camera_id"], "path": source["path"]} for source in project["sources"]],
    })
    write_json(layout.sync_json, {**header, "offsets_sec": {source["camera_id"]: source["offset_sec"] for source in project["sources"]}})
    write_json(layout.clips_json, {
        **header, "clips": [
            {"clip_key": row["name"], "name": row["name"], "start_sec": row["start_sec"], "end_sec": row["end_sec"]}
            for row in project["clips"]
        ],
    })
    write_json(layout.score_json, {
        **header, "scores": {row["name"]: row["score"] for row in project["clips"] if row["score"] is not None},
    })


def write_sums(root: Path) -> None:
    files = sorted(
        path for path in root.rglob("*") if path.is_file() and path.name != "SHA256SUMS"
    )
    (root / "SHA256SUMS").write_text(
        "".join(
            f"{digest(path)}  {path.relative_to(root).as_posix()}\n" for path in files
        ),
        encoding="utf-8",
    )


def _ref(path: Path, root: Path) -> dict[str, str]:
    return {"path": path.relative_to(root).as_posix(), "sha256": digest(path)}


def _event(
    source: str,
    frame: int,
    subtype: str,
    *,
    hint: str | None = None,
    status: str = "certain",
    in_point: bool = True,
) -> dict[str, Any]:
    kind = (
        "shot"
        if subtype in SUBTYPES[:8]
        else "bounce"
        if subtype == "bounce"
        else "net"
    )
    return {
        "id": f"edited-{source}",
        "source_event_id": source,
        "kind": kind,
        "subtype": subtype,
        "status": status,
        "frame": frame,
        "frame_uncertainty": 2,
        "old_kind": kind,
        "old_subtype": "serve" if "serve_" in subtype else None,
        "old_in_point": in_point,
        "player_hint": hint,
    }


def _event_counts(
    events: list[dict[str, Any]], excluded: int, gaps: int
) -> dict[str, Any]:
    counts: dict[str, Any] = {
        "events": len(events),
        "excluded_events": excluded,
        "unlabelable_frames": gaps,
    }
    for axis, keys in (("kind", CLASSES), ("status", STATUSES), ("subtype", SUBTYPES)):
        counter = Counter(event[axis] for event in events)
        counts[f"by_{axis}"] = {key: counter[key] for key in keys}
    return counts


def _create_clip(
    root: Path,
    name: str,
    start: float,
    events: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
    *,
    end: float | None = None,
    num_frames: int = 36,
) -> dict[str, Any]:
    clip_id = f"video_000/{name}"
    directory = root / "videos/video_000/clips" / name
    scene_dir = directory / "scene"
    export_dir = scene_dir / "exports/adopted"
    component_path = (
        scene_dir / "components/event_detection/adopted/event_detection.json"
    )
    media = directory / "media/cam0.mp4"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"fixture clip bytes")
    timebase = {"fps": 30.0, "num_frames": num_frames, "width": 30, "height": 20}
    if end is None:
        end = start + num_frames / 30
    camera = {
        "camera_id": "cam0",
        "num_frames": num_frames,
        "fps": 30.0,
        **_ref(media, root),
    }
    clip_path = directory / "clip.json"
    write_json(
        clip_path,
        {
            **timebase,
            "version": 2,
            "dataset_id": "meiji_4cam",
            "clip_id": clip_id,
            "video_id": "video_000",
            "clip_name": name,
            "global_start_sec": start,
            "global_end_sec": end,
            "camera_ids": ["cam0"],
            "video_paths": ["media/cam0.mp4"],
            "cameras": [
                {
                    "camera_id": "cam0",
                    "video": "media/cam0.mp4",
                    "source_path": "/capture/tennis_multiview/raw/meiji_4cam/video_000/cam0.mp4",
                    "offset_sec": 1.25,
                    "source_fps": 30.0,
                    "source_frame_start": round((start + 1.25) * 30),
                    "source_frame_end": round(
                        (start + (num_frames - 1) / 30 + 1.25) * 30
                    ),
                    "letterbox": None,
                }
            ],
            "sync_source": "human_annotation",
            "exported_at": "2026-01-01T00:00:00+00:00",
        },
    )
    provenance = {
        "annotation_sha256": "a" * 64,
        "source_v1_annotation_sha256": "b" * 64,
        "code_commit": "0" * 40,
        "labeler": "reviewer",
        "labeler_original": "Reviewer",
    }
    court_side = {"near": -1, "far": 1, "camera_id": "cam0", "camera_center_y_m": -18}
    metadata = {
        "dataset_clip_id": clip_id,
        "camera_ids": ["cam0"],
        "scene_schema_version": 4,
        "players_per_side": 2,
        "ball_events": {
            "version": 2,
            "source": "annotation",
            "classes": list(CLASSES),
            "subtypes": list(SUBTYPES),
            "statuses": list(STATUSES),
            "provenance": provenance,
        },
    }
    metadata_path = export_dir / "scene.metadata.json"
    write_json(metadata_path, metadata)
    npz_path = export_dir / "scene.npz"
    coverage: NDArray[np.bool_] = np.ones(num_frames, dtype=np.bool_)
    for interval in gaps:
        coverage[interval["start"] : interval["end"] + 1] = False
    arrays = {
        "ball_event_frame": np.array(
            [event["frame"] for event in events], dtype=np.int32
        ),
        "ball_event_kind": np.array(
            [CLASSES.index(event["kind"]) for event in events], dtype=np.uint8
        ),
        "ball_event_subtype": np.array(
            [SUBTYPES.index(event["subtype"]) for event in events], dtype=np.uint8
        ),
        "ball_event_status": np.array(
            [STATUSES.index(event["status"]) for event in events], dtype=np.uint8
        ),
        "ball_event_frame_uncertainty": np.array(
            [event["frame_uncertainty"] for event in events], dtype=np.uint8
        ),
        "ball_event_side": np.array(
            [court_side.get(event["player_hint"], 0) for event in events], dtype=np.int8
        ),
        "ball_event_coverage": coverage,
        "ball_3d": np.tile(
            np.array([0.0, -6.0, 0.25], dtype=np.float32), (num_frames, 1)
        ),
        "ball_3d_valid": np.ones(num_frames, dtype=np.bool_),
    }
    np.savez(
        npz_path,
        fps=timebase["fps"],
        num_frames=timebase["num_frames"],
        width=timebase["width"],
        height=timebase["height"],
        player_position=np.zeros((4, num_frames, 3), dtype=np.float32),
        **arrays,
    )
    component_path.parent.mkdir(parents=True)
    descriptors, references = {}, {}
    for index, (key, array) in enumerate(arrays.items()):
        member = component_path.parent / f"array_{index:04d}.npy"
        np.save(member, array, allow_pickle=False)
        descriptors[member.name] = {
            "sha256": digest(member),
            "shape": list(array.shape),
            "dtype": array.dtype.name,
        }
        references[key] = {"array": member.name}
    source_sha = "c" * 64
    write_json(
        component_path,
        {
            "schema": "component_artifact_v1",
            "node": "event_detection",
            "status": "complete",
            "output_schema": "scene_result",
            "output_version": 4,
            "artifact_id": "d" * 64,
            "execution_key": "e" * 64,
            "source_sha256": source_sha,
            "arrays": descriptors,
            "payload": {
                **timebase,
                **references,
                "metadata": metadata,
                "event_evidence": {
                    "events": list(reversed(events)),
                    "excluded_events": excluded,
                    "unlabelable": gaps,
                    "player_hint_reference": court_side,
                },
            },
        },
    )
    component_ref = {
        **_ref(component_path, scene_dir),
        "artifact_id": "d" * 64,
        "execution_key": "e" * 64,
        "schema": "scene_result",
        "version": 4,
    }
    index_path = scene_dir / "scene.json"
    write_json(
        index_path,
        {
            "schema": "tennis_scene_index",
            "schema_version": 1,
            "revision": 4,
            "source_sha256": source_sha,
            "source": {"clip_id": clip_id, "videos": [camera]},
            "exports": {
                "scene": {
                    "files": {
                        "metadata": _ref(metadata_path, scene_dir),
                        "scene": _ref(npz_path, scene_dir),
                    },
                    "inputs": {"event_detection": component_ref},
                }
            },
            "artifacts": {"event_detection": component_ref},
        },
    )
    return {
        "clip_id": clip_id,
        "fps": 30.0,
        "frames": num_frames,
        "ball": {"valid_3d_frames": num_frames},
        "clip_json": _ref(clip_path, root),
        "scene": {**_ref(index_path, root), "source_sha256": source_sha, "revision": 4},
        "cameras": [camera],
        "exports": {
            "scene/metadata": _ref(metadata_path, root),
            "scene/scene": _ref(npz_path, root),
        },
        "ball_events": {
            **_event_counts(events, len(excluded), int((~coverage).sum())),
            **provenance,
            "component": component_ref,
            "annotation_file": f"{name}_ball_events.json",
            "court_side": court_side,
        },
    }


def make_ingest_fixture(
    data_root: Path,
    *,
    duplicate: Literal["shared_serve", "after_serve", "ambiguous", "split_serves"]
    | None = None,
    duplicate_split: str = "train",
    full_match: bool = False,
    clip_002_coverage: bool = False,
    native: bool = False,
) -> IngestFixture:
    root = data_root / "frozen"
    times = [10.0, 20.0, 30.0]
    names = ["clip_009", "clip_012", "clip_030"]
    point_events = [
        [
            _event("e001", 4, "serve_overhead", hint="near"),
            _event("e002", 6, "service_let"),
            _event("e003", 7, "bounce", in_point=False),
            _event("e004", 15, "serve_overhead", hint="near"),
            _event("e005", 18, "bounce"),
            _event("e006", 21, "groundstroke_forehand", hint="far"),
            _event("e007", 26, "net_fault"),
        ],
        [
            _event("e090", 4, "serve_underhand", hint="far"),
            _event("e091", 10, "bounce"),
            _event("e095", 18, "groundstroke_backhand", hint="near"),
            _event("e096", 23, "bounce", status="probable"),
        ],
        [
            _event("e201", 3, "serve_underhand", hint="near"),
            _event("e202", 5, "service_let"),
            _event("e203", 8, "bounce"),
            _event("e204", 11, "serve_underhand", hint="near"),
            _event("e205", 13, "net_fault"),
            _event("e206", 20, "serve_underhand", hint="near"),
            _event("e207", 23, "net_fault"),
        ],
    ]
    excluded = [
        [
            {
                "id": "e008",
                "source_event_id": "e008",
                "frame": 28,
                "old_kind": "bounce",
                "old_subtype": None,
                "old_in_point": True,
                "reason": "bounce after terminal net",
            }
        ],
        [],
        [],
    ]
    unlabelable: list[list[dict[str, Any]]] = [
        [{"start": 33, "end": 34, "reason": "occlusion after terminal contact"}],
        [],
        [],
    ]
    if clip_002_coverage:
        names[0] = "clip_002"
        times[1:] = [80.0, 90.0]
        unlabelable[0] = [
            {"start": 1512, "end": 1515, "reason": "ball lost at the clip tail"}
        ]
    before_points, winners = [[0, 0], [1, 0], [1, 1]], ["A", "B", "B"]
    servers = ["A", "A", "A"]
    if duplicate is not None:
        trim = 1 if duplicate == "shared_serve" else 17
        if duplicate == "split_serves":
            trim = 18
            point_events[0] = [
                _event("e5", 5, "serve_overhead", hint="near"),
                _event("e8", 8, "net_fault"),
                _event("e20", 20, "serve_overhead", hint="near"),
            ]
            excluded[0] = []
            unlabelable[0] = []
        names.append("clip_010")
        times.append(10.0 + trim / 30)
        point_events.append(
            [
                {
                    **row,
                    "frame": row["frame"] - trim,
                    "status": "probable" if duplicate == "ambiguous" else row["status"],
                }
                for row in point_events[0]
                if row["frame"] >= trim
            ]
        )
        if duplicate == "split_serves":
            point_events[-1] = [
                _event("e2", 2, "serve_overhead", hint="near"),
                _event("e4", 4, "bounce"),
                _event("e7", 7, "groundstroke_backhand", hint="far"),
            ]
        excluded.append([])
        unlabelable.append([])
        before_points.append([0, 0])
        winners.append("A")
        servers.append("A")
    if full_match:
        for i in range(3, 8):
            names.append(f"clip_{30 + i:03d}")
            times.append(10.0 * (i + 1))
            point_events.append([])
            excluded.append([])
            unlabelable.append([])
        before_points = [[i % 4, 0] for i in range(8)]
        winners = ["A"] * 8
        servers = ["A"] * 4 + ["B"] * 4
    clips, project_clips = [], []
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for i, (name, start, events, omitted, gaps) in enumerate(
        zip(names, times, point_events, excluded, unlabelable, strict=True)
    ):
        frames = 1516 if clip_002_coverage and i == 0 else 36
        clips.append(
            _create_clip(root, name, start, events, omitted, gaps, num_frames=frames)
        )
        split = (
            duplicate_split if name == "clip_010" else ("train", "val", "test")[i % 3]
        )
        splits[split].append(f"video_000/{name}")
        project_clips.append(
            {
                "name": name,
                "start_sec": start,
                "end_sec": start + frames / 30,
                "score": {
                    "status": "confirmed",
                    "before_source": "anchor" if i == 0 else "chain",
                    "server": servers[i],
                    "server_source": "auto",
                    "winner": winners[i],
                    "before": {
                        "games": [i // 4 if full_match else 0, 0],
                        "points": before_points[i],
                    },
                    "note": "free text about an out ball" if i == 1 else "",
                },
            }
        )
    write_json(
        root / "manifest.json",
        {
            "schema": "tennis_multiview_benchmark_v1",
            "benchmark_id": "meiji_4cam/multiview-v4",
            "scene_schema_version": 4,
            "clips": clips,
            "totals": {"clips": len(clips)},
            "splits": {
                key: {"clip_ids": value, "clips": len(value)}
                for key, value in splits.items()
            },
            "ball_events": _event_counts(
                [event for events in point_events for event in events],
                sum(map(len, excluded)),
                sum(
                    interval["end"] - interval["start"] + 1
                    for gaps in unlabelable
                    for interval in gaps
                ),
            ),
        },
    )
    write_sums(root)
    match_root = MatchLayout.under(data_root, "match_001").root
    write_fixture_annotation(match_root, {
        "match": {
            "sides": {"A": "Side A", "B": "Side B"},
            "first_server": "A",
            "rules": {"type": "soft_tennis", "match_games": 3},
        },
        "sources": [{"path": "raw/cam0.mp4", "camera_id": "cam0", "offset_sec": 1.25}],
        "clips": list(reversed(project_clips)),
    })
    if native:
        from src.tennis_scene.match_manifest import generate_match_manifest
        from tests.support.tennis_scene.match_scene_fixture import place_scene

        layout = MatchLayout(match_root)
        for clip in clips:
            place_scene(root, layout, clip)
        write_json(layout.evaluation_splits_json, {
            "schema_version": 1, "match_id": layout.match_id,
            "splits": {key: [item.split("/")[1] for item in value] for key, value in splits.items()},
        })
        generate_match_manifest(match_root)
        return IngestFixture(match_root, match_root, data_root)
    return IngestFixture(root, match_root, data_root)
