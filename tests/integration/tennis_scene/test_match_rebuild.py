"""Rebuild a published match from its saved media, annotations and observations."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from src.tennis_scene.evaluation.match import read_player_identity_reference
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import generate_match_manifest
from src.tennis_scene.match_pipeline import __main__ as command
from src.tennis_scene.match_pipeline import carry_over, reconstruction
from src.tennis_scene.match_pipeline import geometry as geometry_stage
from src.tennis_scene.match_pipeline.gpu_queue import MatchGPUQueue
from src.tennis_scene.multiview_tracking.schema import TrackingConfig
from src.tennis_scene.multiview_tracking.storage import read_tracks
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import AssemblyContext, ComponentIO, InputPort
from src.tennis_scene.pipeline.imports import external_ball_geometry
from src.tennis_scene.pipeline.runtime.execution_plan import ComponentNode
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, write_json_atomic
from tests.integration.tennis_scene import test_match_pipeline as built

SETTINGS: dict[str, Any] = {
    "threshold": 0.3,
    "models": {
        "detector": {
            "architecture": "fixture",
            "assets": {
                "checkpoint": {"path": "ckpt/person.pth", "sha256": "1" * 64},
                "engine_0/engine.plan": {"path": "a.plan", "sha256": "2" * 64},
            },
        }
    },
}


OUTPUTS = {
    "court_calibration": CourtCalibrationOutput,
    "person_detection": PersonDetectionOutput,
    "person_pose_features": PersonPoseFeaturesOutput,
    # The appearance values are not read here. Any stored type will do.
    "person_appearance_features": PersonPoseFeaturesOutput,
}


@dataclass(frozen=True)
class _Declared:
    """A component that only names what it would produce."""

    io: ComponentIO

    def process(self, _inputs):
        pytest.fail("A rebuild must not compute observations")


@dataclass(frozen=True)
class _NoInputs:
    version: int = 1

    def assemble(self, _context, _artifacts):
        pytest.fail("A rebuild must not assemble observation inputs")


def _declare(settings):
    """Stand in for the pipeline definition of the observation stage."""

    def definition(_runtime, source, *, code_identity, video_court, observations_only):
        assert observations_only
        nodes = []

        def add(name, schema, version, inputs, camera, values):
            component = name.split("/")[0]
            io = ComponentIO(
                component,
                dict,
                OUTPUTS[component],
                {port: InputPort("person_detections", 2) for port in inputs},
                schema,
                version,
            )
            context = AssemblyContext(source, camera_id=camera)
            nodes.append(
                ComponentNode(
                    name,
                    _Declared(io),
                    io,
                    _NoInputs(),
                    inputs,
                    context,
                    values,
                    code_identity,
                )
            )

        add("court_calibration", "local_court_calibration", 1, {}, None, {})
        for camera in source.camera_ids:
            detection = f"person_detection/{camera}"
            add(detection, "person_detections", 2, {}, camera, settings)
            for name, schema, version in (
                ("person_pose_features", "person_pose_features", 2),
                ("person_appearance_features", "person_appearance_features", 4),
            ):
                add(
                    f"{name}/{camera}",
                    schema,
                    version,
                    {"detections": detection},
                    camera,
                    {},
                )
        return tuple(nodes)

    return definition


@pytest.fixture
def published(tmp_path, monkeypatch, caplog, capsys):
    """A match built by the full command, with the identities a real run records."""
    camera_fixture = built._camera_fixture

    def with_identities(patch, calls):
        oriented = camera_fixture(patch, calls)
        fake = geometry_stage.observe

        def observe(clips, runtime, court, code):
            result = fake(clips, runtime, court, code)
            for clip in clips:
                store = ClipStore(clip.inputs.scene_dir, json_value(clip.media.source))
                values = {
                    node: store.load(
                        reference, ArtifactCodec(OUTPUTS[node.split("/")[0]])
                    )
                    for node, reference in store.references().items()
                }
                patch.setattr(geometry_stage, "standard_definition", _declare(SETTINGS))
                match = MatchLayout(clip.inputs.clip_dir.parents[1])
                plan = carry_over.observation_plan(match, [clip], runtime, court, code)
                for key in plan.order:
                    node = key[1]
                    source = node.replace("person_appearance", "person_pose")
                    decision, io = plan.decide(key), plan.nodes[key].io
                    plan.references[key] = store.publish(
                        node,
                        values[source],
                        ArtifactCodec(io.output_type),
                        schema=io.output_schema,
                        version=io.version,
                        identity=decision.identity,
                        dependencies=decision.dependencies,
                        provenance={"origin": "component"},
                    )
            return result

        patch.setattr(geometry_stage, "observe", observe)
        return oriented

    monkeypatch.setattr(built, "_camera_fixture", with_identities)
    built.test_match_command_resumes_from_raw_edits_and_creates_inventory(
        tmp_path, monkeypatch, caplog, capsys
    )
    capsys.readouterr()
    caplog.clear()

    # The fixture replaced the loader with one that needs no stores.
    pinned = cast(Any, external_ball_geometry.PinnedBallCourt).load().court
    court = SimpleNamespace(**{**vars(pinned), "check_source": lambda _source: None})
    monkeypatch.setattr(command, "bind_court", lambda _match, cfg, _pins: (court, cfg))

    def build_side(match, clips, runtime, _, code):
        runtime = replace(runtime, court_side=replace(runtime.court_side, min_frames=2))
        return geometry_stage.build_court_side(match, clips, runtime, court, code)

    monkeypatch.setattr(command, "build_court_side", build_side)
    for stage in (
        "annotate_beside",
        "materialize_events",
        "export_media",
        "build_court",
    ):
        monkeypatch.setattr(
            command,
            stage,
            lambda *_, name=stage, **__: pytest.fail(f"{name} ran again"),
        )
    return MatchLayout(tmp_path / "output" / "match_001")


def _review_identities(match: MatchLayout) -> list[str]:
    """Publish a review that names the selected tracks of every clip."""
    registry = ["player_01", "player_02"]
    clips = {}
    for name in match.clip_names():
        root = match.clip_scene_dir(name)
        tracks = read_tracks(root)
        reference = StoreReader(root / "scene.json").references["multiview_tracking"]
        clips[name] = {
            "num_frames": len(tracks.frame_offsets) - 1,
            "tracking_artifact_id": reference["artifact_id"],
            "tracking_sha256": reference["sha256"],
            "per_player": [
                {
                    "local_player_index": index,
                    "player_track_id": track,
                    "global_player_id": registry[index],
                    "frame_intervals": [],
                    "status": "accepted",
                    "purity": "pure",
                    "reason": "fixture",
                }
                for index, track in enumerate(tracks.selection.selected_track_ids)
            ],
        }
    write_json_atomic(
        match.evaluation_player_identity_json,
        {
            "schema_version": 1,
            "match_id": match.match_id,
            "source": "annotation",
            "method": "review",
            "registry_ids": registry,
            "source_annotation_sha256": "3" * 64,
            "visual_review_sha256": "4" * 64,
            "clips": clips,
        },
    )
    write_json_atomic(
        match.evaluation_visual_hitters_json,
        {
            "schema_version": 1,
            "match_id": match.match_id,
            "source_labels_sha256": "5" * 64,
            "labels": [
                {
                    "clip_name": built.CLIP,
                    "source_event_id": "e001",
                    "frame": 0,
                    "subtype": "serve_overhead",
                    "player_id": registry[1],
                    "visibility_status": "confirmed",
                    "audit_note": "fixture",
                    "missing_reason": None,
                }
            ],
        },
    )
    generate_match_manifest(match.root)
    return registry


def _snapshot(root: Path) -> dict[str, tuple[Any, ...]]:
    return {
        path.relative_to(root).as_posix(): (
            path.stat().st_ino,
            path.stat().st_nlink,
            path.stat().st_mtime_ns,
            dual_sha256(path),
        )
        for path in root.rglob("*")
        if path.is_file()
    }


@contextmanager
def _damaged(path: Path) -> Iterator[None]:
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    try:
        yield
    finally:
        path.write_bytes(original)


def _array(source: MatchLayout, node: str) -> Path:
    store = StoreReader(source.clip_scene_dir(built.CLIP) / "scene.json")
    location: Path = (store.root / store.references[node]["path"]).parent
    return location / sorted(store.descriptor(node)["arrays"])[0]


@pytest.mark.system_deps  # The published match is built with the real ffmpeg.
def test_rebuild_carries_saved_inputs_and_stops_on_any_mismatch(
    published, tmp_path, monkeypatch, caplog, capsys
) -> None:
    source = published

    def rebuild(name: str, *options: str) -> tuple[int, str, str]:
        caplog.clear()
        output = tmp_path / name / "match_001"
        status = command.main(
            [
                str(source.root),
                "--output",
                str(output),
                "--players-per-side",
                "1",
                "--rebuild",
                *options,
            ]
        )
        return status, caplog.text, capsys.readouterr().out

    # The same checkout needs no acceptance. Other code needs the exact list.
    registry = _review_identities(source)
    before = _snapshot(source.root)
    # Another tracker setting gives the rebuilt tracks artifacts of their own.
    faster = partial(TrackingConfig, max_speed_mps=9.0)
    monkeypatch.setattr(reconstruction, "TrackingConfig", faster)
    monkeypatch.setattr(command, "source_digests", lambda _: {"fixture": "e" * 64})
    status, log, out = rebuild("rebuilt")
    assert status == 1
    assert "computed with other code or settings" in log
    workspace = tmp_path / "rebuilt" / ".match_001-build"
    report = json.loads((workspace / "observation-differences.json").read_text())
    assert {field for rows in report["differences"].values() for field in rows} == {
        "implementation"
    }
    assert f"--accept-observations {report['digest']}" in log
    assert rebuild("rebuilt", "--accept-observations", "0" * 64)[0] == 1

    tracks = command.candidates_and_tracks
    monkeypatch.setattr(
        command,
        "candidates_and_tracks",
        lambda *_: (_ for _ in ()).throw(RuntimeError("stopped")),
    )
    accept = ("--accept-observations", report["digest"])
    assert rebuild("rebuilt", *accept)[0] == 1
    monkeypatch.setattr(command, "candidates_and_tracks", tracks)
    limits = []
    run_stage = MatchGPUQueue.run

    def limited(queue, stage, payload):
        limits.append(payload["max_working_bytes"])
        return run_stage(queue, stage, payload)

    monkeypatch.setattr(MatchGPUQueue, "run", limited)
    status, log, out = rebuild("rebuilt", *accept)
    assert status == 0, log
    assert "carry_over/observations: reused" in out
    assert "tracked_scenes: running" in out
    assert "manifest: reused" in rebuild("rebuilt", *accept)[2]
    # Every process that assembles a scene keeps to the limit. Longer clips raise it.
    longer = (*accept, "--max-sampled-frames", "3072")
    with monkeypatch.context() as patch:
        # The fixture's own identity accepts only the standard GVHMR engine.
        patch.setattr(command, "match_model_identity", lambda _: {"fixture": 1})
        with patch.context() as small:
            small.setattr(command, "scene_working_bytes", lambda *_, **__: 1000)
            status, log, _ = rebuild("longer", *longer)
            assert status == 1
            assert "exceeding batching.max_working_bytes=1,000" in log
        patch.setattr(reconstruction, "_BODY_VERTEX_BYTES", 1024**3)
        assert rebuild("longer", *longer)[0] == 0
    bodies = 3 * 2  # frames and players
    assert limits == [3 * 1024**3, 1000, 4 * bodies * 1024**3]
    assert _snapshot(source.root) == before

    output = MatchLayout(tmp_path / "rebuilt" / "match_001")
    for name in built.CLIPS:
        for path in (
            source.ball_positions_json(name),
            source.ball_events_json(name),
            source.clip_json(name),
            *(source.clip_video(name, camera) for camera in built.CAMERAS),
        ):
            copied = output.root / source.relative(path)
            assert copied.read_bytes() == path.read_bytes()
            assert not copied.samefile(path)
    assert (
        output.point_outcome_review_json.read_bytes()
        == source.point_outcome_review_json.read_bytes()
    )
    record = json.loads((output.shared_scene_dir / "carry_over.json").read_text())
    assert record["source"]["manifest_sha256"] == dual_sha256(source.manifest_json)
    assert record["observations"] == {
        "accepted": report["digest"],
        "differences": report["differences"],
    }
    assert source.relative(source.ball_events_json(built.CLIP)) in record["files"]
    node = f"person_pose_features/{built.CAMERAS[0]}"
    old, new = (
        StoreReader(match.clip_scene_dir(built.CLIP) / "scene.json")
        for match in (source, output)
    )
    assert old.references[node] == new.references[node]
    # Same observations, annotation and geometry code: the same ball comes out.
    ball = [store.payload("ball_triangulation")[0] for store in (old, new)]
    np.testing.assert_equal(ball[0], ball[1])

    # The reviewed players are attached to the new tracking artifacts.
    reviewed, renamed = (
        read_player_identity_reference(match).clips for match in (source, output)
    )
    for name in built.CLIPS:
        tracking = StoreReader(output.clip_scene_dir(name) / "scene.json").references[
            "multiview_tracking"
        ]
        assert renamed[name].tracking_sha256 == tracking["sha256"]
        assert renamed[name].tracking_sha256 != reviewed[name].tracking_sha256
        players = [row["global_player_id"] for row in renamed[name].per_player]
        assert players == registry
    assert (
        output.evaluation_visual_hitters_json.read_bytes()
        == source.evaluation_visual_hitters_json.read_bytes()
    )
    assert record["identities"]["not_carried"] == []
    assert record["identities"]["statuses"] == {"accepted": 2 * len(built.CLIPS)}

    with pytest.raises(ValueError, match="--rebuild cannot select or add clips"):
        carry_over.CarriedMatch.open(source, {}, built.CLIPS[:2])

    raw = source.raw_video("cam0")
    for number, (path, reason) in enumerate(
        (
            (raw, "Match inputs changed since publication: raw/cam0.mp4"),
            (source.score_json, "Match inputs changed since publication"),
            (source.clip_video(built.CLIP, "cam1"), "cam1.mp4"),
            (source.ball_positions_json(built.CLIP), "ball_positions/clip_000.json"),
            (source.ball_events_json(built.CLIP), "ball_events/clip_000.json"),
            (source.clip_scene_dir(built.CLIP) / "scene.json", "scene.json"),
            (_array(source, node), "checksum"),
            (source.evaluation_player_identity_json, "evaluation/player_identity.json"),
        )
    ):
        with _damaged(path):
            status, log, out = rebuild(f"damaged_{number}", *accept)
        assert status == 1, path
        assert reason in log or path == source.score_json, log
        assert "court_side: running" not in out

    weights = json.loads(json.dumps(SETTINGS))
    weights["models"]["detector"]["assets"]["checkpoint"]["sha256"] = "9" * 64
    monkeypatch.setattr(geometry_stage, "standard_definition", _declare(weights))
    status, log, _ = rebuild("weights", *accept)
    assert status == 1
    assert "person_detection/cam0 used other weights" in log
    threshold = {**SETTINGS, "threshold": 0.5}
    monkeypatch.setattr(geometry_stage, "standard_definition", _declare(threshold))
    status, log, _ = rebuild("threshold", *accept)
    assert status == 1
    report = (
        tmp_path / "threshold" / ".match_001-build" / "observation-differences.json"
    )
    assert json.loads(report.read_text())["differences"]["person_detection"][
        "settings.threshold"
    ] == [{"saved": 0.3, "current": 0.5}]
    monkeypatch.setattr(geometry_stage, "standard_definition", _declare(SETTINGS))

    side = command.build_court_side

    def turned(*args):
        result = side(*args)
        turns = [not turn for turn in result.details["view_half_turns"]]
        return replace(result, details={**result.details, "view_half_turns": turns})

    monkeypatch.setattr(command, "build_court_side", turned)
    status, log, out = rebuild("turned", *accept)
    assert status == 1
    assert "the court orientation changed" in log
    assert "tracking/" not in out


def test_identity_differences_ignore_where_an_equal_file_is_stored() -> None:
    saved: dict[str, Any] = {
        "model": {"path": "ckpt/a.pth", "sha256": "1"},
        "device": None,
        "size": 2,
    }
    current: dict[str, Any] = {"model": {"path": "/x/a.pth", "sha256": "1"}, "size": 3}
    assert carry_over.identity_differences(saved, current) == {
        "device": {"saved": None},
        "size": {"saved": 2, "current": 3},
    }
    current["model"]["sha256"] = "2"
    assert "model.sha256" in carry_over.identity_differences(saved, current)


@pytest.mark.parametrize("proof", ["scene", "other_positions", "other_media"])
def test_positions_without_media_hashes_need_the_published_scene(
    tmp_path, monkeypatch, proof
) -> None:
    source, output = (MatchLayout(tmp_path / side / "match_001") for side in "ab")
    path = source.ball_positions_json(built.CLIP)
    document = {
        "cameras": {"cam0": [0.1, 0.2]},
        "created_by": "someone",
        "metadata": {"task": "ball"},
    }
    write_json_atomic(path, document)
    digest, media = dual_sha256(path), {"cam0": "a" * 64}
    inventory = SimpleNamespace(
        layout=source,
        read_json=lambda file: json.loads(file.read_text()),
        reference=lambda _: {"sha256": digest},
        verify_file=lambda _: None,
    )
    scene = SimpleNamespace(
        source={
            "videos": [
                {
                    "camera_id": "cam0",
                    "sha256": ("b" if proof == "other_media" else "a") * 64,
                }
            ]
        },
        descriptor=lambda _: {
            "payload": {"sha256": "c" * 64 if proof == "other_positions" else digest}
        },
    )
    monkeypatch.setattr(carry_over, "StoreReader", lambda _: scene)
    carried = carry_over.CarriedMatch(cast(Any, inventory))
    if proof != "scene":
        with pytest.raises(ValueError, match="which media the positions belong to"):
            carried._positions(output, built.CLIP, media)
        assert not output.root.exists()
        return
    copy, details = carried._positions(output, built.CLIP, media)
    added = {"media_sha256": media, "annotation": {"model": "someone", "effort": None}}
    assert details == {"added_metadata": added, "source_sha256": digest}
    assert json.loads(copy.read_text()) == {
        **document,
        "metadata": {"task": "ball", **added},
    }
    assert json.loads(path.read_text()) == document
