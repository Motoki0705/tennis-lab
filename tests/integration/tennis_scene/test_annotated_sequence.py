"""Exercise the detailed annotation CLI with guarded reference files."""

from __future__ import annotations

import builtins
import io
import json
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.analytics.point_outcome.sequence import __main__ as sequence_cli
from src.tennis_scene.analytics.point_outcome.sequence.baseline import infer_baseline
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    MatchInput,
    MatchPrediction,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferenceAttempt,
    ReferencePoint,
    References,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import generate_match_manifest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_REGISTRY_SCHEMA,
    PLAYER_IDENTITY_LINKS_SCHEMA,
)
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_STATUSES
from src.tennis_scene.schema import SceneResult
from src.utils.schema.player import COCO_KP_IDX
from tests.support.tennis_scene.analytics_identity import REGISTRY_IDS, TRACK_IDS
from tests.support.tennis_scene.analytics_ingest import (
    _create_clip,
    _event,
    digest,
    write_json,
)
from tests.support.tennis_scene.auto_scene import (
    FPS,
    FRAMES,
    LANDING,
    SECOND_BOUNCE,
    SERVE,
    ace_ball,
)
from tests.support.tennis_scene.match_scene_fixture import place_scene

pytestmark = pytest.mark.integration
CLIP_ID = "match_001/clip_000"


def _attach_observations(release: Path, row: dict[str, Any]) -> None:
    index_path = release / row["scene"]["path"]
    index = json.loads(index_path.read_bytes())
    assembly = index_path.parent / "components/scene_assembly/fixed/scene_assembly.json"
    assembly.parent.mkdir(parents=True)
    positions = np.zeros((4, FRAMES, 3), dtype=np.float32)
    positions[:] = np.array([[2, 11, 1], [-3, 6, 1], [2, -11, 1], [-3, -6, 1]])[:, None]
    ball, valid = ace_ball()
    joints = np.broadcast_to(positions[:, :, None], (4, FRAMES, 17, 3)).copy()
    joints[0, :, COCO_KP_IDX["left_wrist"]] = ball[SERVE]
    scene = SceneResult(
        num_frames=FRAMES,
        fps=FPS,
        width=30,
        height=20,
        court_kp=np.zeros((1, FRAMES, 1, 2), dtype=np.float32),
        court_vis=np.zeros((1, FRAMES, 1), dtype=np.float32),
        player_position=positions,
        player_yaw=np.zeros((4, FRAMES), dtype=np.float32),
        player_valid=np.ones((4, FRAMES), dtype=np.bool_),
        player_kp_3d=joints,
        player_kp_3d_vis=np.ones((4, FRAMES, 17), dtype=np.bool_),
        player_smpl_valid=np.ones((4, FRAMES), dtype=np.bool_),
        player_track_ids=np.asarray(TRACK_IDS, dtype=np.int32),
        ball_3d=ball,
        ball_3d_valid=valid,
        metadata={"dataset_clip_id": row["clip_id"], "scene_schema_version": 2},
    )
    payload, arrays = ArtifactCodec(SceneResult).dump(scene, assembly.parent)
    write_json(
        assembly,
        {
            "node": "scene_assembly",
            "artifact_id": "a" * 64,
            "source_sha256": index["source_sha256"],
            "output_schema": "scene_result",
            "output_version": 2,
            "payload": payload,
            "arrays": arrays,
        },
    )
    base = {
        "artifact_id": "a" * 64,
        "path": assembly.relative_to(index_path.parent).as_posix(),
        "schema": "scene_result",
        "version": 2,
        "sha256": digest(assembly),
    }
    index["artifacts"]["scene_assembly"] = base
    event_ref = row["ball_events"]["component"]
    event_path = index_path.parent / event_ref["path"]
    event = json.loads(event_path.read_bytes())
    event["dependencies"] = {"scene": base}
    for column in (
        "ball_3d",
        "ball_3d_valid",
        "player_position",
        "player_valid",
        "player_track_ids",
        "player_yaw",
        "court_kp",
        "court_vis",
    ):
        member = payload[column]["array"]
        name = f"assembly-{member}"
        copyfile(assembly.parent / member, event_path.parent / name)
        event["payload"][column] = {"array": name}
        event["arrays"][name] = arrays[member]
    write_json(event_path, event)
    event_ref["sha256"] = digest(event_path)
    index["artifacts"]["event_detection"] = event_ref
    index["exports"]["scene"]["inputs"]["event_detection"] = event_ref

    metadata_path = release / row["exports"]["scene/metadata"]["path"]
    metadata = json.loads(metadata_path.read_bytes())
    metadata["scene_schema_version"] = 5
    metadata["player_identities"] = {
        "source": "annotation",
        "registry_ids": ["human-first"],
    }
    write_json(metadata_path, metadata)
    metadata_sha = digest(metadata_path)
    row["exports"]["scene/metadata"]["sha256"] = metadata_sha
    index["exports"]["scene"]["files"]["metadata"]["sha256"] = metadata_sha
    write_json(index_path, index)
    row["scene"]["sha256"] = digest(index_path)


def _write_links(
    directory: Path,
    clip_ids: list[str],
    registry_ids: list[str],
    *,
    source: str,
    base_pin: str,
    **fields: Any,
) -> tuple[Path, Path]:
    registry = directory / "identity_registry.json"
    links = directory / "player_identity_links.json"
    common = {
        "identity_scope": "match_001",
        "registry_version": 1,
        "registry_ids": registry_ids,
        "schema_version": 1,
    }
    write_json(registry, {**common, "schema": IDENTITY_REGISTRY_SCHEMA})
    write_json(
        links,
        {
            **common,
            "schema": PLAYER_IDENTITY_LINKS_SCHEMA,
            "source": source,
            "method": "player_identity_linking/fixture",
            "margin_kind": "none",
            "statuses": list(PLAYER_IDENTITY_STATUSES),
            "base_manifest_sha256": base_pin,
            "identity_registry_sha256": digest(registry),
            "links": [
                {
                    "clip_id": clip_id,
                    "local_player_index": i,
                    "player_track_id": track,
                    "global_player_id": player,
                    "status": "accepted",
                    "purity": "pure",
                    "frame_intervals": [],
                    "reason": "fixture",
                }
                for clip_id in clip_ids
                for i, (track, player) in enumerate(
                    zip(TRACK_IDS, registry_ids, strict=True)
                )
            ],
            **fields,
        },
    )
    return registry, links


def _write_observation_match(root: Path) -> set[Path]:
    layout = MatchLayout(root)
    seed = root.parent / "seed"
    events = [
        _event("serve", SERVE, "serve_overhead", hint="far"),
        _event("landing", LANDING, "bounce"),
        _event("second-bounce", SECOND_BOUNCE, "bounce"),
    ]
    row = _create_clip(seed, "clip_000", 10, events, [], [], num_frames=FRAMES)
    _attach_observations(seed, row)
    directory = layout.player_identity_store / "staging"
    _, links = _write_links(directory, [CLIP_ID], REGISTRY_IDS, source="auto_link", base_pin="b" * 64)
    links_sha = digest(links)
    directory.rename(layout.player_identity_store / links_sha)
    place_scene(seed, layout, row, links_sha256=links_sha)
    write_json(layout.match_json, {
        "schema_version": 1, "match_id": layout.match_id,
        "rules": {"type": "soft_tennis", "match_games": 9},
    })
    write_json(layout.evaluation_splits_json, {
        "schema_version": 1, "match_id": layout.match_id,
        "splits": {"train": ["clip_000"], "val": [], "test": []},
    })
    evaluation_identity = layout.evaluation_player_identity_json
    write_json(evaluation_identity, {"source": "annotation"})
    generate_match_manifest(root)
    return {evaluation_identity}


def test_match_cli_keeps_reference_and_human_identity_files_out_of_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sequence_cli, "PROJECT_ROOT", tmp_path)
    root = tmp_path / "match_001"
    human_assets = _write_observation_match(root)
    projects = root / "projects.json"
    terminal = root / "point_outcome_gt/terminal_cause_gt.v1.json"
    serves = root / "point_outcome_gt/observations_v1/serves.tsv"
    references = {projects, terminal, serves}
    guarded_names = {asset.name for asset in references | human_assets}
    opened: set[Path] = set()
    inputs: list[MatchInput] = []
    outputs: list[MatchPrediction] = []
    inference_finished = False

    def guard(path: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, (str, Path)):
            asset = Path(path)
            if asset.name in guarded_names:
                asset = asset.resolve()
                assert asset not in human_assets, (
                    f"read human identity asset {asset.name}"
                )
                if asset in references:
                    assert inference_finished, (
                        f"read {asset.name} before inference completed"
                    )
                    opened.add(asset)
        return original_open(path, *args, **kwargs)

    def estimate(observed: MatchInput) -> MatchPrediction:
        nonlocal inference_finished
        assert not opened
        prediction = infer_baseline(observed)
        inputs.append(observed)
        outputs.append(
            replace(
                prediction,
                local_seconds=None,
                score_seconds=None,
                clips=tuple(
                    replace(clip, local_seconds=None) for clip in prediction.clips
                ),
            )
        )
        inference_finished = True
        return prediction

    def fixture_reference(dataset: Path, *args: Any, **kwargs: Any) -> References:
        assert dataset == root
        winner = json.loads(projects.read_bytes())["winner_side"]
        cause = json.loads(terminal.read_bytes())["terminal_cause"]
        result = serves.read_text().strip()
        return References(
            (
                ReferencePoint(
                    CLIP_ID,
                    "train",
                    start_frame=SERVE,
                    winner_side=winner,
                    terminal_cause=cause,
                    attempts=(
                        ReferenceAttempt(SERVE, 1, 0, result, None, 1, "visual"),
                    ),
                ),
            ),
            {},
        )

    original_open = io.open
    monkeypatch.setattr(sequence_cli, "infer_baseline", estimate)
    monkeypatch.setattr(sequence_cli, "read_match_references", fixture_reference)

    def run(winner: int, cause: str, result: str) -> dict[str, Any]:
        nonlocal inference_finished
        inference_finished = False
        opened.clear()
        write_json(projects, {"winner_side": winner})
        write_json(terminal, {"terminal_cause": cause})
        serves.parent.mkdir(parents=True, exist_ok=True)
        serves.write_text(result + "\n")
        with monkeypatch.context() as guarded:
            guarded.setattr(io, "open", guard)
            guarded.setattr(builtins, "open", guard)
            assert (
                sequence_cli.main(["--match-directory", str(root), "--boundaries", "observed", "--opening", "c2"]) == 0
            )
        assert opened == references
        report: dict[str, Any] = json.loads(capsys.readouterr().out)
        return report

    first = run(1, "unreturned", "in")
    for asset in human_assets:
        asset.write_bytes(
            b'{"source":"annotation","registry_ids":["human-replaced"]}\n'
        )
    second = run(-1, "out_wide", "fault")

    left, right = inputs
    assert (left.setup, left.profile, left.boundaries, left.condition) == (
        right.setup,
        right.profile,
        right.boundaries,
        right.condition,
    )
    [old], [new] = left.clips, right.clips
    assert (
        old.clip_id,
        old.events,
        old.rosters,
        old.source_start_s,
        old.source_end_s,
        old.track.fps,
    ) == (
        new.clip_id,
        new.events,
        new.rosters,
        new.source_start_s,
        new.source_end_s,
        new.track.fps,
    )
    assert old.rosters[0].members == (("p3", "p4"), ("p1", "p2"))
    np.testing.assert_array_equal(old.track.positions, new.track.positions)
    np.testing.assert_array_equal(old.track.valid, new.track.valid)
    np.testing.assert_array_equal(old.track.event_coverage, new.track.event_coverage)
    assert outputs[0] == outputs[1]
    assert first["groups"]["train"]["facts"]["winner_side"]["correct"] == 1
    assert second["groups"]["train"]["facts"]["winner_side"]["wrong"] == 1
