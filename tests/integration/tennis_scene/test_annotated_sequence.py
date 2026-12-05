"""Exercise the detailed annotation CLI with guarded reference files."""

from __future__ import annotations

import builtins
import io
import json
import os
import sys
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shutil import copyfile
from time import monotonic
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.analytics.player_observations import inputs as player_inputs
from src.tennis_scene.analytics.player_observations.candidates import build_observations
from src.tennis_scene.analytics.point_outcome.sequence import __main__ as sequence_cli
from src.tennis_scene.analytics.point_outcome.sequence import meiji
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
from src.tennis_scene.analytics.point_outcome.sequence.joint import (
    DiagnosticArc,
    JointGraph,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.export import identity_link_settings
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.meiji_tracking_inputs import AUTO_LINK_INPUTS_FILE
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_REGISTRY_SCHEMA,
    PLAYER_IDENTITY_LINKS_SCHEMA,
)
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_STATUSES
from src.tennis_scene.schema import SceneResult
from src.utils.paths import PROJECT_ROOT
from src.utils.schema.player import COCO_KP_IDX
from src.utils.tennis_scoring import ScoreCount
from tests.support.module_process import assert_module_succeeds
from tests.support.process_rss import reset_rss_peak, resource_with_vmhwm
from tests.support.tennis_scene.analytics_identity import REGISTRY_IDS, TRACK_IDS
from tests.support.tennis_scene.analytics_ingest import (
    _create_clip,
    _event,
    _event_counts,
    digest,
    write_json,
    write_sums,
)
from tests.support.tennis_scene.auto_scene import (
    FPS,
    FRAMES,
    LANDING,
    SECOND_BOUNCE,
    SERVE,
    ace_ball,
)

pytestmark = pytest.mark.integration
CLIP_ID = "video_000/clip_000"
ABLATION_CASES = (
    ("ball", None, False, None),
    ("roots-auto", "match_default", False, None),
    ("roots-gt", "gt_id", False, None),
    ("wrists-auto", "match_default", True, None),
    ("wrists-gt", "gt_id", True, None),
    ("without-service-order", "match_default", True, "service_order"),
    ("without-end-changes", "match_default", True, "end_changes"),
    ("without-game-boundary", "match_default", True, "game_boundary"),
    ("coarse-events", "match_default", True, None),
)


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
        "identity_scope": "meiji_4cam/video_000",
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


def _write_observation_release(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    clip_splits: tuple[str, ...] = ("train",),
) -> tuple[set[Path], str]:
    release = root / "benchmarks/multiview-v6"
    events = [
        _event("serve", SERVE, "serve_overhead", hint="far"),
        _event("landing", LANDING, "bounce"),
        _event("second-bounce", SECOND_BOUNCE, "bounce"),
    ]
    clips = []
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for i, split in enumerate(clip_splits):
        clip = _create_clip(
            release, f"clip_{i:03}", 10 + 5 * i, events, [], [], num_frames=FRAMES
        )
        clip["tracking"] = {"artifact_id": f"{i + 1:064x}", "sha256": f"{i + 10:064x}"}
        _attach_observations(release, clip)
        clips.append(clip)
        splits[split].append(clip["clip_id"])
    clip_ids = [clip["clip_id"] for clip in clips]
    annotation_pin = "a" * 64
    human_registry, human_links = _write_links(
        release,
        clip_ids,
        [f"gt-{player}" for player in REGISTRY_IDS],
        source="annotation",
        base_pin="b" * 64,
        annotation_sha256=annotation_pin,
    )
    manifest = release / "manifest.json"
    write_json(
        manifest,
        {
            "schema": "tennis_multiview_benchmark_v1",
            "benchmark_id": "meiji_4cam/multiview-v6",
            "scene_schema_version": 5,
            "pilot": False,
            "clips": clips,
            "totals": {"clips": len(clips)},
            "ball_events": _event_counts(events * len(clips), 0, 0),
            "splits": {
                split: {"clip_ids": ids, "clips": len(ids)}
                for split, ids in splits.items()
            },
            "player_identities": {
                "annotation_sha256": annotation_pin,
                "identity_registry": {
                    "path": human_registry.name,
                    "sha256": digest(human_registry),
                },
                "player_identity_links": {
                    "path": human_links.name,
                    "sha256": digest(human_links),
                },
            },
        },
    )
    write_sums(release)
    manifest_pin = digest(manifest)
    directory = (
        release.with_name("multiview-v6-identity") / manifest_pin / "match_default"
    )
    receipt = directory / AUTO_LINK_INPUTS_FILE
    tracking_pin = "c" * 64
    write_json(
        receipt,
        {
            "schema_version": 2,
            "source": "auto_link",
            "preset": "match_default",
            "tracking_sha256": tracking_pin,
            "annotation_file_sha256": annotation_pin,
            "visual_review_sha256": "d" * 64,
            "review_bundle_sha256": "e" * 64,
            "clips": {
                clip["clip_id"]: {
                    "tracking_artifact_id": clip["tracking"]["artifact_id"],
                    "tracking_sha256": clip["tracking"]["sha256"],
                }
                for clip in clips
            },
        },
    )
    registry, links = _write_links(
        directory,
        clip_ids,
        REGISTRY_IDS,
        source="auto_link",
        base_pin=manifest_pin,
        identity_inputs_sha256=digest(receipt),
        tracking_sha256=tracking_pin,
        settings=identity_link_settings(
            PlayerIdentityLinkingConfig.preset("match_default")
        ),
    )
    binding = directory / "binding.json"
    write_json(
        binding,
        {
            "manifest_sha256": manifest_pin,
            "tracking_sha256": {
                clip["clip_id"]: clip["tracking"]["sha256"] for clip in clips
            },
            "files": {path.name: digest(path) for path in (registry, links, receipt)},
        },
    )
    monkeypatch.setattr(meiji, "V6_MANIFEST", manifest_pin)
    monkeypatch.setattr(meiji, "V6_SUMS", digest(release / "SHA256SUMS"))
    monkeypatch.setattr(meiji, "V6_IDENTITY_LINKS", digest(links))
    split_counts = {split: len(ids) for split, ids in splits.items() if ids}
    monkeypatch.setattr(meiji, "SPLIT_COUNTS", split_counts)
    monkeypatch.setattr(player_inputs, "SPLIT_COUNTS", split_counts)
    return {
        human_links,
        human_registry,
        *(release / ref["path"] for clip in clips for ref in clip["exports"].values()),
    }, digest(binding)


@pytest.mark.skipif(sys.platform != "linux", reason="Condition RSS uses Linux procfs")
def test_ablation_keeps_references_out_of_player_and_graph_inference(
    tmp_path: Path,
) -> None:
    assert_module_succeeds(__file__, str(tmp_path), cwd=PROJECT_ROOT)


def _check_ablation_condition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    identity: str | None,
    with_wrists: bool,
    relaxed: str | None,
) -> None:
    module = "knowledge.runs.run-i3390-match-sequence-ablation"
    conditions = import_module(f"{module}.conditions")
    measurement = import_module(f"{module}.measure")
    monkeypatch.setattr(
        measurement, "resource", resource_with_vmhwm(measurement.resource)
    )
    root = tmp_path / "data/tennis_multiview/processed/meiji_4cam"
    splits = ("train", "val", "test")
    _, binding_pin = _write_observation_release(root, monkeypatch, clip_splits=splits)
    monkeypatch.setattr(conditions, "V6_MANIFEST", meiji.V6_MANIFEST)
    monkeypatch.setattr(conditions, "V6_SUMS", meiji.V6_SUMS)
    monkeypatch.setattr(conditions, "BINDING", binding_pin)
    monkeypatch.setattr(measurement, "PROJECT_ROOT", tmp_path)
    # The archived C18 digest describes the 69 real clips. This test scores three fixtures.
    monkeypatch.setattr(measurement, "check_control", lambda *_: "synthetic")

    projects = root / "projects.json"
    terminal = root / "point_outcome_gt/terminal_cause_gt.v1.json"
    serves = root / "point_outcome_gt/observations_v1/serves.tsv"
    references = {projects, terminal, serves}
    reference_names = {path.name for path in references}
    clip_ids = tuple(f"video_000/clip_{i:03}" for i in range(len(splits)))
    pins = dict.fromkeys(measurement.REFERENCE_PINS, "synthetic-reference")
    opened: set[Path] = set()
    inference_finished = False

    def checked_open(original: Any) -> Any:
        def guard(file: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(file, (str, bytes, os.PathLike)):
                asset = Path(os.fsdecode(file))
                if asset.name in reference_names:
                    path = asset.resolve()
                    if path in references:
                        assert inference_finished, (
                            f"read {path.name} before inference completed"
                        )
                        opened.add(path)
            return original(file, *args, **kwargs)

        return guard

    def read_references(dataset: Path, *args: Any, **kwargs: Any) -> References:
        assert dataset == root
        scores = json.loads(projects.read_bytes())
        causes = json.loads(terminal.read_bytes())
        attempts = dict(line.split("\t") for line in serves.read_text().splitlines())
        return References(
            tuple(
                ReferencePoint(
                    clip_id,
                    split,
                    start_frame=SERVE,
                    **causes[clip_id],
                    winner_side=scores[clip_id]["winner_side"],
                    winner=scores[clip_id]["winner"],
                    game_ended=scores[clip_id]["game_ended"],
                    after=ScoreCount(points=tuple(scores[clip_id]["after"])),
                    attempts=(
                        ReferenceAttempt(
                            SERVE, 1, 0, attempts[clip_id], None, 1, "visual"
                        ),
                    ),
                )
                for clip_id, split in zip(clip_ids, splits, strict=True)
            ),
            pins,
        )

    real_graph = measurement.build_graph
    real_connections = measurement.diagnostic_connections

    def observe_graph(
        match: MatchInput, evidence: PlayerEvidence, **kwargs: Any
    ) -> JointGraph:
        if identity is None:
            assert not evidence.attempts and all(
                not clip.rosters for clip in match.clips
            )
        else:
            assert evidence.slots.keys() == {
                f"gt-{player}" if identity == "gt_id" else player
                for player in REGISTRY_IDS
            }
            for clip in match.clips:
                attempt = evidence.attempts[clip.clip_id, "serve"]
                assert attempt.fields["pair_end_1"].value == 1
                if with_wrists:
                    assert attempt.fields["server_player"].value == (
                        "gt-p1" if identity == "gt_id" else "p1"
                    )
                else:
                    assert set(attempt.fields) == {"pair_end_1", "pair_end_-1"}
        graph: JointGraph = real_graph(match, evidence, **kwargs)
        assert graph.relaxed_constraint == relaxed
        assert any(
            isinstance(arc, DiagnosticArc)
            for layer in graph.lattice.layers
            for arc in layer
        ) == (relaxed is not None)
        return graph

    def finish_inference(*args: Any) -> Any:
        nonlocal inference_finished
        result = real_connections(*args)
        inference_finished = True
        return result

    monkeypatch.setattr(measurement, "read_meiji_references", read_references)
    monkeypatch.setattr(measurement, "build_graph", observe_graph)
    monkeypatch.setattr(measurement, "diagnostic_connections", finish_inference)
    serves.parent.mkdir(parents=True)

    def run(*, change_test: bool) -> dict[str, Any]:
        nonlocal inference_finished
        inference_finished = False
        opened.clear()
        changed = {
            clip_id: change_test and split == "test"
            for clip_id, split in zip(clip_ids, splits, strict=True)
        }
        write_json(
            projects,
            {
                clip_id: {
                    "winner_side": -1 if switch else 1,
                    "winner": "B" if switch else "A",
                    "game_ended": switch,
                    "after": [0, 1] if switch else [1, 0],
                }
                for clip_id, switch in changed.items()
            },
        )
        write_json(
            terminal,
            {
                clip_id: {
                    "terminal_frame": LANDING if switch else SECOND_BOUNCE,
                    "terminal_cause": "out_wide" if switch else "unreturned",
                }
                for clip_id, switch in changed.items()
            },
        )
        serves.write_text(
            "".join(
                f"{clip_id}\t{'fault' if switch else 'in'}\n"
                for clip_id, switch in changed.items()
            )
        )
        players = tmp_path / (
            "players-test-changed" if change_test else "players-original"
        )
        players.mkdir()
        with monkeypatch.context() as guarded:
            for namespace in (io, builtins, os):
                guarded.setattr(namespace, "open", checked_open(namespace.open))
            if not change_test:
                # Generate the fixture's C16 pins with the original observation entry point.
                frozen = player_inputs.FrozenInputs.read(
                    root / "benchmarks/multiview-v6", meiji.V6_MANIFEST
                )
                candidate_pins = {}
                for source in player_inputs.IDENTITY_CONDITIONS:
                    ids = frozen.identity(
                        source,
                        auto_binding_sha256=binding_pin
                        if source == "match_default"
                        else None,
                    )
                    document = build_observations(frozen, ids, opening_a_end=1)
                    candidate_pins[source] = sha256(
                        (
                            json.dumps(
                                document,
                                sort_keys=True,
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                            + "\n"
                        ).encode()
                    ).hexdigest()
                monkeypatch.setattr(conditions.C18, "PINS", candidate_pins)
            player_pins = conditions.prepare_players(root, players)
            reset_rss_peak()
            report: dict[str, Any] = measurement.measure(
                root,
                players,
                player_pins,
                name,
                measurement.Budget(monotonic()),
                final=False,
                frozen_inputs=None,
                reference_pins=pins,
            )
        assert opened == references
        assert "reference_audit" not in report
        assert "whole_score_path_included" not in report["connected"]
        for method in ("baseline", "forward", "connected"):
            assert [row["clip_id"] for row in report[method]["rows"]] == list(
                clip_ids[:2]
            )
            assert set(report[method]["groups"]) == {"train", "val", "overall"}
        return report

    original = run(change_test=False)
    changed = run(change_test=True)
    assert measurement.STABLE.stable_report(
        original
    ) == measurement.STABLE.stable_report(changed)


def test_v6_cli_keeps_reference_and_human_identity_files_out_of_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sequence_cli, "PROJECT_ROOT", tmp_path)
    root = tmp_path / "data/tennis_multiview/processed/meiji_4cam"
    human_assets, _ = _write_observation_release(root, monkeypatch)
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
    monkeypatch.setattr(sequence_cli, "read_meiji_references", fixture_reference)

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
                sequence_cli.main(["--boundaries", "observed", "--opening", "c2"]) == 0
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


if __name__ == "__main__":
    work = Path(sys.argv[1])
    for name, identity, with_wrists, relaxed in ABLATION_CASES:
        print(f"Checking ablation condition {name}", flush=True)
        with pytest.MonkeyPatch.context() as child_patches:
            _check_ablation_condition(
                work / name, child_patches, name, identity, with_wrists, relaxed
            )
