"""Review regressions at the saved-batch and published-generation CLI boundaries."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray
from omegaconf import OmegaConf

from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.multiview_scene import __main__ as scene_cli
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import INPUT_NODE, RECIPE
from src.tennis_scene.multiview_scene.publication import (
    change_publication,
    open_legacy_store,
    read_pointers,
)
from src.tennis_scene.multiview_scene.report import completion
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.orchestration.clip_inputs import select_dataset_clips
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    ANNOTATION_SCHEMA_VERSION,
    scene_array_manifest,
)
from src.tennis_scene.pipeline.storage import scene_pointers
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.pipeline.storage.scene_index import indexed_scene_path
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import dual_sha256
from src.utils.configuration import MissingConfigurationKeyError
from src.utils.io import json_value
from tests.support.tennis_scene.annotations import read_published_scene
from tests.support.tennis_scene.video_dataset import add_clip
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene

CLIP_ID = "match_001/clip_000"
SAVED_BATCH = Path(__file__).with_name("fixtures") / "multiview_saved_batch.yaml"


def publish(
    store: ClipStore,
    node: str,
    value: dict,
    schema: str,
    *,
    identity: dict | None = None,
    deps: dict[str, ArtifactRef] | None = None,
) -> ArtifactRef:
    return store.publish(
        node,
        value,
        ArtifactCodec(dict),
        schema=schema,
        version=2 if schema == "scene_result" else 1,
        identity={"node": node, **(identity or {})},
        dependencies=deps or {},
        provenance={},
    )


def invoke(monkeypatch: pytest.MonkeyPatch, entry: str, *args: object) -> None:
    monkeypatch.setattr(sys, "argv", [entry, *map(str, args)])


@pytest.fixture
def adopted_clip(tmp_path: Path, v2_scene: SceneResult):
    dataset = tmp_path / "match_001"
    clip = add_clip(dataset, CLIP_ID, frames=3, cameras=2)
    paths = sorted((clip / "media").glob("*.mp4"))
    source = ClipSource(
        CLIP_ID,
        tuple(
            SourceVideo(path.stem, path, dual_sha256(path), 3, 30.0, 1280, 720)
            for path in paths
        ),
    )
    old = ClipStore(clip / "scene", json_value(source))
    alignment = publish(
        old,
        "external_ball_camera_geometry",
        {
            "geometry": {
                "cameras": [
                    {
                        "camera_id": name,
                        "intrinsic": np.eye(3),
                        "rotation": np.eye(3),
                        "translation": np.array([0.0, 0.0, 1.0]),
                    }
                    for name in source.camera_ids
                ]
            }
        },
        "aligned_cameras",
    )
    ball = publish(
        old,
        "ball_triangulation",
        {},
        "external_ball_trajectory",
        deps={"alignment": alignment},
    )
    metadata = {
        "scene_schema_version": 2,
        "camera_ids": list(source.camera_ids),
        "dataset_clip_id": CLIP_ID,
        "status": "ok",
        "validity_statistics": {},
        "track_ids": [],
        "court_reference": {"camera_ids": list(source.camera_ids)},
    }
    empty_players = {
        name: value[:0]
        for name in SceneResult.__dataclass_fields__
        if (
            name.startswith(("player_", "smpl_", "human_kp"))
            and isinstance(value := getattr(v2_scene, name), np.ndarray)
        )
    }
    legacy = replace(
        v2_scene, width=1280, height=720, metadata=metadata, **empty_players
    )
    legacy_ref = publish(
        old,
        "scene_assembly",
        asdict(legacy),
        "scene_result",
        deps={"alignment": alignment, "ball": ball},
    )
    original_export = export_scene(old, legacy, legacy_ref, node="scene_assembly")
    (old.root / "annotation.json").write_text(
        json.dumps(
            {
                "version": ANNOTATION_SCHEMA_VERSION,
                "clip_manifest_sha256": ClipManifest.load(clip).digest(),
                "scene_index": "scene.json",
                "scene_result": str(original_export.relative_to(old.root)),
                "scene_schema_version": legacy.schema_version,
                "arrays": scene_array_manifest(legacy),
            }
        )
    )
    output = tmp_path / "new"
    new = ClipStore(MatchLayout(output / "match_001").clip_scene_dir("clip_000"), old.source)
    frozen = publish(
        new,
        INPUT_NODE,
        {},
        INPUT_NODE,
        identity={
            "pins": {
                "recipe": RECIPE,
                "legacy_index_sha256": dual_sha256(old.index_path),
            }
        },
    )
    replacement = replace(
        v2_scene,
        width=1280,
        height=720,
        player_track_ids=np.array([47], np.int32),
        metadata={
            **metadata,
            "track_ids": [47],
            "player_reconstruction_method": RECIPE,
            "reused_ball": json_value(ball),
        },
    )
    new_ref = publish(
        new,
        "scene_assembly",
        asdict(replacement),
        "scene_result",
        deps={"tracked": frozen},
    )
    export_scene(new, replacement, new_ref, node="scene_assembly")
    progress = tmp_path / "progress.json"
    another = "match_001/clip_001"
    progress.write_text(
        json.dumps(
            {
                "dataset_id": "batch-fixture",
                "clips": {key: {"status": "generated"} for key in (CLIP_ID, another)},
                "nodes": {key: {} for key in (CLIP_ID, another)},
                "targets": [
                    {
                        "record": {
                            "clip_id": key,
                            "path": f"clips/{key.split('/')[-1]}",
                            "num_frames": 3,
                        }
                    }
                    for key in (CLIP_ID, another)
                ],
            }
        )
    )
    return dataset, progress, source, old, output, new_ref


def test_report_reads_the_saved_legacy_generation_after_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adopted_clip,
) -> None:
    dataset, progress, _, old, output, new_ref = adopted_clip
    before = read_pointers(old.root)
    clip = ClipManifest.load(old.root.parent)
    journal = old.root / "updates" / "multiview_scene" / f"{new_ref.artifact_id}.json"
    common = ("--dataset", dataset, "--progress", progress, "--clip", CLIP_ID)
    scene_args = (*common, "--players-per-side", 1)
    history = ("--legacy-generation", "before-multiview")

    records = select_dataset_clips(dataset, [CLIP_ID])

    def change(phase: str) -> None:
        change_publication(dataset, output, records, restore=phase == "restore")

    def report(directory: Path, *options: str) -> None:
        invoke(
            monkeypatch,
            "multiview_scene",
            "report",
            *scene_args,
            "--output",
            directory,
            *options,
        )
        assert scene_cli.main() == 0

    replace_text = scene_pointers._replace_text

    def interrupt_annotation(path: Path, content: str | None) -> None:
        if path.name == "annotation.json":
            raise OSError("simulated stop after the scene index rename")
        replace_text(path, content)

    def assert_recovery_needed() -> None:
        pending = scene_pointers.read_pending_scene_update(old.root)
        assert pending is not None and pending.receipt == journal
        message = r"pending .*updates/multiview_scene/.*match_pipeline"
        with pytest.raises(scene_pointers.ScenePointerUpdateError, match=message):
            read_published_scene(clip.clip_dir)
        with pytest.raises(scene_pointers.ScenePointerUpdateError, match=message):
            indexed_scene_path(old.index_path)
        pending_report = tmp_path / "pending-report"
        with pytest.raises(scene_pointers.ScenePointerUpdateError, match=message):
            report(pending_report, *history)
        assert not (pending_report / "legacy-completion.csv").exists()

    with monkeypatch.context() as patch:
        patch.setattr(scene_pointers, "_replace_text", interrupt_annotation)
        with pytest.raises(OSError, match="simulated stop after"):
            change("publish")
    interrupted = read_pointers(old.root)
    assert interrupted["scene.json"] != before["scene.json"]
    assert interrupted["annotation.json"] == before["annotation.json"]
    assert_recovery_needed()

    change("publish")
    published = read_pointers(old.root)
    assert published["scene.json"] == interrupted["scene.json"]
    assert published["annotation.json"] != before["annotation.json"]
    assert scene_pointers.read_pending_scene_update(old.root) is None
    assert (
        indexed_scene_path(old.index_path)
        == old.root / "exports" / new_ref.artifact_id / "scene.npz"
    )
    assert read_published_scene(clip.clip_dir).player_track_ids.tolist() == [47]
    assert json.loads(published["annotation.json"])["scene_schema_version"] == 2

    reports = tmp_path / "reports"
    with pytest.raises(ValueError, match="choose --legacy-generation before-multiview"):
        report(reports)
    report(reports, *history)
    with (reports / "legacy-completion.csv").open(newline="") as stream:
        (row,) = csv.DictReader(stream)
    assert (row["clip_id"], row["joint_player_frames"], row["ball_3d_frames"]) == (
        CLIP_ID,
        "0",
        "1",
    )

    assert read_pointers(old.root) == published

    moved = journal.rename(journal.with_suffix(".recovery-test"))
    with pytest.raises(
        FileNotFoundError, match="Missing multiview publication receipt"
    ):
        open_legacy_store(old.root, "before-multiview")
    moved.rename(journal)

    with monkeypatch.context() as patch:
        patch.setattr(scene_pointers, "_replace_text", interrupt_annotation)
        with pytest.raises(OSError, match="simulated stop after"):
            change("restore")
    assert read_pointers(old.root) == {
        "scene.json": before["scene.json"],
        "annotation.json": published["annotation.json"],
    }
    assert_recovery_needed()

    change("restore")
    assert read_pointers(old.root) == before
    assert scene_pointers.read_pending_scene_update(old.root) is None
    assert (
        indexed_scene_path(old.index_path)
        == old.root / json.loads(before["annotation.json"])["scene_result"]
    )
    assert read_published_scene(clip.clip_dir).player_track_ids.size == 0
    report(reports)


def test_restore_uses_pending_receipt_before_the_first_pointer_change(
    monkeypatch: pytest.MonkeyPatch,
    adopted_clip,
) -> None:
    dataset, _, _, old, output, new_ref = adopted_clip
    before = read_pointers(old.root)
    records = select_dataset_clips(dataset, [CLIP_ID])

    def interrupt_first(path: Path, content: str | None) -> None:
        assert path == old.index_path
        raise OSError("simulated stop before the first rename")

    with monkeypatch.context() as patch:
        patch.setattr(scene_pointers, "_replace_text", interrupt_first)
        with pytest.raises(OSError, match="simulated stop before"):
            change_publication(dataset, output, records, restore=False)
    assert read_pointers(old.root) == before
    pending = scene_pointers.read_pending_scene_update(old.root)
    assert pending is not None
    assert pending.receipt.name == f"{new_ref.artifact_id}.json"

    change_publication(dataset, output, records, restore=True)
    assert read_pointers(old.root) == before
    assert scene_pointers.read_pending_scene_update(old.root) is None


def test_adopted_scene_shares_the_files_of_the_staged_scene(adopted_clip) -> None:
    dataset, _, _, old, output, new_ref = adopted_clip
    staged = MatchLayout(output / "match_001").clip_scene_dir("clip_000")
    change_publication(
        dataset, output, select_dataset_clips(dataset, [CLIP_ID]), restore=False
    )

    exports = Path("exports") / new_ref.artifact_id
    adopted = indexed_scene_path(old.index_path)
    assert adopted == old.root / exports / "scene.npz"
    generations = [exports, Path(new_ref.path).parent]
    files = [p for g in generations for p in (staged / g).rglob("*") if p.is_file()]
    assert len(files) > len(generations)
    for path in files:
        assert path.samefile(old.root / path.relative_to(staged))


@pytest.mark.parametrize(
    ("damage", "accepted"),
    [(None, True), ("content", False), ("missing", False), ("extra", False)],
)
def test_generation_left_by_an_earlier_attempt_must_be_the_same(
    adopted_clip, damage: str | None, accepted: bool
) -> None:
    dataset, _, _, old, output, new_ref = adopted_clip
    before = read_pointers(old.root)
    staged = MatchLayout(output / "match_001").clip_scene_dir("clip_000")
    earlier = old.root / "exports" / new_ref.artifact_id
    shutil.copytree(staged / "exports" / new_ref.artifact_id, earlier)
    archive = earlier / "scene.npz"
    if damage == "content":
        archive.write_bytes(archive.read_bytes()[::-1])
    elif damage == "missing":
        archive.unlink()
    elif damage == "extra":
        (earlier / "notes.txt").write_text("not part of the scene")

    records = select_dataset_clips(dataset, [CLIP_ID])
    if accepted:
        change_publication(dataset, output, records, restore=False)
        assert indexed_scene_path(old.index_path) == archive
    else:
        with pytest.raises(ValueError, match="Immutable staged generation differs"):
            change_publication(dataset, output, records, restore=False)
        assert read_pointers(old.root) == before


@pytest.mark.parametrize("engine_path_root", [None, "checkpoint"])
def test_saved_batch_resolves_engines_under_the_saved_root(
    tmp_path: Path, engine_path_root: str | None,
) -> None:
    stored = OmegaConf.load(SAVED_BATCH)
    stored.paths.project_root = str(tmp_path)
    stored.paths.artifact_root = str(tmp_path / "outputs")
    stored.paths.checkpoint_root = str(tmp_path / "ckpt")
    stored.device = "cuda"
    runtime = stored.people_models.runtime
    runtime.device = "cuda"
    settings = {
        "hmr2": "tensorrt/hmr2/256x256/i2363-qualification-v1",
        "gvhmr": "tensorrt/gvhmr/l2-177-1055/i2363-qualification-v1",
    }
    for model, bundle in settings.items():
        runtime[model].backend = "tensorrt"
        runtime[model].precision = "fp16"
        runtime[model].engines = [bundle]
    if engine_path_root is not None:
        runtime.engine_path_root = engine_path_root
    people = MultiviewSceneConfig.from_batch_yaml(OmegaConf.to_yaml(stored)).people
    root = tmp_path / ("ckpt" if engine_path_root == "checkpoint" else "outputs")
    assert people.runtime.hmr2.backend.engines == (root / settings["hmr2"],)
    assert people.runtime.gvhmr.backend.engines == (root / settings["gvhmr"],)
    assert people.hmr2_checkpoint.is_relative_to(tmp_path / "ckpt")


def test_saved_batch_requires_the_recorded_solver_budget(tmp_path: Path) -> None:
    stored = OmegaConf.load(SAVED_BATCH)
    stored.paths.project_root = str(tmp_path)
    del stored.player_reconstruction.placement.max_nfev

    with pytest.raises(MissingConfigurationKeyError, match=r"\bplacement\.max_nfev\b"):
        MultiviewSceneConfig.from_batch_yaml(OmegaConf.to_yaml(stored))


@pytest.mark.parametrize("phase", ["prepare", "run"])
def test_saved_batch_without_events_reaches_multiview_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adopted_clip,
    phase: str,
) -> None:
    dataset, progress, source, _, _, _ = adopted_clip
    record = json.loads(progress.read_text())
    record["pipeline_config_yaml"] = SAVED_BATCH.read_text(encoding="utf-8").replace(
        "TEST_PROJECT_ROOT", str(tmp_path)
    )
    cfg = MultiviewSceneConfig.from_batch_yaml(record["pipeline_config_yaml"])
    assert cfg.sampling_max_frames == 2048
    assert cfg.people.runtime.hmr2.batch_size == 16
    assert cfg.people.runtime.static_cam
    assert cfg.player_placement.max_nfev == 200
    progress.write_text(json.dumps(record))
    tracks, candidates = tmp_path / "tracks", tmp_path / "candidates"
    ClipStore(tracks / CLIP_ID, json_value(source))
    candidates.mkdir()

    class ReachedSavedInputs(RuntimeError):
        pass

    def bind(clip, old, track_store, candidate, *, players_per_side, threshold, crops):
        assert (
            clip.record.clip_id
            == old.source["clip_id"]
            == track_store.source["clip_id"]
            == CLIP_ID
        )
        assert candidate == candidates / CLIP_ID
        assert (players_per_side, threshold, crops.bbox_enlarge) == (1, 0.15, 1.2)
        raise ReachedSavedInputs

    monkeypatch.setattr(scene_cli, "read_inputs", bind)
    monkeypatch.setattr(
        scene_cli, "InferenceRecorder", lambda *_a, **_kw: nullcontext()
    )
    monkeypatch.setenv("TENNIS_RUN_ID", "fixture")
    monkeypatch.setenv("TENNIS_GPU_RESOURCE", "fixture")
    invoke(
        monkeypatch,
        "multiview_scene",
        phase,
        "--dataset",
        dataset,
        "--progress",
        progress,
        "--clip",
        CLIP_ID,
        "--tracks",
        tracks,
        "--candidates",
        candidates,
        "--output",
        tmp_path / "recipe",
        "--players-per-side",
        1,
    )
    with pytest.raises(ReachedSavedInputs):
        scene_cli.main()


@pytest.fixture
def saved_scenes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopted_clip):
    """Two clips whose output stores hold a complete scene from an earlier run."""
    dataset, progress, source, _, output, _ = adopted_clip
    another = "match_001/clip_001"
    clip = add_clip(dataset, another, frames=3, cameras=2)
    videos = tuple(
        replace(video, path=path, sha256=dual_sha256(path))
        for video, path in zip(
            source.videos, sorted((clip / "media").glob("*.mp4")), strict=True
        )
    )
    sources = {CLIP_ID: source, another: ClipSource(another, videos)}
    ClipStore(clip / "scene", json_value(sources[another]))
    record = json.loads(progress.read_text())
    record["pipeline_config_yaml"] = SAVED_BATCH.read_text(encoding="utf-8").replace(
        "TEST_PROJECT_ROOT", str(tmp_path)
    )
    progress.write_text(json.dumps(record))
    tracks, candidates = tmp_path / "tracks", tmp_path / "candidates"
    tracks.mkdir()
    candidates.mkdir()
    for clip_id in (CLIP_ID, another):
        ClipStore(output / clip_id, json_value(sources[clip_id]))

    def complete_scene(store, *, players_per_side, new, reason=""):
        mask: NDArray[np.bool_] = np.ones((2, 3), bool)
        segment = SimpleNamespace(source_frames=np.arange(3))
        body = SimpleNamespace(
            bodies=[SimpleNamespace(person_id=i, segments=[segment]) for i in (3, 8)]
        )
        fields = {
            "player_track_ids": np.array([3, 8]),
            "player_valid": mask,
            "player_smpl_valid": mask,
            "player_kp_3d_vis": np.ones((2, 3, 17), bool),
            "ball_3d_valid": np.ones(3, bool),
        }
        row = completion(
            store.source["clip_id"], 3, (3, 8), {3: -1, 8: 1}, players_per_side,
            body, fields, reason=reason,
        )
        return {
            **row, "unused_view_points": 0,
            "unused_view_median_px": None, "unused_view_p95_px": None,
        }

    monkeypatch.setattr(scene_cli, "report_clip", complete_scene)
    monkeypatch.setattr(
        scene_cli, "InferenceRecorder", lambda *_a, **_kw: nullcontext()
    )
    monkeypatch.setenv("TENNIS_RUN_ID", "fixture")
    monkeypatch.setenv("TENNIS_GPU_RESOURCE", "fixture")

    def command(phase: str, *clips: str) -> int:
        selected = [value for clip_id in clips for value in ("--clip", clip_id)]
        invoke(
            monkeypatch, "multiview_scene", phase, "--dataset", dataset,
            "--progress", progress, "--tracks", tracks, "--candidates", candidates,
            "--output", output, "--players-per-side", 1, *selected,
        )
        return scene_cli.main()

    def table() -> dict[str, dict[str, str]]:
        with (output / "multiview-completion.csv").open(newline="") as stream:
            return {row["clip_id"]: row for row in csv.DictReader(stream)}

    return command, table, another


def test_a_later_run_of_another_clip_keeps_the_failure(saved_scenes) -> None:
    command, table, another = saved_scenes
    assert command("run", CLIP_ID) == 1  # No tracks were saved for this clip.
    assert "FileNotFoundError" in table()[CLIP_ID]["reason"]

    command("run", another)

    row = table()[CLIP_ID]
    assert row["complete"] == "False"
    assert "FileNotFoundError" in row["reason"]


def test_a_failed_preparation_after_a_run_is_reported(saved_scenes) -> None:
    command, table, another = saved_scenes
    command("run", another)
    assert command("prepare", CLIP_ID) == 1

    assert command("report") == 0

    row = table()[CLIP_ID]
    assert row["complete"] == "False"
    assert "FileNotFoundError" in row["reason"]


def test_an_interrupted_run_is_not_reported_as_the_earlier_scene(
    saved_scenes, monkeypatch: pytest.MonkeyPatch
) -> None:
    command, table, _ = saved_scenes

    def crash(*_args):
        raise MemoryError("simulated stop")

    with monkeypatch.context() as patch:
        patch.setattr(scene_cli, "resolve_dataset_clip", crash)
        with pytest.raises(MemoryError):
            command("run", CLIP_ID)

    assert command("report") == 0
    assert table()[CLIP_ID]["complete"] == "False"
    assert table()[CLIP_ID]["reason"] == "run: unfinished"


def test_a_successful_run_clears_only_the_failure_of_its_clip(
    saved_scenes, monkeypatch: pytest.MonkeyPatch
) -> None:
    command, table, another = saved_scenes
    command("run", CLIP_ID, another)
    assert {row["complete"] for row in table().values()} == {"False"}

    class SavedIndex(scene_cli.StoreReader):
        """Accept the missing tracks whose reader is replaced below."""

        def __init__(self, path: Path) -> None:
            if "tracks" not in path.parts:
                super().__init__(path)

    class Plan:
        def __init__(self, clips) -> None:
            nodes = {"hmr2_features": ("reused", 0.25), "gvhmr": ("executed", 2.5)}
            self.clips = tuple(clips)
            self.seconds = {(c, n): v[1] for c in self.clips for n, v in nodes.items()}
            self.statuses = {(c, n): v[0] for c in self.clips for n, v in nodes.items()}

        def scene_key(self, clip_id: str) -> tuple[str, str]:
            return clip_id, "scene_assembly"

    class Executor:
        def __init__(self, plan: Plan, **_options) -> None:
            self.plan = plan

        def run(self, *, on_clip_complete, **_options) -> None:
            for clip_id in self.plan.clips:
                on_clip_complete(clip_id)

        def output(self, _key):
            return SimpleNamespace(metadata={"status": "ok"})

    people = SimpleNamespace(grouped=SimpleNamespace(identities=np.array([3, 8])))
    frozen = SimpleNamespace(people=people)
    with monkeypatch.context() as patch:
        patch.setattr(scene_cli, "StoreReader", SavedIndex)
        patch.setattr(scene_cli, "read_inputs", lambda *_a, **_kw: (None, frozen))
        patch.setattr(scene_cli, "prepare_store", lambda *_a: None)
        patch.setattr(scene_cli, "make_clip_execution", lambda *_a, **_kw: CLIP_ID)
        patch.setattr(scene_cli, "ExecutionPlan", Plan)
        patch.setattr(scene_cli, "PlanExecutor", Executor)
        assert command("run", CLIP_ID) == 0

    rows = table()
    assert (rows[CLIP_ID]["complete"], rows[CLIP_ID]["seconds"]) == ("True", "2.5")
    assert "FileNotFoundError" in rows[another]["reason"]
