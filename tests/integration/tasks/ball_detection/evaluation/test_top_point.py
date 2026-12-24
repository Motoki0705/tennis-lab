"""Pinned inputs, saved predictions and the two detector sources read back together."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.ball_detection.evaluation.top_point import (
    position_prior,
    saved_candidates,
    scene_detector,
    scoring,
)
from src.tasks.ball_detection.evaluation.top_point.cases import (
    Case,
    load_audit,
    load_cases,
    load_strata,
)
from src.tasks.ball_detection.evaluation.top_point.predictions import (
    PredictionSet,
    TopPoints,
    read_predictions,
    write_predictions,
)
from src.tasks.ball_detection.model_io.candidates import decode_candidates
from src.tasks.ball_detection.model_io.contracts import BallPrediction
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionModule
from src.utils.data.heatmaps import heatmaps_to_argmax
from src.utils.video import VideoWriter
from tests.support.tasks.ball_detection.top_point import (
    CENTRE,
    FRAMES,
    TABLE_FRAMES,
    SmallMatch,
    digest,
    small_match,
    write_json,
)
from tests.unit.tennis_scene.pipeline.config_factories import (
    make_x3d_ball_config,
    materialize_model_weights,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def match(tmp_path: Path) -> SmallMatch:
    return small_match(tmp_path)


@pytest.fixture
def cases(match: SmallMatch) -> tuple[Case, ...]:
    loaded: tuple[Case, ...] = load_cases(match.dataset, match.timeline, "val", pins=match.pins)
    return loaded


def test_only_observed_points_on_the_table_frames_are_loaded(cases, match):
    assert [case.key for case in cases] == [("clip_002", "cam0"), ("clip_002", "cam2")]
    case = cases[0]
    np.testing.assert_array_equal(case.frame, TABLE_FRAMES)
    # Observed source frame 1 is off the 30 Hz axis; frames 2 and 7 are estimated.
    assert case.observed.tolist() == [True, False, True, False, True]
    np.testing.assert_allclose(case.xy[case.observed, 0] - CENTRE[0], [0, 200, 450])
    assert len(load_cases(match.dataset, match.timeline, "train", pins=match.pins)) == 1


def test_changed_inputs_stop_before_scoring(match):
    with pytest.raises(ValueError, match="digest"):
        load_cases(match.dataset, match.timeline, "val", pins=replace(match.pins, dataset_digest="0" * 64))
    with pytest.raises(ValueError, match="Expected 3 val views"):
        load_cases(match.dataset, match.timeline, "val", pins=replace(match.pins, views=(1, 3)))

    # A table with other times, even if its own digests are consistent.
    path = match.timeline / "clip_002-cam0.npz"
    with np.load(path) as data:
        arrays = dict(data)
    np.savez(path, **{**arrays, "pts": arrays["pts"] + 1001})
    manifest = json.loads((match.timeline / "manifest.json").read_text())
    next(r for r in manifest["examples"] if r["file"] == path.name)["sha256"] = digest(path)
    changed = replace(match.pins, timeline_sha256=write_json(match.timeline / "manifest.json", manifest))
    with pytest.raises(ValueError, match="30 Hz input table disagree"):
        load_cases(match.dataset, match.timeline, "val", pins=changed)


def test_strata_and_audit_use_the_same_axis(match, cases):
    labels = load_strata(match.teacher, match.timeline, cases, pins=match.pins)["clip_002", "cam0"]
    assert labels["court_half"].tolist() == ["near", "near", "far", "far", "unknown"]
    # Balls are 0, 200 and 450 px from the wrist; the last frame shows no wrist.
    assert labels["wrist"][[0, 2, 4]].tolist() == ["near_wrist", "flight", "unknown"]
    audit = load_audit(match.audit, cases, pins=match.pins)
    assert (audit.total, audit.off_grid) == (2, 1)
    assert audit.index["clip_002", "cam0"].tolist() == [3]
    np.testing.assert_array_equal(audit.xy["clip_002", "cam0"], [[100, 200]])


def save(match: SmallMatch, cases, name: str, offset: float, *, checkpoint=None, settings=None) -> Path:
    def predict():
        for case in cases:
            xy = np.where(case.observed[:, None], case.xy, 0) + [offset, 0]
            yield case, TopPoints(case.frame, xy.astype(np.float32), np.full(len(xy), 0.5, np.float32),
                                  np.ones(len(xy), bool))

    output: Path = match.dataset.parents[1] / "outputs" / name
    write_predictions(output, predict(), model=name, checkpoint=checkpoint, settings=settings or {}, pins=match.pins)
    return output


def test_saved_predictions_are_scored_and_compared_from_disk(match, cases):
    good, bad = save(match, cases, "good", 10), save(match, cases, "bad", 100)
    a, b = (read_predictions(path, cases, pins=match.pins) for path in (bad, good))
    strata = load_strata(match.teacher, match.timeline, cases, pins=match.pins)
    report = scoring.report(
        b, cases, strata,
        load_audit(match.audit, cases, pins=match.pins), pins=match.pins,
    )
    assert report["overall"]["points"] == 6
    assert report["overall"]["clip_mean"]["median_px"]["value"] == pytest.approx(10, abs=1e-3)
    # The audited frame is not observed, so its prediction is the bare offset.
    assert report["visual_audit"]["overall"]["pooled"]["median_px"] == pytest.approx(np.hypot(90, 200))
    comparison = scoring.compare([a], [b], cases, strata, reference=a, pins=match.pins)["groups"]["overall"]
    assert comparison["difference"]["within_64px"]["value"] == 1
    assert comparison["recovery"]["clip_mean"]["value"] == 1
    assert comparison["recovery_minus_reference"]["value"] == 1
    json.dumps([report, comparison], allow_nan=False)
    with pytest.raises(FileExistsError):
        save(match, cases, "good", 0)


def test_seeds_saved_with_the_scene_settings_are_compared_as_one_detector(match, cases, tmp_path):
    def saved(name: str) -> PredictionSet:
        path = tmp_path / f"{name}.pt"
        path.write_bytes(name.encode())
        weights = FileRef(path, digest(path))
        _, settings = scene_detector.scene_configuration(weights)
        directory = save(match, cases, name, 10, checkpoint=dict(path=str(path), sha256=weights.sha256),
                         settings=settings)
        return read_predictions(directory, cases, pins=match.pins)

    strata = load_strata(match.teacher, match.timeline, cases, pins=match.pins)
    seeds, before = [saved("tuned_s42"), saved("tuned_s43")], saved("original")
    scoring.compare([before], seeds, cases, strata, pins=match.pins)
    with pytest.raises(ValueError, match="candidate: .* differ in model: 'tuned' and 'original'$"):
        scoring.compare([before], [seeds[0], before], cases, strata, pins=match.pins)


def test_predictions_of_uncommitted_code_are_read_with_a_warning(match, cases, caplog):
    directory = save(match, cases, "draft", 0)
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    for uncommitted in (False, True):
        write_json(path, dict(manifest, uncommitted_source=uncommitted, commit="abc123"))
        caplog.clear()
        assert read_predictions(directory, cases, pins=match.pins).manifest["uncommitted_source"] is uncommitted
        messages = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
        assert len(messages) == uncommitted
    assert str(directory) in messages[0] and "abc123" in messages[0]


def test_incomplete_or_altered_predictions_are_refused(match, cases):
    with pytest.raises(ValueError, match="cover the evaluated views"):
        read_predictions(save(match, cases[:1], "partial", 0), cases, pins=match.pins)
    shifted = [replace(case, frame=case.frame + 1) for case in cases]
    directory = save(match, shifted, "shifted", 0)
    with pytest.raises(ValueError, match="30 Hz axis"):
        read_predictions(directory, cases, pins=match.pins)
    directory = save(match, cases, "altered", 0)
    with pytest.raises(ValueError, match="other data"):
        read_predictions(directory, cases, pins=replace(match.pins, dataset_digest="0" * 64))
    (directory / "clip_002-cam2.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        read_predictions(directory, cases, pins=match.pins)


def test_a_failed_producer_leaves_no_partial_directory(match, cases):
    def broken():
        yield next(iter(position_prior.predict(cases, cases)))
        raise RuntimeError("inference stopped")

    output = match.dataset.parents[1] / "outputs/broken"
    with pytest.raises(RuntimeError, match="inference stopped"):
        write_predictions(output, broken(), model="x", checkpoint=None, settings={}, pins=match.pins)
    assert list(output.parent.iterdir()) == []


def saved_store(root: Path, case: Case, *, checkpoint: str) -> dict[str, str]:
    """One camera of the replay store, with only the arrays that are read."""
    clip, node = f"video_000/{case.clip}", f"ball_detection/{case.camera}"
    folder = root / "store" / clip / "components/ball_detection/one"
    folder.mkdir(parents=True)
    xy: np.ndarray = np.zeros((FRAMES, 2, 2), np.float32)
    xy[:, 0, 0] = np.arange(FRAMES)
    arrays = dict(
        a=np.arange(FRAMES), b=xy, c=np.tile(np.array([0.01, 0.0], np.float32), (FRAMES, 1)),
        d=np.tile(np.array([True, False]), (FRAMES, 1)),
    )
    for name, value in arrays.items():
        np.save(folder / f"{name}.npy", value)
    model = dict(path="/ckpt/i935.ckpt", sha256=checkpoint)
    document = dict(
        node=node, status="complete", identity=dict(settings=dict(checkpoint=model)),
        arrays={f"{name}.npy": dict(sha256=digest(folder / f"{name}.npy")) for name in arrays},
        payload=dict(
            camera_id=case.camera, score_semantics="model_score", frame_indices=dict(array="a.npy"),
            evidence=dict(source_size_wh=[1920, 1080], candidate_uv_px=dict(array="b.npy"),
                          candidate_scores=dict(array="c.npy"), candidate_valid=dict(array="d.npy")),
        ),
    )
    reference = dict(path="components/ball_detection/one/ball_detection.json",
                     sha256=write_json(folder / "ball_detection.json", document))
    video = dict(camera_id=case.camera, sha256=case.media_sha256, num_frames=FRAMES)
    replay = write_json(root / "replay-inputs.json", dict(
        config=dict(checkpoint=model, ball_detection={}), clips={clip: dict(source=dict(videos=[video]))},
    ))
    evidence = write_json(root / "verified-evidence/evidence-manifest.json", dict(
        replay_inputs_sha256=replay, clips={clip: dict(components={node: dict(reference=reference)})},
    ))
    return dict(EVIDENCE_SHA256=evidence, REPLAY_SHA256=replay)


def test_saved_i935_candidates_keep_low_scores_and_their_origin(tmp_path, cases, monkeypatch):
    pinned = saved_store(tmp_path / "saved", cases[0], checkpoint="a" * 64)
    for name, value in dict(pinned, CHECKPOINT_SHA256="a" * 64).items():
        monkeypatch.setattr(saved_candidates, name, value)
    source = saved_candidates.SavedCandidates(tmp_path / "saved")
    top = source.read(cases[0])
    assert top.valid.all() and top.xy[:, 0].tolist() == TABLE_FRAMES.tolist()
    np.testing.assert_allclose(top.score, 0.01)
    with pytest.raises(ValueError, match="another view"):
        source.read(replace(cases[0], media_sha256="b" * 64))
    monkeypatch.setattr(saved_candidates, "CHECKPOINT_SHA256", "c" * 64)
    with pytest.raises(ValueError, match="i935"):
        saved_candidates.SavedCandidates(tmp_path / "saved")


def test_scene_detector_keeps_ungated_points_of_the_30_hz_frames(tmp_path, monkeypatch):
    """The real component and reader with a fake network on a 33-frame 1080p video."""
    path = tmp_path / "videos/clip_002/media/cam0.mp4"
    path.parent.mkdir(parents=True)
    with VideoWriter(path, fps=60.0) as writer:
        for _ in range(33):
            writer.write_frame(np.zeros((1080, 1920, 3), np.uint8))

    class Predictor:
        configured_frames = 32

        def predict(self, images, *, candidate_config):
            maps = torch.zeros(1, 32, 180, 320)
            maps[:, torch.arange(32), 90, torch.arange(32)] = 0.01  # far below the 0.5 threshold
            uv, score = heatmaps_to_argmax(maps)
            return BallPrediction(uv, score, maps, decode_candidates(maps, config=candidate_config, subpixel_refine=False))

    config = replace(make_x3d_ball_config(tmp_path), batch_size=1, pin_memory=False)
    materialize_model_weights(BallDetectionModule(config))
    monkeypatch.setattr(BallDetectionModule, "_load_predictor", lambda self: Predictor())
    frame = np.array([0, 2, 31, 32])
    case = Case("clip_002", "cam0", frame, np.full((4, 2), np.nan), digest(path), 33, 60.0)
    ((_, top),) = scene_detector.predict(config, tmp_path / "videos", (case,))
    assert top.valid.all()
    np.testing.assert_allclose(top.score, 0.01)
    # Windows start at 0 and 1; frame 31 is nearer the centre of neither, so the later one owns it.
    np.testing.assert_allclose(top.xy[:, 0], np.array([0, 2, 30, 31]) / 319 * 1919, rtol=1e-5)
    np.testing.assert_allclose(top.xy[:, 1], 90 / 179 * 1079, rtol=1e-5)
    with pytest.raises(ValueError, match="SHA-256"):
        list(scene_detector.predict(config, tmp_path / "videos", (replace(case, media_sha256="0" * 64),)))


def test_scene_configuration_is_the_pipeline_contract_for_one_checkpoint(tmp_path):
    path = tmp_path / "scene.pt"
    path.write_bytes(b"weights")
    detector, settings = scene_detector.scene_configuration(FileRef(path, digest(path)))
    assert detector.checkpoint == path and detector.model_type == "x3d_csn_dpt"
    assert (detector.num_frames, detector.window_stride, detector.image_size) == (32, 16, (720, 1280))
    assert (detector.device, detector.precision) == ("cuda", "bf16")
    assert settings["ball_detection"]["checkpoint"] == "scene.pt"
    with pytest.raises(ValueError, match="SHA-256"):
        scene_detector.scene_configuration(FileRef(path, "0" * 64))
