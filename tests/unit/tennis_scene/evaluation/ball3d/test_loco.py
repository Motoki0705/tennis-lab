from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.evaluation.ball3d.loco import (
    BallCandidatePool,
    FixedCourtGeometry,
    LocoMethodInput,
    LocoRun,
    ModelBallView,
    ModelEvidence,
    SelectedBall2D,
    load_loco_evidence,
    load_loco_run,
    raw_argmax,
    run_loco,
    save_loco_evidence,
    save_loco_run,
)
from src.tennis_scene.evaluation.ball3d.loco_geometry import (
    GeometryClip,
    GeometryInventory,
    load_geometry_inventory,
)
from src.tennis_scene.evaluation.ball3d.loco_reference import (
    AUDIT_REFERENCE,
    EVENT_KINDS,
    Ball2DReference,
    EventReference,
)
from src.tennis_scene.evaluation.ball3d.loco_scoring import (
    ClipScore,
    paired_bootstrap,
    paired_loco_summary,
    score_loco,
    score_rule_events,
    summarize_cohort,
)
from src.tennis_scene.evaluation.ball3d.storage import save_typed
from src.tennis_scene.ground_truth.contracts import ReferenceIdentity
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.utils.geometry.triangulation import PinholeCamera
from tests.support.ball3d_evaluation import make_inputs

CODE = "a" * 40
PLAYER_SIDE = {"evidence": "player"}


def make_clip(
    *,
    frames: int = 22,
    size: tuple[int, int] = (960, 540),
    clip_id: str = "video_000/clip_000",
    player_side_sha256: str = document_digest(PLAYER_SIDE),
) -> tuple[FixedCourtGeometry, tuple[ModelBallView, ...], NDArray[np.float32]]:
    ids = ("north", "gallery", "east", "south")
    identity = ReferenceIdentity(
        clip_id,
        ids,
        frames,
        50.0,
        size,
        {c: str(i + 1) * 64 for i, c in enumerate(ids)},
    )
    centers = [(0, 0), (4, -1), (-1, 5), (-5, -2)]
    cameras, views = [], []
    for i, ((x, y), camera_id) in enumerate(zip(centers, ids, strict=True)):
        f = 100.0 + i * 19
        cam = PinholeCamera(
            camera_id,
            np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]]),
            np.eye(3),
            np.array([-x, -y, 9.0]),
        )
        # World position (0,0,1) at a depth of 10 m in each camera.
        pixel = np.array(
            [size[0] / 2 - f * x / 10, size[1] / 2 - f * y / 10], np.float32
        )
        views.append(
            ModelBallView(
                camera_id,
                np.repeat(pixel[None], frames, axis=0),
                np.ones(frames, bool),
                np.full(frames, 0.8, np.float32),
            )
        )
        cameras.append(cam.half_turned(i >= 2))
    geometry = FixedCourtGeometry(
        identity,
        tuple(cameras),
        ids[0],
        (False, False, True, True),
        "b" * 64,
        "c" * 64,
        "d" * 64,
        player_side_sha256,
    )
    return (
        geometry,
        tuple(views),
        np.repeat(np.array([[0, 0, 1]], np.float32), frames, axis=0),
    )


def pin_views(
    directory: Path, geometry: FixedCourtGeometry, views: tuple[ModelBallView, ...]
) -> ModelEvidence:
    checksum = save_loco_evidence(
        directory, geometry.identity, views, checkpoint_sha256="f" * 64
    )
    return load_loco_evidence(directory, expected_sha256=checksum)


def _inventory(*geometries: FixedCourtGeometry) -> GeometryInventory:
    rows = {
        f"video_000/clip_{i:03}": GeometryClip(split, None, "missing_calibration")
        for i, split in enumerate(["val"] * 11 + ["train"] * 47 + ["test"] * 11)
    }
    for geometry in geometries:
        clip = geometry.identity.clip_id
        rows[clip] = GeometryClip(rows[clip].split, geometry, None)
    return GeometryInventory(
        "e" * 64,
        geometries[0].court_sha256,
        geometries[0].drift_sha256,
        PLAYER_SIDE,
        rows,
    )


def test_fourfold_callback_and_geometry_are_invariant_to_heldout_evidence_and_labels(
    tmp_path: Path,
) -> None:
    geometry, model_views, xyz = make_clip(size=(320, 240))
    heatmaps = make_inputs(geometry.identity.num_frames).views[0].detections.evidence
    assert heatmaps is not None
    views = tuple(replace(view, heatmaps=heatmaps) for view in model_views)
    baseline = pin_views(tmp_path / "ordinary", geometry, views)
    seen: list[LocoMethodInput] = []

    def factory():
        used = False

        def select(inputs: LocoMethodInput) -> tuple[SelectedBall2D, ...]:
            nonlocal used
            assert not used
            used = True
            seen.append(inputs)
            rows: tuple[SelectedBall2D, ...] = raw_argmax(inputs)
            if any(
                v.detector.heatmaps is not None
                and v.detector.heatmaps.heatmaps[0, 0, 0] > 0.9
                for v in inputs.views
            ):
                return tuple(
                    replace(v, observed=np.zeros_like(v.observed)) for v in rows
                )
            return rows

        return select

    before = run_loco(
        geometry,
        baseline,
        factory,
        method="fixture",
        method_config={},
        code_commit=CODE,
    )
    ids = geometry.identity.camera_ids
    assert [{f.name for f in fields(inputs)} for inputs in seen] == [
        {"clip_id", "source_size_wh", "fps", "frame_indices", "views"}
    ] * 5
    assert seen[0].views[2].camera.rotation.tolist() == np.eye(3).tolist()
    assert [tuple(row.camera.camera_id for row in inputs.views) for inputs in seen] == [
        ids,
        ids[1:],
        (ids[0], *ids[2:]),
        (*ids[:2], ids[3]),
        ids[:3],
    ]
    assert all(fold.result.valid.all() for fold in before.folds)
    for fold in before.folds:
        np.testing.assert_allclose(fold.result.positions, xyz, atol=1e-5)

    target = np.stack([v.raw_uv_px for v in views]).astype(np.float64)
    visible = np.ones(target.shape[:2], bool)
    reference = Ball2DReference(
        geometry.identity,
        AUDIT_REFERENCE,
        "1" * 64,
        target,
        {"observed": visible},
        ~visible,
    )
    good = score_loco(geometry, baseline, before, reference)
    manifest = save_loco_run(tmp_path / "run", before)
    reloaded = load_loco_run(tmp_path / "run", expected_sha256=manifest)
    np.testing.assert_array_equal(
        reloaded.folds[3].result.positions, before.folds[3].result.positions
    )
    with pytest.raises(ValueError, match="checksum"):
        load_loco_run(tmp_path / "run", expected_sha256="0" * 64)

    changed_heatmaps = heatmaps.heatmaps.copy()
    changed_heatmaps[0, 0, 0] = 0.99
    for i, camera in enumerate(ids):
        changed_views = list(views)
        changed_views[i] = replace(
            views[i],
            raw_uv_px=views[i].raw_uv_px + np.float32(10),
            heatmaps=replace(heatmaps, heatmaps=changed_heatmaps),
        )
        modified = pin_views(
            tmp_path / f"switch_{camera}", geometry, tuple(changed_views)
        )
        after = run_loco(
            geometry,
            modified,
            factory,
            method="fixture",
            method_config={},
            code_commit=CODE,
        )
        unchanged = after.folds[i + 1]
        original = before.folds[i + 1]
        assert modified.manifest_sha256 != baseline.manifest_sha256
        assert unchanged.input_camera_sha256 == original.input_camera_sha256
        for old, new in zip(seen[i + 1].views, seen[-5 + i + 1].views, strict=True):
            assert not new.detector.raw_uv_px.flags.writeable
            assert (
                new.detector.heatmaps is not None and old.detector.heatmaps is not None
            )
            np.testing.assert_array_equal(
                old.detector.raw_uv_px, new.detector.raw_uv_px
            )
            np.testing.assert_array_equal(
                old.detector.heatmaps.heatmaps, new.detector.heatmaps.heatmaps
            )
        np.testing.assert_array_equal(
            unchanged.result.positions, original.result.positions
        )
        np.testing.assert_array_equal(
            unchanged.result.used_views, original.result.used_views
        )
        assert all(
            not fold.result.valid.any() for fold in after.folds if fold is not unchanged
        )
        new_target = target.copy()
        new_target[i, :, 0] += 9
        changed_reference = replace(reference, uv_px=new_target, sha256="2" * 64)
        changed_score = score_loco(geometry, modified, after, changed_reference)
        assert changed_score.loco_error_px[i].mean() == pytest.approx(9, abs=1e-5)
        assert good.loco_error_px[i].max() < 1e-5
        with pytest.raises(ValueError, match="pins"):
            score_loco(geometry, modified, before, reference)


def test_2d_and_loco_counts_use_fixed_reference_masks_and_pixel_rules(
    tmp_path: Path,
) -> None:
    geometry, model_views, xyz = make_clip()
    ids = geometry.identity.camera_ids
    target = np.stack([v.raw_uv_px for v in model_views]).astype(np.float64)
    target[0, 4:6, 0] += [10, 11]

    raw_pixels = target[0].astype(np.float32)
    raw_pixels[[0, 4, 5], 0] += [12, 11, 25]
    raw_mask: NDArray[np.bool_] = np.ones(len(xyz), bool)
    raw_mask[3] = False
    proposals: NDArray[np.float32] = np.zeros((len(xyz), 8, 2), np.float32)
    proposals[:, 0] = raw_pixels
    proposals[[0, 3, 4, 5], 1] = target[0, [0, 3, 4, 5]]
    available = np.zeros(proposals.shape[:2], bool)
    available[:, 0] = True
    available[[0, 3, 4, 5], 1] = True
    eligible = available.copy()
    eligible[~raw_mask] = False
    eligible[5, 1] = False
    view = replace(
        model_views[0],
        raw_uv_px=raw_pixels,
        raw_valid=raw_mask,
        candidates=BallCandidatePool(proposals, available, eligible),
    )
    evidence = pin_views(tmp_path / "evidence", geometry, (view, *model_views[1:]))
    run = run_loco(
        geometry,
        evidence,
        lambda: raw_argmax,
        method="baseline",
        method_config={},
        code_commit=CODE,
    )

    readout = target[0].astype(np.float32)
    readout[[2, 3, 4, 5], 0] += [4, 12, 11, 25]
    before_loess = readout.copy()
    before_loess[2] = target[0, 2]
    observed: NDArray[np.bool_] = np.ones(len(xyz), bool)
    observed[1] = False
    full = run.folds[0]
    changed = SelectedBall2D(
        ids[0], readout, observed, view.raw_confidence, before_loess
    )
    other_views = tuple(
        replace(row, before_loess_uv_px=row.uv_px) for row in full.selected[1:]
    )
    all_used = full.result.used_views.copy()
    all_used[0, 1] = False
    full = replace(
        full,
        selected=(changed, *other_views),
        result=replace(full.result, used_views=all_used),
    )

    first = run.folds[1]
    valid: NDArray[np.bool_] = np.ones(len(xyz), bool)
    valid[0] = False
    positions = xyz.copy()
    positions[0] = 0
    positions[1, 2] = -20  # Behind the held-out pinhole.
    positions[2, 0] = 1000  # Positive depth, outside the source image.
    used = np.broadcast_to(valid, (3, len(xyz))).copy()
    first = replace(
        first,
        result=replace(first.result, positions=positions, valid=valid, used_views=used),
    )
    run = replace(run, folds=(full, first, *run.folds[2:]))
    present = np.zeros(target.shape[:2], bool)
    present[0, :7] = True
    absent = np.zeros_like(present)
    absent[0, 7] = True
    reference = Ball2DReference(
        geometry.identity,
        AUDIT_REFERENCE,
        "1" * 64,
        target,
        {"observed": present},
        absent,
    )
    coverage: NDArray[np.bool_] = np.ones(len(xyz), bool)
    coverage[1] = False
    events = EventReference(
        geometry.identity,
        "2" * 64,
        coverage,
        {
            "shot": np.array([3]),
            "bounce": np.array([9]),
            "net": np.array([18]),
        },
    )
    score = score_loco(geometry, evidence, run, reference, events)
    observed_stats = score.report["strata"]["observed"]
    all_stats = observed_stats["scopes"]["all_frames"]
    selected = all_stats["readouts_2d"]["selected"]
    assert [selected[key] for key in ("tp", "fp", "fn", "eligible", "positives")] == [
        2,
        5,
        5,
        8,
        7,
    ]
    for key in ("recovery_rate", "false_rejection_rate", "regression_rate"):
        assert selected[key] == pytest.approx(1 / 3)
    assert selected["scored_output_rate"] == pytest.approx(7 / 8)
    assert selected["output_rate"] == pytest.approx(87 / 88)
    assert all_stats["readouts_2d"]["before_loess"]["tp"] == 3
    raw_gross = all_stats["readouts_2d"]["raw"]["gross_error"]
    assert raw_gross[20] == {
        "source_threshold_px": 10.0,
        "count": 3,
        "measured": 6,
        "rate": 0.5,
        "single_frames": 1,
        "continuous_frames": 2,
        "single_runs": 1,
        "continuous_runs": 1,
    }
    assert raw_gross[40]["count"] == 1
    assert selected["gross_error"][10]["count"] == 3
    oracle = observed_stats["candidate_oracle"]
    assert oracle["top1_after"] == {"hits": 3, "eligible": 7, "rate": 3 / 7}
    assert oracle["top8_before"] == {"hits": 7, "eligible": 7, "rate": 1.0}
    assert oracle["top8_after"]["hits"] == 5
    assert oracle["raw_wrong_top8_after"] == {"hits": 2, "eligible": 3, "rate": 2 / 3}

    loco = all_stats["loco"]
    assert [
        loco[k]
        for k in (
            "eligible",
            "no_3d",
            "invalid_projection",
            "above_threshold",
            "failures",
        )
    ] == [7, 1, 2, 1, 4]
    assert loco["failure_rate"] == loco["coverage"] == pytest.approx(4 / 7)
    assert loco["error_px"]["median"] == 5.0
    assert loco["error_px"]["p90"] == pytest.approx(10.7)
    assert loco["error_px"]["p95"] == pytest.approx(10.85)
    assert observed_stats["scopes"]["shot"]["loco"]["eligible"] == 6
    assert observed_stats["scopes"]["bounce"]["loco"]["eligible"] == 1
    assert observed_stats["scopes"]["net"]["loco"]["failure_rate"] is None
    assert observed_stats["scopes"]["away"]["loco"]["error_px"]["median"] is None

    candidate_results = first.result.valid.copy()
    candidate_results[[0, 6]] = [True, False]
    candidate_position = positions.copy()
    candidate_position[[0, 6]] = [(0, 0, 1), (0, 0, 0)]
    candidate_first = replace(
        first,
        result=replace(
            first.result,
            valid=candidate_results,
            positions=candidate_position,
            used_views=np.broadcast_to(
                candidate_results, first.result.used_views.shape
            ).copy(),
        ),
    )
    candidate_run = replace(
        run, method="variant", folds=(full, candidate_first, *run.folds[2:])
    )
    candidate = score_loco(geometry, evidence, candidate_run, reference, events)
    inventory = _inventory(geometry)
    paired = paired_loco_summary([score], [candidate], inventory, split="val")
    assert [paired[label]["count"] for label in ("common", "recovered", "lost")] == [
        3,
        1,
        1,
    ]
    assert paired["common"]["baseline_px"]["p95"] == pytest.approx(10.9)
    assert paired["recovered"]["baseline_px"]["median"] is None
    assert paired["recovered"]["candidate_px"]["median"] == 0
    assert paired["failure_to_success"] == paired["success_to_failure"] == 1
    assert paired_bootstrap([score], [candidate], inventory, split="val", resamples=30)[
        "candidate_minus_baseline"
    ]["loco_failure_rate"] == {
        "delta": 0.0,
        "interval_95": [0.0, 0.0],
        "valid_resamples": 30,
    }


def _run_raw(geometry: FixedCourtGeometry, evidence: ModelEvidence) -> LocoRun:
    return run_loco(
        geometry,
        evidence,
        lambda: raw_argmax,
        method="raw",
        method_config={},
        code_commit=CODE,
    )


def _score_raw(geometry: FixedCourtGeometry, evidence: ModelEvidence) -> ClipScore:
    target = np.stack([v.raw_uv_px for v in evidence.views]).astype(np.float64)
    present = np.ones(target.shape[:2], bool)
    return score_loco(
        geometry,
        evidence,
        _run_raw(geometry, evidence),
        Ball2DReference(
            geometry.identity,
            AUDIT_REFERENCE,
            "1" * 64,
            target,
            {"observed": present},
            ~present,
        ),
    )


def test_2d_scoring_uses_native_image_bounds_before_and_after_loess(
    tmp_path: Path,
) -> None:
    geometry, views, _ = make_clip(frames=10, size=(320, 240))
    # Each row holds the reference, before-LOESS and after-LOESS coordinates.
    samples = np.array(
        [
            ((1, 120), (0, 120), (-1, 120)),
            ((1, 120), (-0.25, 120), (0, 120)),
            ((318, 120), (320, 120), (319.75, 120)),
            ((318, 120), (319.75, 120), (320, 120)),
            ((120, 1), (120, -0.25), (120, 0)),
            ((120, 238), (120, 240), (120, 239.75)),
            ((120, 238), (120, 239.75), (120, 240.25)),
            ((160, 120), (160, 120), (180, 120)),
            ((160, 120), (160, 120), (0, -1)),  # Confirmed absent.
            ((160, 120), (0, -1), (0, -1)),  # Unreported coordinates.
        ],
        np.float32,
    )
    target = np.stack([view.raw_uv_px for view in views]).astype(np.float64)
    target[0] = samples[:, 0]
    raw = samples[:, 0].copy()
    raw[0] = (12, 120)
    pool_pixels: NDArray[np.float32] = np.zeros((len(raw), 8, 2), np.float32)
    pool_pixels[:, 0] = raw
    pool_pixels[[0, 2], 1] = [(0, 120), (319.75, 120)]
    available = np.zeros(pool_pixels.shape[:2], bool)
    available[:, 0] = True
    available[[0, 2], 1] = True
    pool = BallCandidatePool(pool_pixels, available, available)
    view = replace(views[0], raw_uv_px=raw, candidates=pool)
    evidence = pin_views(tmp_path / "evidence", geometry, (view, *views[1:]))

    before, after = samples[:, 1], samples[:, 2]
    observed = np.array([True] * 9 + [False])

    def select(inputs: LocoMethodInput) -> tuple[SelectedBall2D, ...]:
        return tuple(
            replace(row, uv_px=after, observed=observed, before_loess_uv_px=before)
            if row.camera_id == view.camera_id
            else replace(row, before_loess_uv_px=row.uv_px)
            for row in raw_argmax(inputs)
        )

    run = run_loco(
        geometry,
        evidence,
        lambda: select,
        method="boundary",
        method_config={},
        code_commit=CODE,
    )
    present = np.zeros(target.shape[:2], bool)
    present[0, :8] = True
    absent = np.zeros_like(present)
    absent[0, 8] = True
    reference = Ball2DReference(
        geometry.identity,
        AUDIT_REFERENCE,
        "1" * 64,
        target,
        {"observed": present},
        absent,
    )
    events = EventReference(
        geometry.identity,
        "2" * 64,
        np.ones(len(raw), bool),
        {
            "shot": np.array([0]),
            "bounce": np.empty(0, np.int64),
            "net": np.empty(0, np.int64),
        },
    )
    score = score_loco(geometry, evidence, run, reference, events)
    np.testing.assert_array_equal(
        score.readouts["selected"][1][0],
        [False, True, True, False, True, True, False, True, False, False],
    )
    np.testing.assert_array_equal(
        score.readouts["before_loess"][1][0],
        [True, False, False, True, False, False, True, True, True, False],
    )
    stratum = score.report["strata"]["observed"]
    counts = stratum["scopes"]["all_frames"]["readouts_2d"]
    keys = (
        "tp",
        "fp",
        "fn",
        "outputs",
        "present_missing",
        "recovered",
        "false_rejected",
        "regressed",
        "out_of_frame",
    )
    assert [counts["selected"][key] for key in keys] == [4, 1, 4, 5, 3, 0, 2, 1, 4]
    assert [counts["before_loess"][key] for key in keys] == [4, 1, 4, 5, 4, 1, 4, 0, 4]
    assert counts["selected"]["output_rate"] == pytest.approx(35 / 40)
    assert counts["selected"]["recovery_rate"] == 0.0
    assert counts["before_loess"]["recovery_rate"] == 1.0
    shot = stratum["scopes"]["shot"]["readouts_2d"]
    assert shot["selected"]["out_of_frame"] == shot["before_loess"]["out_of_frame"] == 2
    assert stratum["candidate_oracle"]["top8_after"] == {
        "hits": 8,
        "eligible": 8,
        "rate": 1.0,
    }
    pooled = summarize_cohort([score], _inventory(geometry), split="val")
    assert pooled["readouts_2d"]["selected"]["out_of_frame"] == 4
    assert pooled["readouts_2d"]["selected"]["distance_px"]["count"] == 5

    off_image = pool.uv_px.copy()
    off_image[2, 1, 0] = 320
    invalid = replace(view, candidates=replace(pool, uv_px=off_image))
    with pytest.raises(ValueError, match="valid candidate is outside the source image"):
        invalid.validate_for(geometry.identity, view.camera_id)


def test_paired_bootstrap_resamples_whole_clips_with_their_support(
    tmp_path: Path,
) -> None:
    def missing(inputs: LocoMethodInput) -> tuple[SelectedBall2D, ...]:
        return tuple(
            replace(view, observed=np.zeros_like(view.observed))
            for view in raw_argmax(inputs)
        )

    baseline, candidate, geometries = [], [], []
    for i, frames in enumerate((6, 12)):
        geometry, views, _ = make_clip(frames=frames, clip_id=f"video_000/clip_{i:03}")
        geometries.append(geometry)
        evidence = pin_views(tmp_path / str(i), geometry, views)
        target = np.stack([v.raw_uv_px for v in views]).astype(np.float64)
        visible = np.ones(target.shape[:2], bool)
        reference = Ball2DReference(
            geometry.identity,
            AUDIT_REFERENCE,
            "1" * 64,
            target,
            {"observed": visible},
            ~visible,
        )
        truth = _run_raw(geometry, evidence)
        gaps = run_loco(
            geometry,
            evidence,
            lambda: missing,
            method="missing",
            method_config={},
            code_commit=CODE,
        )
        left, right = (gaps, truth) if i == 0 else (truth, gaps)
        baseline.append(
            score_loco(geometry, evidence, replace(left, method="baseline"), reference)
        )
        candidate.append(
            score_loco(geometry, evidence, replace(right, method="variant"), reference)
        )
    inventory = _inventory(*geometries)
    metrics = paired_bootstrap(
        baseline, candidate[::-1], inventory, split="val", resamples=100
    )["candidate_minus_baseline"]
    assert metrics["loco_failure_rate"]["delta"] == pytest.approx(1 / 3)
    assert metrics["loco_failure_rate"]["interval_95"] == [-1.0, 1.0]
    assert metrics["loco_coverage"]["delta"] == pytest.approx(-1 / 3)
    different_config = replace(
        candidate[1], run=replace(candidate[1].run, method_config={"different": True})
    )
    with pytest.raises(ValueError, match="common method settings"):
        paired_bootstrap(
            baseline, [candidate[0], different_config], inventory, split="val"
        )


@pytest.fixture(scope="module")
def fixed_split_scores(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[GeometryInventory, tuple[ClipScore, ...]]:
    root = tmp_path_factory.mktemp("fixed-split")
    geometries, scores = [], []
    for i in (58, 59, 0):
        geometry, views, _ = make_clip(frames=6, clip_id=f"video_000/clip_{i:03}")
        geometries.append(geometry)
        scores.append(_score_raw(geometry, pin_views(root / str(i), geometry, views)))
    return _inventory(*geometries), tuple(scores)


@pytest.mark.parametrize(
    "compare", (paired_loco_summary, paired_bootstrap), ids=("summary", "bootstrap")
)
@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((0,), (0,)),
        ((0, 1), (0,)),
        ((0, 1, 2), (0, 1, 2)),
        ((0, 2), (0, 2)),
    ],
    ids=("both-missing", "one-missing", "extra-clip", "wrong-clip-same-size"),
)
def test_paired_aggregation_requires_the_full_qualified_split(
    fixed_split_scores: tuple[GeometryInventory, tuple[ClipScore, ...]],
    compare: Callable[..., object],
    left: tuple[int, ...],
    right: tuple[int, ...],
) -> None:
    inventory, scores = fixed_split_scores
    # The first two clips qualify for test. The third is from val.
    with pytest.raises(
        ValueError, match="each geometry-qualified clip in the fixed split"
    ):
        compare(
            [scores[i] for i in left],
            [scores[i] for i in right],
            inventory,
            split="test",
        )


def test_split_receipt_keeps_failed_clips_and_rejects_omitted_results(
    tmp_path: Path,
) -> None:
    geometry, views, _ = make_clip()
    evidence = pin_views(tmp_path / "evidence", geometry, views)
    score = _score_raw(geometry, evidence)
    inventory = _inventory(geometry)
    sha = save_typed(
        tmp_path / "inventory",
        inventory,
        GeometryInventory,
        schema="tennis_lab_ball_loco_geometry.v1",
    )
    loaded = load_geometry_inventory(tmp_path / "inventory", expected_sha256=sha)
    assert loaded.summary()["available"] == 1
    assert len(loaded.summary()["failures"]) == 68
    report = summarize_cohort([score], loaded, split="val")
    assert report["total_clips"] == 11 and report["qualified_clips"] == 1
    assert len(report["geometry_failures"]) == 10
    assert report["loco"]["eligible"] == 88 and report["loco"]["failure_rate"] == 0
    assert report["readouts_2d"]["selected"]["f1"] == 1
    assert report["candidate_oracle"]["top8_after"]["rate"] is None
    assert summarize_cohort([], loaded, split="test")["loco"]["coverage"] is None
    assert paired_loco_summary([], [], loaded, split="test")["eligible"] == 0
    assert paired_bootstrap([], [], loaded, split="test")["clips"] == 0
    with pytest.raises(ValueError, match="each geometry-qualified clip"):
        summarize_cohort([], loaded, split="val")


def test_rule_scoring_reuses_classwise_one_to_one_matching_and_coverage() -> None:
    geometry, _, _ = make_clip()
    coverage = np.ones(geometry.identity.num_frames, bool)
    coverage[2] = False
    events = EventReference(
        geometry.identity,
        "1" * 64,
        coverage,
        {
            "shot": np.array([6, 8]),
            "bounce": np.array([11]),
            "net": np.array([], np.int64),
        },
    )
    predictions = {
        "shot": np.array([2, 7, 8]),
        "bounce": np.array([], np.int64),
        "net": np.array([14]),
    }
    report = score_rule_events({geometry.identity.clip_id: predictions}, [events])
    assert set(report) == set(EVENT_KINDS)
    assert report["shot"]["matched"] == 2 and report["shot"]["predicted"] == 2
    assert report["shot"]["mean_abs_offset_s"] == pytest.approx(0.01)
    assert report["bounce"]["recall"] == 0 and report["bounce"]["precision"] is None
    assert report["net"]["precision"] == 0 and report["net"]["recall"] is None
