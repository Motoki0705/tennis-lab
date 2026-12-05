import numpy as np
import pytest

from src.tennis_scene.evaluation.ball3d.baseline import baseline_from_bundle
from src.tennis_scene.evaluation.ball3d.bundle import create_bundle, load_bundle
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from tests.support.ball3d_evaluation import court_diagnostics, make_inputs, make_store


def _bundle(tmp_path):
    inputs = make_inputs()
    store = make_store(tmp_path / "store", inputs)
    bundle = create_bundle(
        store.root,
        tmp_path / "bundle",
        clip_id=inputs.clip_id,
        source_code_commit="a" * 40,
        source_code_evidence="Synthetic contract fixture, never real-clip GT",
    )
    return inputs, bundle


def test_fixed_bundle_preserves_observations_and_baseline(tmp_path):
    expected, bundle = _bundle(tmp_path)
    assert bundle.inputs.camera_ids == ("right", "near", "far")
    assert (
        bundle.source.clip_id == "historical_fixture_id"
    )  # Original source is not relabelled.
    for before, after in zip(expected.views, bundle.inputs.views, strict=True):
        np.testing.assert_array_equal(after.detections.uv_px, before.detections.uv_px)
        assert not after.detections.evidence.heatmaps.flags.writeable
        np.testing.assert_array_equal(after.court.frame_indices, [0])
        for court_field in (
            "keypoints_px",
            "scores",
            "valid",
            "selected_for_homography",
        ):
            np.testing.assert_array_equal(
                getattr(after.court, court_field), getattr(before.court, court_field)
            )
            assert not getattr(after.court, court_field).flags.writeable
        np.testing.assert_array_equal(
            after.court.require_lines().uv_px, before.court.require_lines().uv_px
        )
    np.testing.assert_array_equal(
        bundle.inputs.views[1].court.keypoints_px[0, 0], [68.25, 79.5]
    )
    assert np.flatnonzero(
        bundle.inputs.views[1].court.selected_for_homography[0]
    ).tolist() == [0, 3, 13]
    np.testing.assert_array_equal(
        bundle.inputs.views[0].points.observed, [True, False, True, True]
    )
    np.testing.assert_array_equal(
        bundle.inputs.views[2].points.observed, [True, True, True, False]
    )
    result = baseline_from_bundle(bundle)(bundle.inputs)
    assert result.valid.all()
    np.testing.assert_allclose(
        result.positions,
        [[1.0, 2.0, 1.0], [1.1, 1.8, 1.05], [1.2, 1.6, 1.1], [1.3, 1.4, 1.15]],
        atol=2e-6,
    )
    np.testing.assert_array_equal(
        result.positions, bundle.baseline_reference.ball.trajectory.positions
    )


@pytest.mark.parametrize("mutation", ["checksum", "camera", "extra_annotation"])
def test_bundle_rejects_file_corruption_camera_reordering_and_undeclared_labels(
    tmp_path, mutation
):
    _, bundle = _bundle(tmp_path)
    root = tmp_path / "bundle"
    if mutation == "checksum":
        next(root.rglob("*.npy")).write_bytes(b"corrupt")
    elif mutation == "extra_annotation":
        (root / "annotations.json").write_text('{"ball": [1, 2, 3]}')
    else:
        manifest = dict(bundle.manifest)
        manifest["camera_ids"] = ["far", "near", "right"]
        write_json_atomic(root / "bundle.json", manifest)
        (root / "bundle.sha256").write_text(dual_sha256(root / "bundle.json") + "\n")
    with pytest.raises(ValueError, match="checksum|camera axis|undeclared"):
        load_bundle(root)


def test_annotation_origin_in_a_valid_checksummed_store_cannot_become_method_input(
    tmp_path,
):
    inputs = make_inputs()
    store = make_store(tmp_path / "store", inputs, detector_origin="annotation")
    with pytest.raises(ValueError, match="Annotation/imported"):
        create_bundle(
            store.root,
            tmp_path / "bundle",
            clip_id=inputs.clip_id,
            source_code_commit="a" * 40,
            source_code_evidence="Synthetic leakage contract",
        )


@pytest.mark.parametrize(
    "mutation", ["missing_raw_scores", "camera_order", "source_frame"]
)
def test_bundle_rejects_checksummed_court_observation_provenance_errors(
    tmp_path, mutation
):
    inputs = make_inputs()
    doc = court_diagnostics(inputs)
    if mutation == "missing_raw_scores":
        del doc["cameras"][1]["frames"][0]["raw_scores"]
    elif mutation == "camera_order":
        doc["cameras"] = list(reversed(doc["cameras"]))
    else:
        doc["cameras"][1]["frames"][0]["frame_index"] = 1
    store = make_store(tmp_path / "store", inputs, court_diagnostics_override=doc)
    with pytest.raises(ValueError, match="raw court"):
        create_bundle(
            store.root,
            tmp_path / "bundle",
            clip_id=inputs.clip_id,
            source_code_commit="a" * 40,
            source_code_evidence="Court provenance fault injection",
        )
