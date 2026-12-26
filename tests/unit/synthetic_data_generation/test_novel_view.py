"""Prevent leakage of validation targets and changes in camera convention."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.synthetic_data_generation.novel_view.prepare import (
    check_pair,
    pixel_intrinsics,
    project,
)


def test_resize_keeps_pixel_center_and_positive_camera_motion_moves_court_left() -> (
    None
):
    # Source pixel (4,2) is the centre of a 9x5 image. A 2x resize maps
    # this centre to (9,5) in corner coordinates, (8.5,4.5) in pixel indices.
    k = pixel_intrinsics([6, 0, 4, 0, 3, 2, 0, 0, 1], (9, 5), (18, 10))
    camera = np.eye(4)
    camera[0, 3] = 2
    xy, z = project(np.array([[0.0, 1.0, 4.0], [2.0, 0.0, -1.0]]), camera, k)
    np.testing.assert_allclose(z, [4.0, -1.0])
    np.testing.assert_allclose(xy, [[2.5, 6.0], [8.5, 4.5]])


def test_bad_rotation_is_not_used_as_a_camera() -> None:
    reflected = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="rigid"):
        project(np.array([[1.0, 2.0, 3.0]]), reflected, np.eye(3))


def test_pair_must_be_same_target_and_distinct_validation_images() -> None:
    binding = {
        "court_instance_id": "court-a",
        "scene_from_court": np.eye(4).ravel().tolist(),
    }
    first = {
        "target_court": {"binding": binding},
        "sample_id": "a",
        "split": "validation",
    }
    second = {**first, "sample_id": "b"}
    check_pair(first, second)
    with pytest.raises(ValueError, match="validation"):
        check_pair(first, {**second, "split": "test"})
    with pytest.raises(ValueError, match="distinct"):
        check_pair(first, first)
    with pytest.raises(ValueError, match="court"):
        check_pair(
            first,
            {
                **second,
                "target_court": {
                    "binding": {**binding, "court_instance_id": "court-b"}
                },
            },
        )


def test_ray_moment_distinguishes_translation_from_rotation() -> None:
    import torch

    from src.synthetic_data_generation.novel_view.camera_check import ray_samples

    poses = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    poses[0, 0, 3] = 4
    poses[1, 0, 3] = 6
    k = torch.tensor(
        [[2.0, 0.0, 1.0], [0.0, 3.0, 2.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    ).repeat(2, 1, 1)
    grid = ray_samples(
        poses, k, torch.tensor([[1.0, 2.0], [1.0, 5.0]], dtype=torch.float64)
    )
    torch.testing.assert_close(
        grid[1, 0], torch.tensor([0.0, 0.0, 1.0, 0.0, -2.0, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        grid[0, 1],
        torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64) / 2**0.5,
    )


def test_seva_single_reference_keeps_relative_distance_and_masks_target(
    tmp_path: Path,
) -> None:
    from PIL import Image

    from src.synthetic_data_generation.novel_view.seva_run import inputs_for_seva

    source = np.eye(4)
    target = np.eye(4)
    target[:3, 3] = [3, 4, 0]
    k = [[512, 0, 512], [0, 144, 288], [0, 0, 1]]
    ref = {"image": "reference.png", "K": k, "c2w": source.tolist(), "near_depth": 20}
    dest = {"K": k, "c2w": target.tolist(), "size": [1024, 576]}
    spec = {"convention": "opencv", "contexts": [ref], "targets": [dest]}
    Image.new("RGB", (1024, 576), "red").save(tmp_path / "reference.png")
    Image.new("RGB", (1024, 576), "black").save(tmp_path / "target.png")
    (tmp_path / "scene.json").write_text(json.dumps(spec))
    images, poses, intrinsics, base, scale = inputs_for_seva(tmp_path)
    assert scale == pytest.approx(0.25)
    assert base == scale
    rgb, c2w, k_scaled, original, scaled = inputs_for_seva(tmp_path, "small-angle")
    assert original == base
    assert scaled == pytest.approx(0.3375)
    assert rgb.equal(images) and c2w.equal(poses) and k_scaled.equal(intrinsics)
    assert inputs_for_seva(tmp_path, "web")[-1] == base
    assert poses[1, :, 3].tolist() == [3, 4, 0]
    assert images[0, :, 0, 0].tolist() == [1, -1, -1]
    assert images[1].min().item() == 1
    assert intrinsics[1].tolist() == [[0.5, 0, 0.5], [0, 0.25, 0.5], [0, 0, 1]]
    dest["c2w"] = ref["c2w"]
    (tmp_path / "scene.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="baseline"):
        inputs_for_seva(tmp_path)


def test_trial_checks_both_camera_groups_and_runs_only_registered_cases(
    tmp_path: Path,
) -> None:
    from src.synthetic_data_generation.novel_view.seva_run import trial_cases

    for venue in range(4):
        for j, angle in enumerate((8, 21)):
            folder = tmp_path / f"B0{venue}-{j}"
            folder.mkdir()
            a = np.deg2rad(angle)
            target = np.eye(4)
            target[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
            scene = {
                "contexts": [{"c2w": np.eye(4).tolist()}],
                "targets": [{"c2w": target.tolist()}],
            }
            (folder / "scene.json").write_text(json.dumps(scene))

    assert len(trial_cases(tmp_path, "baseline")) == 8
    assert [p.name for p in trial_cases(tmp_path, "small-angle")] == [
        "B00-0",
        "B01-0",
        "B02-0",
        "B03-0",
    ]
    with pytest.raises(ValueError, match="Unknown trial"):
        trial_cases(tmp_path, "invalid")
    with pytest.raises(ValueError, match="W00"):
        trial_cases(tmp_path, "web")
    wrong = tmp_path / "B00-0" / "scene.json"
    wrong.write_bytes((tmp_path / "B00-1" / "scene.json").read_bytes())
    with pytest.raises(ValueError, match="angle"):
        trial_cases(tmp_path, "small-angle")
    wrong.parent.rename(tmp_path / "extra")
    with pytest.raises(ValueError, match="eight"):
        trial_cases(tmp_path, "small-angle")


def test_web_trial_isolated_from_known_camera_pairs(tmp_path: Path) -> None:
    from src.synthetic_data_generation.novel_view.seva_run import trial_cases

    folder = tmp_path / "W00"
    folder.mkdir()
    target = np.eye(4)
    a = np.deg2rad(8)
    target[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    scene = {
        "contexts": [{"c2w": np.eye(4).tolist()}],
        "targets": [{"c2w": target.tolist()}],
    }
    (folder / "scene.json").write_text(json.dumps(scene))
    assert trial_cases(tmp_path, "web") == [folder]
    for trial in ("baseline", "small-angle"):
        with pytest.raises(ValueError, match="eight"):
            trial_cases(tmp_path, trial)
    (tmp_path / "B00-0").mkdir()
    with pytest.raises(ValueError, match="W00"):
        trial_cases(tmp_path, "web")


def test_rgb_export_rejects_unusable_samples() -> None:
    import torch

    from src.synthetic_data_generation.novel_view.seva_run import target_rgb

    samples = torch.zeros(2, 3, 576, 1024)
    with pytest.raises(ValueError, match="constant"):
        target_rgb(samples)
    samples[1, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        target_rgb(samples)
    samples[1, 0, 0, 0] = 1.0
    assert target_rgb(samples).getpixel((0, 0)) == (255, 127, 127)


def test_t4_gate_rejects_misidentified_or_substituted_device() -> None:
    from src.synthetic_data_generation.novel_view.camera_check import check_device

    for name in ("Tesla T4", "NVIDIA T4"):
        check_device(name, (7, 5))
    for name, capability in (
        ("NVIDIA L4", (8, 9)),
        ("Tesla T4", (8, 9)),
        ("Quadro RTX 6000", (7, 5)),
    ):
        with pytest.raises(RuntimeError, match="T4"):
            check_device(name, capability)


def test_clipping_counts_pixels_once_across_channels() -> None:
    from PIL import Image

    from src.synthetic_data_generation.novel_view.seva_run import clipped_fraction

    image = Image.fromarray(
        np.array(
            [[[0, 255, 0], [1, 254, 16], [33, 255, 55], [50, 99, 51]]], dtype=np.uint8
        )
    )
    assert clipped_fraction(image) == 0.5


def test_sequential_guidance_preserves_complete_sequences_and_pairing() -> None:
    import torch

    from src.synthetic_data_generation.novel_view.seva_run import SequentialGuidance

    class Denoiser(torch.nn.Module):
        def forward(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            c: dict[str, torch.Tensor],
            num_frames: int,
        ) -> torch.Tensor:
            assert num_frames == 3 and x.shape[0] == 3
            return x + x.sum() + 10 * t + c["concat"]

    model = SequentialGuidance(Denoiser())
    x = torch.tensor([1, 2, 3, 7, 8, 9])
    t = torch.tensor([1, 1, 1, 4, 4, 4])
    c = {"concat": torch.tensor([0, 0, 0, 1, 2, 3])}
    assert model(x, t, c, num_frames=3).tolist() == [17, 18, 19, 72, 74, 76]
    with pytest.raises(ValueError, match="guidance"):
        model(x, t, {"concat": c["concat"][:3]}, num_frames=3)


def test_select_target_never_uses_later_samples() -> None:
    import torch

    from src.synthetic_data_generation.novel_view.seva_run import select_target

    # Constant-size tensor views suffice to distinguish every position.
    frames = (
        torch.arange(21, dtype=torch.float32).view(21, 1, 1, 1).expand(21, 3, 576, 1024)
    )
    assert select_target(frames, 21)[0, 0, 0].item() == 1
    with pytest.raises(ValueError, match="frames"):
        select_target(frames[:2], 21)


def test_source_archive_digest_is_checked_before_extraction(tmp_path: Path) -> None:
    from src.synthetic_data_generation.novel_view.sources import extract_archive

    archive = tmp_path / "broken.tar"
    archive.write_bytes(b"unexpected response")
    with pytest.raises(ValueError, match="SHA-256"):
        extract_archive(archive, tmp_path / "out", "0" * 64, "0" * 40)
    assert not (tmp_path / "out").exists()
