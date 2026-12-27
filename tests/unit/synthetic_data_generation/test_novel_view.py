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
    train_a = {**first, "split": "train"}
    train_b = {**second, "split": "train"}
    check_pair(train_a, train_b, training=True)
    with pytest.raises(ValueError, match="validation"):
        check_pair(train_a, train_b)
    for other in ("validation", "test"):
        with pytest.raises(ValueError, match="train"):
            check_pair(train_a, {**train_b, "split": other}, training=True)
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
    assert inputs_for_seva(tmp_path, "ft-512")[-1] == base
    assert inputs_for_seva(tmp_path, "ft-lines-512")[-1] == base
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
    assert trial_cases(tmp_path, "ft-512") == trial_cases(tmp_path, "baseline")
    assert trial_cases(tmp_path, "ft-lines-512") == trial_cases(tmp_path, "baseline")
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
    for trial in ("baseline", "small-angle", "ft-512", "ft-lines-512"):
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


def test_ft_keeps_truth_out_of_reference_and_reference_out_of_loss() -> None:
    import torch

    from src.synthetic_data_generation.novel_view.seva_train import (
        conditioning,
        target_loss,
    )

    ref = torch.ones(1, 4, 3, 2)
    rays = torch.arange(21 * 6 * 3 * 2, dtype=torch.float32).view(21, 6, 3, 2)
    ctx = conditioning(ref, torch.ones(1, 1024), rays)
    assert ctx["concat"][:, 0, 0, 0].tolist() == [1] + [0] * 20
    assert torch.equal(ctx["concat"][:, 1:], rays)
    assert torch.equal(ctx["dense_vector"], rays)
    assert torch.equal(ctx["replace"][0, :4], ref[0])
    assert torch.all(ctx["replace"][0, 4] == 1)
    assert torch.count_nonzero(ctx["replace"][1:]) == 0
    with pytest.raises(ValueError, match="feature"):
        conditioning(ref, torch.ones(2, 1024), rays)
    prediction = torch.full((21, 4, 3, 2), 3.0)
    prediction[0] = 200
    prediction.requires_grad_(True)
    loss = target_loss(prediction, ref, torch.tensor(2.0))
    assert loss.item() == 1
    loss.backward()
    assert not prediction.grad[0].any()
    assert prediction.grad[1:].gt(0).all()


def test_ft_checkpoint_rejects_bad_tensor_before_mutating_any_weights() -> None:
    import torch

    from src.synthetic_data_generation.novel_view.camera_weights import (
        restore,
        snapshot,
    )

    params = {k: torch.nn.Parameter(torch.ones(2)) for k in ["left", "right"]}
    frozen = snapshot(params)
    for bad in (
        torch.ones(3),
        torch.ones(2, dtype=torch.float64),
        torch.tensor([1.0, torch.nan]),
    ):
        with pytest.raises(ValueError, match="Bad camera"):
            restore(params, {"left": torch.zeros(2), "right": bad})
        assert torch.equal(params["left"], frozen["left"])
    for keys in (["left"], ["left", "right", "other"]):
        with pytest.raises(ValueError, match="names"):
            restore(params, {k: torch.zeros(2) for k in keys})
    restore(params, {k: torch.zeros(2) for k in params})
    assert not params["left"].any()
    restore(params, frozen)
    assert params["left"].sum().item() == 2


def test_camera_gradients_reach_checkpointed_layer_after_frozen_prefix() -> None:
    import torch

    from src.synthetic_data_generation.novel_view.seva_train import (
        CheckpointBlock,
        trainable_parameters,
    )

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense_emb_layers = torch.nn.Sequential(torch.nn.Conv2d(6, 2, 1))

        def forward(self, x: torch.Tensor, dense_emb: torch.Tensor) -> torch.Tensor:
            return x + self.dense_emb_layers(dense_emb)

    model = torch.nn.Module()
    model.output_blocks = torch.nn.ModuleList(
        [torch.nn.Sequential(Block()) for _ in range(12)]
    )
    params = trainable_parameters(model)
    assert len(params) == 6
    x = torch.zeros(1, 2, 3, 3)
    for index in (9, 10, 11):
        x = CheckpointBlock(model.output_blocks[index][0])(
            x, dense_emb=torch.ones(1, 6, 3, 3)
        )
    x.sum().backward()
    for name, p in model.named_parameters():
        if name in params:
            assert p.grad is not None and p.grad.gt(0).all()
        else:
            assert not p.requires_grad and p.grad is None


def test_camera_ft_schedule_uses_each_pair_once_per_epoch() -> None:
    from src.synthetic_data_generation.novel_view.seva_train import schedule

    plan = schedule(True)
    assert schedule(True) == plan
    assert len(plan) == 512
    assert schedule(False) == [
        ("B00-train-0", 300),
        ("B00-train-1", 450),
        ("B01-train-0", 350),
        ("B01-train-1", 500),
    ]
    expected = {f"B0{i}-train-{j:02d}" for i in range(2) for j in range(64)}
    for start in range(0, 512, 128):
        assert {name for name, _ in plan[start : start + 128]} == expected
    assert all(0 <= t < 1000 for _, t in plan)
    assert plan[0] == ("B00-train-28", 521)
    assert plan[:128] != plan[128:256]


def test_camera_ft_rejects_replaced_targets_and_validation_leakage(
    tmp_path: Path,
) -> None:
    import hashlib

    from src.synthetic_data_generation.novel_view.seva_train import (
        FIT_CASES,
        check_training_set,
    )

    manifest = []
    for name in FIT_CASES:
        inputs = tmp_path / "inputs" / name
        labels = tmp_path / "supervision" / name
        inputs.mkdir(parents=True)
        labels.mkdir(parents=True)
        digest = hashlib.sha256(name.encode()).hexdigest()
        for f in (
            inputs / "reference.png",
            inputs / "scene.json",
            labels / "target.png",
        ):
            f.write_bytes(name.encode())
        manifest.append(
            dict(
                case=name,
                split="train",
                groups=["g", "g"],
                reference=dict(id=name + "a", court="one"),
                target=dict(id=name + "b", court="one"),
                input_sha256={"reference.png": digest, "scene.json": digest},
                target_sha256=digest,
            )
        )
    spec = tmp_path / "supervision" / "manifest.json"
    spec.write_text(json.dumps(manifest))
    check_training_set(tmp_path, fit=True)
    spec.write_text(json.dumps([{**manifest[0], "split": "validation"}, *manifest[1:]]))
    with pytest.raises(ValueError, match="split"):
        check_training_set(tmp_path, fit=True)
    spec.write_text(json.dumps(manifest))
    (tmp_path / "supervision" / FIT_CASES[0] / "target.png").write_bytes(
        b"substitution"
    )
    with pytest.raises(ValueError, match="target digest"):
        check_training_set(tmp_path, fit=True)


def test_epoch_save_is_atomic_and_preserves_optimizer_state(tmp_path: Path) -> None:
    import torch

    from src.synthetic_data_generation.novel_view.seva_train import save_epoch

    weight = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([weight])
    weight.sum().backward()
    opt.step()
    scaler = torch.amp.GradScaler("cpu")
    save_epoch(tmp_path, 128, {"layer": weight}, opt, scaler, "hash")
    assert not list(tmp_path.glob("*.partial"))
    state = torch.load(tmp_path / "epoch-1.pt", map_location="cpu", weights_only=True)
    assert state["step"] == 128 and state["manifest_sha256"] == "hash"
    assert torch.equal(state["camera"]["layer"], weight.detach())
    assert state["optimizer"]["state"][0]["step"].item() == 1
    with pytest.raises(FileExistsError):
        save_epoch(tmp_path, 128, {"layer": weight}, opt, scaler, "hash")


def test_ft_inference_applies_only_verified_camera_tensors(tmp_path: Path) -> None:
    import hashlib

    import torch
    from safetensors.torch import save_file

    from src.synthetic_data_generation.novel_view.camera_weights import (
        camera_parameters,
        load_camera_weights,
    )
    from src.synthetic_data_generation.novel_view.sources import SEVA_COMMIT

    def block() -> torch.nn.Module:
        unit = torch.nn.Module()
        unit.dense_emb_layers = torch.nn.Sequential(torch.nn.Conv2d(6, 2, 1))
        return torch.nn.Sequential(unit)

    net = torch.nn.Module()
    net.output_blocks = torch.nn.ModuleList([block() for _ in range(12)])
    net.requires_grad_(False)
    before = {name: p.detach().clone() for name, p in net.named_parameters()}
    selected = camera_parameters(net)
    updated = {name: torch.full_like(p, 5.0) for name, p in selected.items()}
    path = tmp_path / "camera.safetensors"
    for revision, purpose in (
        ("other", "camera fine-tuning"),
        (SEVA_COMMIT, "train probe"),
        (SEVA_COMMIT, "camera and projected lines"),
    ):
        save_file(updated, str(path), metadata={"seva": revision, "purpose": purpose})
        with pytest.raises(ValueError, match="metadata"):
            load_camera_weights(
                net, path, hashlib.sha256(path.read_bytes()).hexdigest()
            )
    save_file(
        updated,
        str(path),
        metadata={"seva": SEVA_COMMIT, "purpose": "camera fine-tuning"},
    )
    with pytest.raises(ValueError, match="SHA-256"):
        load_camera_weights(net, path, "0" * 64)
    with pytest.raises(ValueError, match="metadata"):
        load_camera_weights(
            net, path, hashlib.sha256(path.read_bytes()).hexdigest(), lines=True
        )
    assert all(torch.equal(before[k], p) for k, p in net.named_parameters())
    load_camera_weights(net, path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert len(updated) == 6
    for name, p in net.named_parameters():
        assert torch.equal(p, updated.get(name, before[name]))
        assert not p.requires_grad


def test_lines_use_only_bound_camera_and_court_frame(tmp_path: Path) -> None:
    import hashlib

    import torch

    from src.synthetic_data_generation.novel_view.line_condition import (
        attach_lines,
        packed_lines,
    )

    # Downward looking camera, 8 pixels per metre at court height.
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 20.0
    k = [[160, 0, 128], [0, 160, 128], [0, 0, 1]]
    data = dict(targets=[dict(size=[256, 256], c2w=pose.tolist(), K=k)])
    f = tmp_path / "scene.json"
    f.write_text(json.dumps(data))
    entry = dict(
        scene_from_court=np.eye(4).ravel().tolist(),
        scene_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
    )
    frames = {tmp_path.name: entry}
    # No RGB, KP or target annotations are present.
    packed = packed_lines(tmp_path, frames, (256, 256))
    pixels = torch.nn.functional.pixel_shuffle(packed, 8)[0, 0]
    # Baseline and service line centres y=32.92, 76.8 in corner coordinates.
    # Index y samples y+0.5. Both maxima must land on the nearer pixel centre.
    assert pixels[:55, 129].argmax().item() == 32
    assert pixels[55:110, 129].argmax().item() + 55 == 76
    assert pixels[32, 129] > 0.9 and pixels[76, 129] > 0.9
    assert pixels[127, 83] > 0.8 and pixels[128, 127] > 0.8
    assert pixels[128, 106] == 0  # no net painted
    smaller = packed_lines(tmp_path, frames, (128, 128))
    assert torch.nn.functional.pixel_shuffle(smaller, 8)[0, 0, 16, 64] > 0.9
    rays = torch.ones(21, 6, 32, 32)
    result = attach_lines(rays, packed)
    assert torch.equal(result[:, :6], rays)
    assert not result[0, 6:].any()
    assert torch.equal(result[1:, 6:], packed.expand(20, -1, -1, -1))
    with pytest.raises(ValueError, match="ray grid"):
        attach_lines(rays, smaller)
    f.write_text(json.dumps(data) + " ")
    with pytest.raises(ValueError, match="does not match"):
        packed_lines(tmp_path, frames, (256, 256))


def test_line_hints_clip_before_dividing_by_depth() -> None:
    from src.synthetic_data_generation.novel_view.line_condition import (
        clip_segment,
        line_map,
    )

    # Segment begins behind and enters the image through its left edge.
    result = clip_segment(
        np.array([-5.0, -4.0, -1.0]), np.array([4.0, 4.0, 1.0]), (8, 8)
    )
    assert result is not None
    np.testing.assert_allclose(result[0], [0.0, 4.0], atol=1e-8)
    np.testing.assert_allclose(result[1], [4.0, 4.0])
    camera = np.eye(4)
    camera[2, 3] = 10
    with pytest.raises(ValueError, match="No projected"):
        line_map(camera, np.eye(3), np.eye(4), (16, 16))


def test_line_extension_preserves_rays_and_learns_only_on_last_blocks() -> None:
    import torch

    from src.synthetic_data_generation.novel_view.line_condition import (
        attach_lines,
        enable_lines,
    )
    from src.synthetic_data_generation.novel_view.seva_train import trainable_parameters

    class Block(torch.nn.Sequential):
        def __init__(self) -> None:
            mod = torch.nn.Module()
            mod.dense_emb_layers = torch.nn.Sequential(torch.nn.Conv2d(6, 2, 1))
            super().__init__(mod)

        def forward(self, x: torch.Tensor, *, dense_emb: torch.Tensor) -> torch.Tensor:
            return x + self[0].dense_emb_layers(dense_emb)

    net = torch.nn.Module()
    net.input_blocks = torch.nn.ModuleList([Block()])
    net.middle_block = Block()
    net.output_blocks = torch.nn.ModuleList([Block() for _ in range(12)])
    x = torch.zeros(3, 2, 1, 1)
    rays = torch.ones(3, 6, 1, 1)
    blocks = [*net.input_blocks, net.middle_block, *net.output_blocks]
    before = [b(x, dense_emb=rays).detach() for b in blocks]
    enable_lines(net)
    params = trainable_parameters(net)
    signal = attach_lines(rays, torch.ones(1, 64, 1, 1))
    for b, ref in zip(blocks, before, strict=True):
        output = b(x, dense_emb=signal)
        torch.testing.assert_close(output, ref)
        if output.requires_grad:
            output.sum().backward()
    assert len(params) == 6
    for name, p in params.items():
        if name.endswith(".weight"):
            assert p.shape[1] == 70 and not p[:, 6:].any()
            assert p.grad is not None and p.grad[:, 6:].gt(0).all()
    with pytest.raises(ValueError, match="Unexpected dense"):
        enable_lines(net)
    with pytest.raises(ValueError, match="explicit line"):
        blocks[0](x, dense_emb=rays)


def test_line_guidance_restores_both_reference_masks_and_keeps_concat_unchanged() -> (
    None
):
    import torch

    from src.synthetic_data_generation.novel_view.line_condition import attach_lines
    from src.synthetic_data_generation.novel_view.seva_run import SequentialGuidance

    class Inspect(torch.nn.Module):
        def forward(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            c: dict[str, torch.Tensor],
            num_frames: int,
        ) -> torch.Tensor:
            assert num_frames == 21 and c["concat"].shape[1] == 7
            dense = c["dense_vector"]
            assert torch.equal(dense[:, :6], c["concat"][:, 1:])
            assert not dense[0, 6:].any()
            return dense

    rays = torch.arange(42 * 6, dtype=torch.float32).reshape(42, 6, 1, 1)
    concat = torch.cat([torch.zeros(42, 1, 1, 1), rays], dim=1)
    data = {"dense_vector": rays, "concat": concat}
    for value in (0.25, 0.75):
        hint = torch.full((1, 64, 1, 1), value)
        wrapped = SequentialGuidance(Inspect(), lines=hint)
        output = wrapped(rays, torch.arange(42), data, 21)
        for part in (slice(0, 21), slice(21, 42)):
            assert torch.equal(output[part], attach_lines(rays[part], hint))
            assert torch.all(output[part][1:, 6:] == value)
        assert data["dense_vector"] is rays and data["concat"] is concat


def test_guided_inference_requires_its_specific_geometry(tmp_path: Path) -> None:
    import torch

    from src.synthetic_data_generation.novel_view.seva_run import (
        generate,
        validation_lines,
    )

    with pytest.raises(ValueError, match="trial"):
        generate(tmp_path, (), "ft-lines-512")
    with pytest.raises(ValueError, match="trial"):
        generate(tmp_path, (), "ft-512", lines=torch.zeros(1, 64, 1, 1))
    wrong = tmp_path / "frames.json"
    wrong.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        validation_lines(wrong, [tmp_path])
