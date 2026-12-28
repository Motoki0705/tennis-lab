import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect.geometry import (
    Points,
    joints,
    nowhere,
    physical,
    points,
    project,
    quantize,
    values,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CENTRE,
    SINGLES,
    K,
    R,
    Sticks,
    camera_of,
    example,
    teacher,
)


def batch(*seeds: int) -> Scene:
    found = [Scene.from_arrays(teacher(3, SINGLES, seed)) for seed in seeds]
    return Scene(*(torch.stack(x) for x in zip(*found, strict=True)))


def test_projection_is_that_of_a_pinhole_camera_at_its_place():
    camera = camera_of(example())
    # 10 m before the camera, 1 m to the right and half a metre up: 60 and 30 pixels.
    xyz = torch.tensor([[1.0, -10, 3.5], [0, -30, 3], [0, -19.95, 3], [30, -10, 3]])
    uv, depth, valid = project(camera, xyz)
    torch.testing.assert_close(uv[0], torch.tensor([383.5 + 60, 223.5 - 30]))
    assert depth[0] == pytest.approx(10)
    # Behind the camera, nearer than 10 cm, and more than an image outside.
    assert valid.tolist() == [True, False, False, False]
    assert not uv[1:].any() and not depth[1:].any()
    # Up to one image outside a point still says where it is.
    _, _, near = project(camera, torch.tensor([[-19.0, -10, 3], [-19.3, -10, 3]]))
    assert near.tolist() == [True, False]


def test_points_are_the_ball_and_every_joint_of_the_right_player():
    fk, scene = Sticks(), batch(0, 1)
    camera = camera_of(example())
    found = points(fk, camera, scene)
    assert found.uv.shape == (2, 3, 1 + 4 * 22, 2)
    for i in range(2):
        alone = Scene(*(x[i] for x in scene))
        body = fk.relative(alone) + alone.players[..., None, :3]
        torch.testing.assert_close(joints(fk, scene)[i], body)
        xyz = np.concatenate([alone.ball[:, None], body.flatten(1, 2)], 1)
        seen = (xyz - CENTRE) @ R.T @ K.T
        pixels = torch.tensor(seen[..., :2] / seen[..., 2:], dtype=torch.float32)
        assert found.valid[i].all()
        torch.testing.assert_close(found.uv[i], pixels, atol=1e-2, rtol=0)


def test_coarse_positions_are_the_centres_of_cells_of_the_image():
    uv = torch.tensor([-0.5, 0, 31.4, 31.6, 100.2])[:, None, None, None]
    cells = torch.tensor([32.0, 32, 32, 32, 16])[:, None, None, None]
    # The image begins at -0.5, so the first 32 pixels are 0 to 31 with 15.5 between.
    centres = [15.5, 15.5, 15.5, 47.5, 103.5]
    assert quantize(uv, cells).flatten().tolist() == centres
    assert quantize(uv, 0 * cells).equal(uv)


def test_values_of_a_point():
    uv = torch.tensor([[383.5, 223.5], [767.5, 447.5], [0, 0]]).view(1, 1, 3, 2)
    now = Points(
        uv, torch.tensor([[[10.0, 20, 0]]]), torch.tensor([[[True, True, False]]])
    )
    drawn = now._replace(uv=uv - torch.tensor([16.0, -8]))
    coarse, exact = (values(now, drawn, [s])[0, 0] for s in (0.1, 0.8))
    # Position in the image from -1 to 1, log depth over 10 m, displacement over 32 px.
    torch.testing.assert_close(
        exact,
        torch.tensor(
            [
                [0, 0, 0, 0.5, -0.25, 1, 1],
                [1, 1, np.log(2), 0.5, -0.25, 1, 1],
                [0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.float32,
        ),
    )
    # The centre of the image is an edge of its cells of 32 pixels: half a cell further.
    torch.testing.assert_close(coarse[0, :2], torch.tensor([32 / 768, 32 / 448]))
    assert coarse[:, 2:].equal(exact[:, 2:])  # only the position is coarse


def test_a_displacement_needs_both_points():
    now = Points(
        torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2), torch.tensor([[[True, False]]])
    )
    drawn = now._replace(valid=torch.tensor([[[False, True]]]))
    for before in (drawn, nowhere(now)):
        found = values(now, before, [0.9])[0, 0]
        assert not found[:, [3, 4, 6]].any()
        assert found[:, 5].tolist() == [1, 0]


def test_no_gradient_passes_an_image():
    scene = Scene(*(x.requires_grad_() for x in batch(0)))
    assert not any(
        x.requires_grad for x in points(Sticks(), camera_of(example()), scene)
    )


def test_scene_for_the_renderer():
    scene = Scene(*(x[0] for x in batch(4)))
    found = physical(scene)
    assert found.rotation.shape == (3, 4, 22, 3, 3)
    eye = found.rotation @ found.rotation.transpose(-1, -2)
    torch.testing.assert_close(eye, torch.eye(3).expand_as(eye), atol=1e-5, rtol=0)
    # A 6D rotation holds the first two rows, here nearly those of the unit matrix.
    assert found.rotation[0, 0, 0, 0, 0] > 0.9
    assert found.pelvis.equal(scene.players[..., :3]) and found.betas.shape == (4, 10)
    assert found.scale.tolist() == pytest.approx([1.0, 0.95, 1.05, 1.1])
