"""The points of the sole against the whole mesh, for a small body made up here."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor

from src.submodules.configuration import SmplAssetPaths
from src.submodules.vendor.gvhmr.body_model import SmplxLite
from src.tasks.mono_scene_fm.models import feedback
from src.tasks.mono_scene_fm.models.feedback import LimbFK
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.redraw.body import Bodies
from src.tasks.mono_scene_fm.redraw.flip import flip_labels
from src.tasks.mono_scene_fm.rollout.feet import POINTS, MeshPoints, Soles, vertices
from src.tasks.mono_scene_fm.selfcorrect.geometry import physical
from src.tennis_scene.analytics.ingest.input_files import file_sha256

VERTICES, JOINTS = 30, 55
CHOSEN = [4, 9, 23]


@pytest.fixture
def body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, LimbFK]:
    rng = np.random.default_rng(3)
    path = tmp_path / "body_models/smplx/SMPLX_NEUTRAL.npz"
    path.parent.mkdir(parents=True)
    skin = np.zeros((VERTICES, JOINTS))
    skin[:, :22] = rng.dirichlet(np.full(22, 0.2), VERTICES)
    np.savez(
        path,
        v_template=rng.normal(size=(VERTICES, 3)),
        shapedirs=rng.normal(size=(VERTICES, 3, 400)) * 0.03,
        posedirs=rng.normal(size=(VERTICES, 3, (JOINTS - 1) * 9)) * 0.01,
        J_regressor=rng.dirichlet(np.ones(VERTICES), JOINTS),
        weights=skin,
        # Two legs, a spine and the rest in a row behind it.
        kintree_table=np.array([[0, 0, 0, *range(JOINTS - 3)], range(JOINTS)]),
        f=np.zeros((1, 3), np.int64),
        hands_meanl=rng.normal(size=45),  # a pose that the template does not have
        hands_meanr=rng.normal(size=45),
    )
    monkeypatch.setattr(feedback, "SMPL_SHA", file_sha256(path))
    assets = SmplAssetPaths(*[path] * 5)
    root = torch.zeros(1, VERTICES)
    root[0, [2, 11, 17]] = torch.tensor([0.5, 0.3, 0.2])
    model = SmplxLite(model_path=path, smpl_assets=assets)
    return SimpleNamespace(model=model, root=root), LimbFK(tmp_path)


def scene(frames: int = 5, players: int = 2, seed: int = 0) -> Scene:
    rng = torch.Generator().manual_seed(seed)
    static = torch.randn(players, 11, generator=rng)
    static[:, 10] = torch.linspace(0.9, 1.1, players)
    return Scene(
        torch.zeros(frames, 3),
        torch.randn(frames, players, 135, generator=rng),
        static,
    )


def mesh(bodies: Any, now: Scene) -> Tensor:
    s = physical(now)
    drawn: Any = Bodies.forward
    found: Tensor = drawn(bodies, s.pelvis, s.rotation, s.betas, s.scale)
    return found


def test_the_points_are_where_the_mesh_has_them(body: tuple[Any, LimbFK]) -> None:
    bodies, fk = body
    points = MeshPoints(bodies, fk, vertices(CHOSEN, VERTICES))
    now = scene()
    torch.testing.assert_close(
        points(now), mesh(bodies, now)[:, :, CHOSEN], atol=2e-5, rtol=0
    )


def test_a_point_may_be_a_mean_of_vertices(body: tuple[Any, LimbFK]) -> None:
    bodies, fk = body
    weights = torch.zeros(1, VERTICES)
    weights[0, [1, 8]] = torch.tensor([0.25, 0.75])
    now = scene(seed=1)
    torch.testing.assert_close(
        MeshPoints(bodies, fk, weights)(now),
        weights @ mesh(bodies, now),
        atol=2e-5,
        rtol=0,
    )


def test_the_gradient_is_that_of_the_mesh(body: tuple[Any, LimbFK]) -> None:
    bodies, fk = body
    points = MeshPoints(bodies, fk, vertices(CHOSEN, VERTICES))
    pull = torch.randn(5, 2, len(CHOSEN), 3)
    found = []
    for place in (points, lambda x: mesh(bodies, x)[:, :, CHOSEN]):
        now = Scene(*(x.requires_grad_() for x in scene(seed=2)))
        (place(now) * pull).sum().backward()
        found.append((now.players.grad, now.static.grad))
    for one, other in zip(*found, strict=True):
        assert one is not None and other is not None and other.abs().max() > 0.1
        torch.testing.assert_close(one, other, atol=1e-4, rtol=1e-4)


def test_what_the_hands_or_no_vertices_move_is_refused(
    body: tuple[Any, LimbFK],
) -> None:
    bodies, fk = body
    with pytest.raises(ValueError, match="means of vertices"):
        MeshPoints(bodies, fk, torch.zeros(1, VERTICES))
    bodies.model.lbs_weights[CHOSEN[0], 30] = 0.1
    with pytest.raises(ValueError, match="means of vertices"):
        MeshPoints(bodies, fk, vertices(CHOSEN, VERTICES))


CKPT = Path("ckpt")


@pytest.mark.local_data
@pytest.mark.skipif(
    not (CKPT / "body_models/smplx/SMPLX_NEUTRAL.npz").is_file(),
    reason="the licensed body model is not here",
)
def test_the_soles_of_the_real_body() -> None:
    fk, bodies = LimbFK(CKPT), Bodies(CKPT)
    soles = Soles(CKPT, fk)
    template = bodies.model.get_buffer("v_template")
    lowest = template[:, 1].min()
    for left, right in POINTS.values():
        torch.testing.assert_close(
            template[left] * torch.tensor([-1.0, 1, 1]),
            template[right],
            atol=1e-5,
            rtol=0,
        )
        assert template[[left, right], 1].max() < lowest + 0.0075
        assert template[left, 0] > 0  # the left of a body that looks along +z
    now = scene(frames=2)
    number = [pair[side] for side in (0, 1) for pair in POINTS.values()]
    expected = mesh(bodies, now)[:, :, number].unflatten(2, (2, -1))
    torch.testing.assert_close(soles(now), expected, atol=5e-6, rtol=0)


@pytest.mark.local_data
@pytest.mark.skipif(
    not (CKPT / "body_models/smplx/SMPLX_NEUTRAL.npz").is_file(),
    reason="the licensed body model is not here",
)
def test_a_mirrored_body_has_its_left_foot_on_the_right() -> None:
    """To 3 cm: the joints of SMPL-X are not quite symmetric."""
    rng = np.random.default_rng(0)
    still = np.tile(np.array([1, 0, 0, 0, 1, 0], np.float32), (3, 4, 22, 1))
    six = still + 0.2 * rng.normal(size=still.shape).astype(np.float32)
    labels = dict(
        ball_3d=np.zeros((3, 3), np.float32),
        player_position=rng.normal(size=(3, 4, 3)).astype(np.float32),
        root_6d=six[:, :, 0],
        body_6d=six[:, :, 1:],
        smpl_betas=rng.normal(size=(4, 10)).astype(np.float32),
        scale=np.ones(4, np.float32),
    )
    # Exact rotations, as in a file. Only then a mirror of the six numbers is a mirror.
    plain = Scene.from_arrays(labels)
    rotation = physical(plain).rotation[..., :2, :].flatten(-2).numpy()
    labels |= dict(root_6d=rotation[:, :, 0], body_6d=rotation[:, :, 1:])
    soles = Soles(CKPT, LimbFK(CKPT))
    one = soles(Scene.from_arrays(labels))
    other = soles(Scene.from_arrays(flip_labels(labels, 2)))
    back = other[:, [1, 0, 3, 2]].flip(2) * torch.tensor([-1.0, 1, 1])
    gap = torch.linalg.vector_norm(back - one, dim=-1)
    wrong = torch.linalg.vector_norm(back.flip(2) - one, dim=-1)
    assert gap.max() < 0.04 < 0.07 < wrong.min()
