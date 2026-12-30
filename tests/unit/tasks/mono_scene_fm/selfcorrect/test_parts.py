"""The real drawing, encoding and body, put together as the jobs do it.

Only what needs the server is replaced: the weights, the body model and the GPU
renderer. The network calls ``Parts.redraw`` with its own scene and camera.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.tasks.mono_scene_fm.features.rotation import SharedAttention
from src.tasks.mono_scene_fm.redraw.raster import TorchRasterizer
from src.tasks.mono_scene_fm.redraw.scene import DrawnScene
from src.tasks.mono_scene_fm.selfcorrect import job
from src.tasks.mono_scene_fm.selfcorrect.geometry import Camera, PhysicalScene
from src.tasks.mono_scene_fm.training.disk import SharedDisk
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU

DOUBLES, SINGLES = (True, True, True, True), (True, False, True, False)
FACES = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
CORNERS = torch.tensor([[-0.2, -0.5, 0], [0.2, -0.5, 0], [0.2, 0.5, 0], [-0.2, 0.5, 0]])


class Plates(torch.nn.Module):
    """A square for every player, turned by the root and as large as shape and scale say."""

    faces = FACES
    model = SimpleNamespace(v_template=CORNERS)

    def __init__(self, root: Path):
        super().__init__()
        self.root = root

    def forward(self, pelvis, rotation, betas, scale):
        size = scale + betas[:, 0]
        turned = torch.einsum("tpij,vj->tpvi", rotation[:, :, 0], CORNERS)
        return pelvis[..., None, :] + turned * size[:, None, None]


class Joints(torch.nn.Module):
    def __init__(self, root: Path):
        super().__init__()
        self.root = root


class Means(torch.nn.Module):
    """One value per 2 x 16 x 16 patch."""

    def __init__(self):
        super().__init__()
        attention = torch.nn.Module()
        attention.__dict__.update(  # as the released one is made
            n_registers=0,
            has_cls_first=False,
            interpolate_rope=True,
            is_causal=False,
            use_sdpa=True,
            proj_drop_prob=0.0,
        )
        self.blocks = torch.nn.ModuleList([torch.nn.Module()])
        self.blocks[0].attn = attention

    def forward(self, x):
        step = min(2, x.shape[2])
        grid = torch.nn.functional.avg_pool3d(x, (step, 16, 16)).mean(1)
        return grid.flatten(1)[..., None].expand(-1, -1, 768)


@pytest.fixture
def parts(monkeypatch):
    asked = SimpleNamespace()

    def encoder(config, cache):
        asked.encoder, asked.cache = config.name, cache
        return Means(), {}

    def rasterizer(faces, vertices, device):
        assert faces is FACES and vertices == 4 and device == CPU
        return TorchRasterizer(faces)

    monkeypatch.setenv("USER", "someone")
    monkeypatch.setattr(job.encoders, "load", encoder)
    monkeypatch.setattr(job, "Bodies", Plates)
    monkeypatch.setattr(job, "LimbFK", Joints)
    monkeypatch.setattr(job.raster, "CudaRasterizer", rasterizer)
    monkeypatch.setattr(job, "AllMatchInputs", lambda path: path)
    frames = SimpleNamespace(identity=lambda: dict(version="v"))
    monkeypatch.setattr(job, "Frames", lambda source, root: frames)
    made = job.open_parts(dict(frames=dict(version="v")), CPU, SharedDisk())
    return SimpleNamespace(made=made, asked=asked)


def scene(players: int, frames: int = 5) -> PhysicalScene:
    rng = torch.Generator().manual_seed(3)
    places = torch.tensor([[-1.5, 0, 8], [0, 0.3, 7], [1, 0, 9], [2, 0.2, 10]])
    turn = torch.linalg.qr(torch.eye(3) + 0.3 * torch.randn(3, 3, generator=rng))[0]
    return PhysicalScene(
        torch.tensor([0.5, -0.8, 9]) + torch.randn(frames, 3, generator=rng) * 0.1,
        places[:players].expand(frames, -1, -1),
        turn.expand(frames, players, 22, 3, 3),
        torch.full((players, 10), 0.1),
        torch.linspace(0.8, 1.2, players),
    )


CAMERA = Camera(
    torch.tensor([[600.0, 0, 380], [0, 640, 230], [0, 0, 1]]),
    torch.eye(3),
    torch.tensor([0.1, 0.0, 0.5]),
)


@pytest.mark.parametrize("slots", [DOUBLES, SINGLES])
def test_the_redraw_of_a_job_is_the_drawn_and_encoded_video(parts, slots):
    now = scene(sum(slots))
    frames = torch.full((5, 448, 768, 3), 90, dtype=torch.uint8)
    found = parts.made.redraw(now, CAMERA, frames, slots)
    assert found.shape == (3, 28, 48, 768) and found.dtype == torch.bfloat16
    assert parts.asked.encoder == "vjepab"
    assert (frames == 90).all()

    # The same by hand: draw every value under its own name, then encode.
    real = parts.made.encode.__self__
    assert isinstance(real.encoder.blocks[0].attn, SharedAttention)
    by_name = DrawnScene(
        ball=now.ball,
        pelvis=now.pelvis,
        rotation=now.rotation,
        betas=now.betas,
        scale=now.scale,
    )
    camera = job.raster.Camera(K=CAMERA.K, R=CAMERA.R, t=CAMERA.t)
    video = real.draw(by_name, camera, frames, slots)
    assert torch.equal(found, real.encode(video))
    # Every player was drawn in the colour of the own slot, and the ball as a ring.
    assert (video == torch.tensor([255, 0, 255])).all(-1).any()
    assert len(video.flatten(0, 2).unique(dim=0)) == 2 + sum(slots)
    # The patches without a drawing are those of the untouched video.
    plain = real.encode(frames)
    changed = (found != plain).any(-1)
    assert changed.any() and not changed.all()
    assert torch.equal(parts.made.encode(frames), plain)


def test_the_parts_come_from_the_shared_disk_and_need_the_frames_of_the_data(parts):
    shared = Path("/hpc_share/someone")
    assert parts.made.fk.root == shared / "ckpt"
    assert parts.asked.cache == shared / "qwen4-4891/cache"
    with pytest.raises(ValueError, match="not those of the dataset"):
        job.open_parts(dict(frames=dict(version="other")), CPU, SharedDisk())
