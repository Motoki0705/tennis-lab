"""The generation as on the server: its own parts and settings, on a pretended GPU.

A tensor that stays on the CPU, or one of another type, does no harm where all other tests
run. The first job that generated on a GPU stopped there.
"""

from types import SimpleNamespace

import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect import estimates, job, pictures, score
from src.tasks.mono_scene_fm.selfcorrect.config import CONDITIONS, NAME, load
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.score import (
    CAUSES,
    GEOMETRY_ONLY,
    REGISTERED,
    Sampler,
    generate,
)
from src.tasks.mono_scene_fm.training.disk import SharedDisk
from tests.support.tasks.mono_scene_fm.no_gpu import GPU, pretended_gpu
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    DOUBLES,
    SINGLES,
    Sticks,
    example,
    statistics_of,
)

VERTICES = 5


class Patches(torch.nn.Module):
    """In place of ViT-B: one layer in FP32, which autocast makes BF16."""

    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.zeros(768, 3))

    def forward(self, x):
        step = min(2, x.shape[2])
        grid = torch.nn.functional.avg_pool3d(x, (step, 16, 16))
        return torch.nn.functional.linear(grid.flatten(2).mT, self.weight)


class Balls(torch.nn.Module):
    """In place of the meshes: a few vertices around every pelvis."""

    def __init__(self, root):
        super().__init__()
        self.register_buffer("corners", torch.zeros(VERTICES, 3))
        self.register_buffer("faces", torch.zeros(2, 3, dtype=torch.int32))
        self.model = SimpleNamespace(v_template=self.corners)

    def forward(self, pelvis, rotation, betas, scale):
        turned = torch.einsum("tpij,vj->tpvi", rotation[:, :, 0], self.corners)
        size = scale + betas[:, 0]
        return pelvis[..., None, :] + turned * size[:, None, None]


class Rasterizer:
    def __init__(self, faces, vertices, device):
        assert (faces.device, vertices, device) == (GPU, VERTICES, GPU)

    def __call__(self, view, drawn, camera):
        seen = (view @ camera.K.T).sum((1, 2, 3)) + drawn.sum(1)
        return (seen[:, None, None] > 0).expand(-1, 448, 768).to(torch.uint8)


class Film:
    def __init__(self, frames, rows, disk, device):
        self.rows, self.device = rows, device

    def __call__(self, steps):
        for step in steps:
            shape = self.rows[step.view]["frames"], 448, 768, 3
            yield torch.zeros(shape, dtype=torch.uint8, device=self.device)


def view(name, frames, slots):
    e = example(frames=frames, slots=slots, name=name, split="val")
    e.row["frames"] = frames
    grid = torch.zeros((frames + 1) // 2, 28, 48, 768, dtype=torch.bfloat16)
    return type(e)(e.row, e.table, e.teacher, grid, player_slots=slots)


@pytest.fixture
def server(monkeypatch):
    """What needs its files or its GPU is replaced by something of the same shapes."""
    frames = SimpleNamespace(identity=lambda: dict(version="v"))
    for name, value in dict(
        Bodies=Balls,
        LimbFK=lambda root: Sticks(),
        AllMatchInputs=lambda path: path,
        Frames=lambda source, root: frames,
        Film=Film,
    ).items():
        monkeypatch.setattr(job, name, value)
    monkeypatch.setattr(job.encoders, "load", lambda config, cache: (Patches(), {}))
    monkeypatch.setattr(job.raster, "CudaRasterizer", Rasterizer)
    monkeypatch.setenv("USER", "someone")


@pytest.mark.parametrize(
    ("name", "samplers"),
    [
        (NAME, (REGISTERED, Sampler(8, "middle"), Sampler(1, "every-4"))),
        (NAME, (GEOMETRY_ONLY,)),
        ("e036-a", (REGISTERED,)),
        ("e036-d", (REGISTERED,)),
        ("e036-e", (REGISTERED,)),
        *((NAME, (s,)) for group in CAUSES for s in group),
    ],
)
def test_every_part_of_the_generation_is_on_the_gpu(
    name, samplers, server, monkeypatch, tmp_path
):
    scenes, said = [], []
    cfg = load(CONDITIONS[name])

    def arrays(scene):
        """What is saved and scored has left the GPU, with four players."""
        assert {x.device for x in scene} == {CPU}
        assert {x.dtype for x in scene} == {torch.float32}
        assert scene.players.shape[1:] == (4, 135) and scene.static.shape == (4, 11)
        scenes.append(scene)
        return {}

    def shown(e, truth, scene, body):
        arrays(scene)
        return dict.fromkeys(score.SHOWN, 1.0)

    def save(path, steps, end, slots):
        for scene in (*steps, end):
            arrays(scene)

    def save_events(path, found, slots):
        assert {x.device for x in found} == {CPU} and len(found.hitter) == len(
            found.until
        )
        said.append(path)

    monkeypatch.setattr(score.estimates, "save", save)
    monkeypatch.setattr(score, "save_events", save_events)
    monkeypatch.setattr(Scene, "arrays", arrays)
    monkeypatch.setattr(score, "shown", shown)
    with pretended_gpu():
        identity = dict(frames=dict(version="v"))
        parts = job.open_parts(identity, GPU, SharedDisk(), cfg.visual)
        with torch.device(GPU):
            network = SceneNetwork(cfg).requires_grad_(False)
        views = [view("clip_000", 88, DOUBLES), view("clip_001", 65, SINGLES)]
        stats = statistics_of(views[0]).to(GPU)
        found = generate(
            network,
            stats,
            dict(val=views),
            parts,
            lambda _: None,
            tmp_path,
            samplers,
            tmp_path / "seen",
        )
    assert {name: part["val"]["views"] for name, part in found.items()} == {
        s.name: 2 for s in samplers
    }
    # The end of every sampler, and every step of the first one: twice, for 2 views. The
    # estimates that stay have the end as well.
    assert len(scenes) == 2 * (2 * len(samplers) + 2 * REGISTERED.steps + 1)
    assert len(said) == (0 if cfg.events is None else 2 * len(samplers))


def test_the_drawn_estimates_are_drawn_again_on_the_gpu(server, monkeypatch, tmp_path):
    movies = []

    def write(frames, path, crf):
        movies.append((path, len(frames)))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    monkeypatch.setattr(pictures, "save_video_rgb", write)

    views = [view("clip_000", 88, DOUBLES), view("clip_001", 65, SINGLES)]
    (tmp_path / "seen/val").mkdir(parents=True)
    for e in views:
        scene = e.target()
        path = tmp_path / f"seen/val/{e.name}.npz"
        estimates.save(path, [scene] * 16, scene, e.player_slots)
    with pretended_gpu():
        parts = job.open_parts(dict(frames=dict(version="v")), GPU, SharedDisk())
        real = job.frames_only(GPU)

        def draw(*arguments):
            drawn = real(*arguments)
            assert drawn.device == GPU and drawn.shape[1:] == (448, 768, 3)
            # No tensor gives its numbers to numpy here.
            on_the_cpu = SimpleNamespace(numpy=lambda: range(len(drawn)))
            return SimpleNamespace(cpu=lambda: on_the_cpu)

        found = pictures.draw_again(
            dict(val=views),
            parts,
            draw,
            GPU,
            tmp_path / "seen",
            tmp_path / "movies",
        )
    assert [v["frames"] for v in found.values()] == [88, 65]
    assert [frames for _, frames in movies] == [88] * 3 + [65] * 3
    names = [{path.name for path, _ in own} for own in (movies[:3], movies[3:])]
    assert names == [{f"step-{k:02d}.mp4" for k in (4, 8, 12)}] * 2


def test_a_condition_without_drawings_loads_neither_encoder_nor_renderer(
    server, monkeypatch
):
    for owner, name in (
        (job, "Bodies"),
        (job.encoders, "load"),
        (job.raster, "CudaRasterizer"),
    ):
        monkeypatch.setattr(owner, name, lambda *_: pytest.fail("loaded"))
    identity = dict(frames=dict(version="v"))
    parts = job.open_parts(identity, CPU, SharedDisk(), False)
    assert isinstance(parts.fk, Sticks) and parts.film([]).rows == []
    nothing = torch.empty(0)
    with pytest.raises(RuntimeError, match="draws no estimate"):
        parts.encode(nothing)
    with pytest.raises(RuntimeError, match="draws no estimate"):
        parts.redraw(None, None, nothing, DOUBLES)
    with pytest.raises(ValueError, match="not those of the dataset"):
        job.open_parts(dict(frames=dict(version="w")), CPU, SharedDisk(), False)


def test_the_pretended_gpu_refuses_what_a_real_one_does():
    with pretended_gpu():
        here, there = torch.ones(2, 2), torch.ones(2, 2, device=GPU)
        with pytest.raises(RuntimeError, match="same device"):
            here @ there
        with pytest.raises(RuntimeError, match="dtype"):
            there @ there.bfloat16()
        with torch.autocast("cuda", torch.bfloat16):
            assert (there @ there).dtype == torch.bfloat16
        assert torch.randn(3, generator=torch.Generator(GPU), device=GPU).device == GPU
