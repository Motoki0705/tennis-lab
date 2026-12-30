from collections.abc import Iterator

import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect import network as module
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork, Video
from src.tasks.mono_scene_fm.selfcorrect.objective import noise
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CHANNELS,
    DOUBLES,
    GRID,
    SINGLES,
    awake,
    tiny,
)

FRAMES = 5


@pytest.fixture(scope="module")
def net() -> Iterator[SceneNetwork]:
    with torch.random.fork_rng():
        torch.manual_seed(0)
        yield awake(SceneNetwork(tiny()))


def video_of(net: SceneNetwork, frames: int = FRAMES, seed: int = 1) -> Video:
    rng = torch.Generator().manual_seed(seed)
    grids = torch.randn((frames + 1) // 2, *GRID, CHANNELS, generator=rng)
    return net.video(grids)


def state_of(draws: int, players: int = 4, frames: int = FRAMES) -> Scene:
    return noise(draws, frames, players, torch.Generator().manual_seed(2))


def geometry_of(net: SceneNetwork, draws: int = 1, players: int = 4) -> torch.Tensor:
    rng = torch.Generator().manual_seed(5)
    seen = torch.randn(draws, FRAMES, 1 + 22 * players, 7, generator=rng)
    return net.geometry(seen)


def velocity(net: SceneNetwork, *args: object, **extra: object) -> Scene:
    return net(*args, **extra).velocity


def close(x: Scene, y: Scene, atol: float = 1e-5) -> bool:
    return all(torch.allclose(a, b, atol=atol) for a, b in zip(x, y, strict=True))


def test_a_new_network_predicts_zero_whatever_it_sees():
    torch.manual_seed(0)
    net = SceneNetwork(tiny())
    video = video_of(net)
    state, s = state_of(2), torch.tensor([0.0, 0.6])
    drawn = net.drawn(video, video.features * 2)
    for extra in ({}, dict(geometry=geometry_of(net, 2), redrawn={1: drawn})):
        assert not any(
            x.any() for x in velocity(net, state, s, video, DOUBLES, **extra)
        )
    # Every gate is closed, so a block hands on what it gets.
    layer, x = net.layers[1], torch.randn(2, FRAMES * 5 + 4, 16)
    phase, query = net._times(FRAMES, 5, 4)
    query = query.expand(2, -1, 5, -1)
    time = torch.randn(2, 16)
    out = layer(x, time, phase, video.layers[1], query, {1: drawn}, None)
    assert out.equal(x)


def test_draws_of_a_batch_do_not_see_each_other(net):
    video, state = video_of(net), state_of(3)
    s = torch.tensor([0.0, 0.3, 0.9])
    geometry = geometry_of(net, 3)
    drawn = net.drawn(video, video.features.flip(0))
    together = velocity(
        net, state, s, video, DOUBLES, geometry=geometry, redrawn={1: drawn}
    )
    for i in range(3):
        alone = velocity(
            net,
            Scene(*(x[i : i + 1] for x in state)),
            s[i : i + 1],
            video,
            DOUBLES,
            geometry=geometry[i : i + 1],
            redrawn={0: drawn} if i == 1 else {},
        )
        assert close(alone, Scene(*(x[i : i + 1] for x in together)))


def test_every_kind_of_feedback_changes_its_draw(net):
    video, state, s = video_of(net), state_of(1), torch.tensor([0.4])
    plain = velocity(net, state, s, video, DOUBLES)
    seen = velocity(net, state, s, video, DOUBLES, geometry=geometry_of(net))
    drawn = net.drawn(video, video.features * 1.5)
    both = velocity(
        net, state, s, video, DOUBLES, geometry=geometry_of(net), redrawn={0: drawn}
    )
    assert not close(plain, seen) and not close(seen, both)
    # The drawing is read beside the original, also where it changed nothing.
    same = net.drawn(video, video.features)
    assert not torch.allclose(same, drawn)


def test_geometry_is_part_of_the_video_queries_of_all_layers(net, monkeypatch):
    queries: list[torch.Tensor] = []
    real = module.to_grids

    def spy(x: torch.Tensor) -> torch.Tensor:
        queries.append(x.detach().clone())
        return real(x)

    monkeypatch.setattr(module, "to_grids", spy)
    video, state, s = video_of(net), state_of(1), torch.tensor([0.4])
    geometry = geometry_of(net)
    # Behind closed gates no layer changes the tokens, so the queries differ by G alone.
    asleep = SceneNetwork(tiny())
    asleep(state, s, video, DOUBLES)
    asleep(state, s, video, DOUBLES, geometry=geometry)
    assert len(queries) == 2 * 6
    for without, with_it in zip(queries[:6], queries[6:], strict=True):
        torch.testing.assert_close(with_it - without, geometry, atol=1e-5, rtol=1e-5)


def test_drawings_are_read_in_layers_2_4_and_6_only(net, monkeypatch):
    assert [layer.redrawn is not None for layer in net.layers] == [False, True] * 3
    calls = []

    def look(self, q, drawn):
        calls.append(self)
        return q

    monkeypatch.setattr(module.Block, "look", look)
    video, state, s = video_of(net), state_of(2), torch.tensor([0.4, 0.5])
    velocity(net, state, s, video, DOUBLES)
    assert calls == []
    velocity(
        net, state, s, video, DOUBLES, redrawn={1: net.drawn(video, video.features)}
    )
    assert calls == [net.layers[i] for i in (1, 3, 5)]


def test_a_query_sees_the_grid_of_its_own_two_frames(net):
    """Frame 4 is alone in the third grid. Without the scene attention, nothing else
    reaches the ball there."""
    grids = video_of(net).features
    changed = grids.clone()
    changed[2] += 1
    out = []
    for features in (grids, changed):
        video = net.video(features)
        x = torch.randn(1, 5, 5, 16, generator=torch.Generator().manual_seed(1))
        q = module.to_grids(x)
        layer = net.layers[0].video
        seen = layer(q.flatten(1, 2), video.layers[0]).view_as(q)
        out.append(module.from_grids(seen, 5, 5).view(5, 5, 16))
    assert out[0][:4].equal(out[1][:4])
    assert not torch.allclose(out[0][4], out[1][4])


def test_position_in_the_image_and_within_the_two_frames_matter(net):
    state, s = state_of(1), torch.tensor([0.4])
    video = video_of(net)
    mirrored = net.video(video.features.flip(2))  # the same cells at other places
    assert not close(
        velocity(net, state, s, video, DOUBLES),
        velocity(net, state, s, mirrored, DOUBLES),
    )
    # The offset within a grid: first frame, second frame, and the last one alone.
    _, query = net._times(5, 5, 4)
    offset = net.offset
    expected = [offset(torch.tensor([v])) for v in (-1.0, 1.0, -1.0, 1.0, 0.0)]
    torch.testing.assert_close(query[:, 0], torch.stack(expected))


@pytest.mark.parametrize(
    ("slots", "players"),
    [(SINGLES, 2), ((True, False, True, True), 3), (DOUBLES, 4)],
)
def test_two_three_and_four_players(net, slots, players):
    out = velocity(
        net, state_of(2, players), torch.tensor([0.0, 0.5]), video_of(net), slots
    )
    assert out.players.shape == (2, FRAMES, players, 135)
    assert out.static.shape == (2, players, 11) and out.ball.shape == (2, FRAMES, 3)
    with pytest.raises(ValueError, match="different clips"):
        velocity(net, state_of(1, 1), torch.tensor([0.0]), video_of(net), slots)


def test_players_share_their_weights_and_differ_by_name(net):
    """Two players trade places, state and name: the prediction trades places too."""
    video, state, s = video_of(net), state_of(1, 2), torch.tensor([0.4])
    out = velocity(net, state, s, video, (True, False, True, False))
    swap = [1, 0]
    traded = Scene(state.ball, state.players[:, :, swap], state.static[:, swap])
    kept_names = velocity(net, traded, s, video, (True, False, True, False))
    assert not torch.allclose(kept_names.players[:, :, swap], out.players, atol=1e-4)
    with torch.no_grad():
        side = net.side.clone()
        net.side.copy_(side.flip(0))
        renamed = velocity(net, traded, s, video, (True, False, True, False))
        net.side.copy_(side)
    torch.testing.assert_close(
        renamed.players[:, :, swap], out.players, atol=1e-5, rtol=0
    )
    torch.testing.assert_close(renamed.static[:, swap], out.static, atol=1e-5, rtol=0)


def test_dropout_and_stochastic_depth_only_when_asked(net):
    video, state, s = video_of(net), state_of(1), torch.tensor([0.4])
    everything = ((1.0,) * 4,) * 6
    nothing = ((0.0,) * 4,) * 6
    assert net.training  # the mode of the module changes nothing here
    assert close(
        velocity(net, state, s, video, DOUBLES),
        velocity(net, state, s, video, DOUBLES),
        0,
    )
    a, b = (
        velocity(net, state, s, video, DOUBLES, kept=[everything]) for _ in range(2)
    )
    assert not close(a, b)
    # Without any residual the output does not depend on the video.
    other = video_of(net, seed=9)
    assert close(
        velocity(net, state, s, video, DOUBLES, kept=[nothing]),
        velocity(net, state, s, other, DOUBLES, kept=[nothing]),
        0,
    )


def test_a_residual_that_is_left_out_leaves_no_gradient_behind_the_drawing(net):
    video, state, s = video_of(net), state_of(1), torch.tensor([0.4])
    kept = [[1.0, 0.0, 1.0, 1.0]] * 6
    out = velocity(
        net,
        state,
        s,
        video,
        DOUBLES,
        redrawn={0: net.drawn(video, video.features)},
        kept=[tuple(map(tuple, kept))],
    )
    net.zero_grad()
    out.ball.square().sum().backward()
    assert net.layers[1].redrawn.key.weight.grad is None
    assert net.layers[1].video.key.weight.grad.any()
    net.zero_grad()


def test_the_empty_frame_after_an_odd_clip_leaves_finite_gradients(net):
    video, state = video_of(net), state_of(1)
    out = velocity(net, state, torch.tensor([0.2]), video, DOUBLES)
    assert all(x.isfinite().all() for x in out)
    total = sum(x.square().sum() for x in out)
    net.zero_grad()
    total.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    net.zero_grad()


def test_wrong_grids_are_refused(net):
    with pytest.raises(ValueError, match="configured encoder"):
        net.video(torch.zeros(3, 3, 2, CHANNELS))
    with pytest.raises(ValueError, match="same clip"):
        net.drawn(video_of(net), torch.zeros(2, *GRID, CHANNELS))
    with pytest.raises(ValueError, match="four boolean"):
        module.present((True, True, True))
