"""What the network reads, and that scenes without an estimate stay as they were."""

import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.rollout.config import load
from src.tasks.mono_scene_fm.rollout.geometry import History
from src.tasks.mono_scene_fm.rollout.network import SceneNetwork
from src.tasks.mono_scene_fm.rollout.uncertainty import bounded
from src.tasks.mono_scene_fm.selfcorrect import network as e036
from src.tasks.mono_scene_fm.selfcorrect.config import CONDITIONS
from src.tasks.mono_scene_fm.selfcorrect.config import load as configured
from src.tasks.mono_scene_fm.selfcorrect.geometry import Points
from src.tasks.mono_scene_fm.selfcorrect.network import enter
from src.tasks.mono_scene_fm.selfcorrect.objective import noise
from tests.support.tasks.mono_scene_fm.rollout import lively, tiny
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CHANNELS,
    CPU,
    GRID,
    SINGLES,
    gradients,
    names_behind,
)

FRAMES, PLAYERS = 5, 2
POINTS = 1 + 22 * PLAYERS
GEOMETRY = ("ball_points", "player_points", "told")
VISUAL = ("change", "redrawn", "modulate_redrawn")
FULL = ((1.0,) * 4,) * 2


def generator(seed):
    return torch.Generator().manual_seed(seed)


def features(seed=1):
    rng = generator(seed)
    return torch.randn((FRAMES + 1) // 2, *GRID, CHANNELS, generator=rng)


def states(n, seed=2) -> Scene:
    return noise(n, FRAMES, PLAYERS, torch.Generator(CPU).manual_seed(seed))


def estimates(rows, seed=3) -> History:
    """Nine numbers and the places of the points, a third of them not valid."""
    rng, shape = generator(seed), (len(rows), FRAMES, POINTS)
    valid = torch.rand(shape, generator=rng) < 0.67
    values = torch.randn(*shape, 9, generator=rng) * valid[..., None]
    uv = torch.rand(*shape, 2, generator=rng) * torch.tensor([768.0, 448])
    uv = torch.where(valid[..., None], uv, 0.0)
    return History(tuple(rows), values, Points(uv, uv[..., 0], valid))


def one(x, row):
    return type(x)(*(y[[row]] for y in x))


def predict(network, state, history=None, video=None, redrawn=None, **options):
    times = torch.linspace(0.1, 0.8, len(state.ball))
    seen = network.video(features() if video is None else video)
    drawn = {i: network.drawn(seen, x) for i, x in (redrawn or {}).items()}
    options.setdefault("s", times)
    return network(
        state,
        options.pop("s"),
        seen,
        SINGLES,
        history=history,
        redrawn=drawn,
        **options,
    )


def flat(prediction):
    velocity, events, *others = prediction
    return torch.cat([x.flatten(1) for x in (*velocity, *events, *others)], 1)


def close(a, b):
    torch.testing.assert_close(flat(a), flat(b), rtol=1e-4, atol=2e-5)


def test_what_comes_out():
    found = predict(lively(), states(3), estimates([0, 2]))
    assert found.spread.shape == (3, FRAMES, POINTS, 2)
    assert found.velocity.players.shape == (3, FRAMES, PLAYERS, 135)
    assert found.events.hitter.shape == (3, FRAMES, PLAYERS)
    assert found.feet.shape == (3, FRAMES, PLAYERS, 2, 3)


def test_scenes_with_and_without_an_estimate_are_as_if_alone():
    network, state = lively(), states(3)
    times = torch.tensor([0.25, 0.5, 0.75])
    history = estimates([0, 2])
    with torch.no_grad():
        together = predict(network, state, history, s=times)
        for i in range(3):
            own = None
            if i in history.rows:
                row = history.rows.index(i)
                own = History((0,), history.values[[row]], one(history.points, row))
            alone = predict(network, one(state, i), own, s=times[[i]])
            part = type(together)(
                one(together.velocity, i),
                one(together.events, i),
                together.spread[[i]],
                together.feet[[i]],
            )
            close(part, alone)


def test_without_an_estimate_nothing_that_reads_one_is_used():
    """Not even what it would say about zeros."""
    network, state = lively(), states(2)
    before = predict(network, state)
    flat(before).square().sum().backward()
    behind = names_behind(network, GEOMETRY)
    assert behind and all(gradients(network)[k] is None for k in behind)
    with torch.no_grad():
        for name, value in network.named_parameters():
            if name in behind:
                value.add_(1.0)
    assert torch.equal(flat(predict(network, state)), flat(before))


@pytest.mark.parametrize("number", range(9))
def test_each_of_the_nine_numbers_is_read(number):
    network, state, history = lively(), states(1), estimates([0])
    other = history.values.clone()
    other[..., number] += 0.5
    with torch.no_grad():
        a = flat(predict(network, state, history))
        b = flat(predict(network, state, history._replace(values=other)))
    assert (a - b).abs().max() > 1e-4


def test_the_estimate_goes_into_the_queries_and_through_its_gate_into_the_tokens():
    """With the gate closed it still asks the video, and the gate has a gradient."""
    network, state, history = lively(), states(1), estimates([0])
    open_gates = flat(predict(network, state, history))
    with torch.no_grad():
        for layer in network.layers:
            layer.told.zero_()
    closed = predict(network, state, history)
    assert (flat(closed) - open_gates).abs().max() > 1e-4
    assert (flat(closed) - flat(predict(network, state))).abs().max() > 1e-4
    flat(closed).square().sum().backward()
    assert all(layer.told.grad.abs().max() > 0 for layer in network.layers)


def test_only_the_points_tell_the_patches_their_places():
    """No position is added to the video: in another order its patches say the same, until
    an estimate turns them."""
    network, state = lively(), states(1)
    order = torch.tensor([4, 2, 0, 5, 1, 3])
    shuffled = features().flatten(1, 2)[:, order].unflatten(1, GRID)
    redrawn = features(9)
    shuffled_drawing = redrawn.flatten(1, 2)[:, order].unflatten(1, GRID)
    with torch.no_grad():
        plain = predict(network, state, redrawn={0: redrawn})
        moved = predict(network, state, video=shuffled, redrawn={0: shuffled_drawing})
        close(plain, moved)
        history = estimates([0])
        a = flat(predict(network, state, history))
        b = flat(predict(network, state, history, shuffled))
    assert (a - b).abs().max() > 1e-4


def test_a_drawing_is_read_by_its_own_scene_and_trains_its_own_weights():
    network, state, history = lively(), states(2), estimates([0, 1])
    behind = names_behind(network, VISUAL)
    without = predict(network, state, history)
    flat(without).square().sum().backward()
    assert all(gradients(network)[k] is None for k in behind)
    network.zero_grad()
    drawn = predict(network, state, history, redrawn={1: features(9)})
    assert torch.equal(flat(drawn)[0], flat(without)[0])
    assert (flat(drawn)[1] - flat(without)[1]).abs().max() > 1e-4
    flat(drawn).square().sum().backward()
    assert all(gradients(network)[k].abs().max() > 0 for k in behind)


def test_a_drawing_turns_with_the_points_as_the_video_does():
    """Only the second layer reads it, so the points of the first layer's queries stay."""
    network, state, history = lively(), states(1), estimates([0])
    with torch.no_grad():
        for layer in network.layers:  # Nothing is left of the video itself.
            layer.video.out.weight.zero_()
            layer.told.zero_()
        uv = history.points.uv.flip(1)
        moved = history._replace(points=history.points._replace(uv=uv))
        a, b = (
            flat(predict(network, state, h, redrawn={0: features(9)}))
            for h in (history, moved)
        )
    assert (a - b).abs().max() > 1e-4


def test_a_drawing_that_is_left_out_gives_no_gradient():
    network, state = lively(), states(1)
    without = ((1.0,) * 4, (1.0, 0.0, 1.0, 1.0))
    found = predict(network, state, redrawn={0: features(9)}, kept=[without])
    flat(found).square().sum().backward()
    behind = names_behind(network, ("redrawn", "modulate_redrawn"))
    assert all(gradients(network)[k] is None for k in behind)


def test_to_compute_again_changes_no_gradient():
    found = []
    for recompute in (False, True):
        network = lively()
        torch.manual_seed(5)
        seen = network.video(features(), recompute=recompute)
        result = network(
            states(2),
            torch.tensor([0.2, 0.7]),
            seen,
            SINGLES,
            history=estimates([1]),
            redrawn={1: network.drawn(seen, features(9))},
            kept=[FULL, FULL],
            recompute=recompute,
        )
        flat(result).square().sum().backward()
        found.append(gradients(network))
    assert found[0].keys() == found[1].keys()
    for name, value in found[0].items():
        torch.testing.assert_close(value, found[1][name])


def test_at_the_start_all_variances_are_close_to_one_and_not_the_same():
    """As the issue has it, at the full width of the heads."""
    cfg = tiny(width=768, layers=1, redraw_layers=(1,))
    torch.manual_seed(0)
    network = SceneNetwork(cfg)
    spread = bounded(predict(network, states(2)).spread, cfg.log_variance)
    for part in (spread[:, :, 0], spread[:, :, 1:]):  # the ball, and the joints
        for values in part.unbind(-1):
            assert 1e-5 < values.std() < 0.02
            assert values.abs().max() < 0.05


def test_both_gates_open_by_a_tenth_at_every_time():
    """The estimate goes into the tokens at once, and so does a drawing. Their shift and
    scale are still zero, as is all of the other residuals."""
    torch.manual_seed(0)
    network = SceneNetwork(tiny())
    for layer in network.layers:
        assert torch.equal(layer.told, torch.full((96,), 0.1))
    times = torch.randn(5, 96, generator=generator(1))
    shift, scale, gate = network.layers[1].modulate_redrawn(times).chunk(3, -1)
    assert torch.equal(gate, torch.full((5, 96), 0.1))
    assert not shift.any() and not scale.any()
    assert not network.layers[1].modulate(times).any()


def test_the_estimate_comes_before_everything_else_in_a_layer(monkeypatch):
    """Tokens plus a tenth of the embedding, for the ball and the players, and not for
    what is the same at all times."""
    torch.manual_seed(0)
    network, state, history = SceneNetwork(tiny()), states(1), estimates([0])
    told = network.geometry(history.values).flatten(1, 2)
    entered: list[torch.Tensor] = []

    def watched(x, part):
        entered.append(x)
        return enter(x, part)

    monkeypatch.setattr("src.tasks.mono_scene_fm.rollout.network.enter", watched)
    with torch.no_grad():
        network.layers[0].modulate.bias.zero_()
        predict(network, state, history)
        tokens = network.embed(state, [0, 2])
    expected = tokens.clone()
    expected[:, : FRAMES * 3] += 0.1 * told
    torch.testing.assert_close(entered[0].flatten(1, 2), expected[:, : FRAMES * 3])
    torch.testing.assert_close(entered[1], expected)  # of the scene, after the video
    assert torch.equal(expected[:, FRAMES * 3 :], tokens[:, FRAMES * 3 :])


def test_the_number_of_parameters():
    """Beside E036's condition E: two more numbers of every point, a gate of every layer,
    the two heads of the variances, and the one of the feet."""

    def count(network, names=None):
        return sum(
            p.numel()
            for k, p in network.named_parameters()
            if names is None or k in names
        )

    with torch.device("meta"):
        network = SceneNetwork(load())
        earlier = e036.SceneNetwork(configured(CONDITIONS["e036-e"]))
    points, gates = 768 * 2 * (1 + 22), 6 * 768
    heads = (768 + 1) * 2 * (1 + 22)
    feet = (768 + 1) * 256 + (256 + 1) * 2 * 3
    more = points + gates + heads + feet
    assert count(network) == count(earlier) + more == 106_862_480
    assert count(network, names_behind(network, VISUAL)) == 13_573_824
