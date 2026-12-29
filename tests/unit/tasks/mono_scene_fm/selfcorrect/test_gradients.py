"""The table from which people choose the weights of the losses of the contacts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect import gradients, objective
from src.tasks.mono_scene_fm.selfcorrect.config import CONDITIONS, NAME, load
from src.tasks.mono_scene_fm.selfcorrect.gradients import (
    NEEDS,
    REACH_BY,
    Viewed,
    as_text,
    at_limit,
    choose,
    draw_at,
    from_checkpoint,
    learn_heads,
    nothing_is_drawn,
    pulls,
    table,
    weights,
)
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.physics import AtContacts, reach_loss
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from tests.support.tasks.mono_scene_fm.rally import EveryClip
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    Sticks,
    awake,
    example,
    statistics_of,
    tiny,
)

E = "e036-e"


def rng() -> torch.Generator:
    return torch.Generator().manual_seed(5)


def view(frames: int = 9, seed: int = 0) -> Viewed:
    e = example(frames=frames, seed=seed)
    return Viewed(e, EveryClip().of(e))


def test_the_views_are_short_training_views_of_all_matches_alike():
    rows = [
        dict(match=match, split=split, frames=frames, file=f"{match}-{i}")
        for match in ("a", "b", "c")
        for i, (split, frames) in enumerate(
            [("train", 100)] * 4 + [("val", 100), ("train", 500)]
        )
    ]
    found = [r["file"] for r in choose(rows, 7, 400)]
    assert found == ["a-0", "a-1", "a-2", "b-0", "b-2", "c-0", "c-2"]
    with pytest.raises(ValueError, match="a: only 4 such views"):
        choose(rows, 13, 400)


def test_only_the_heads_learn():
    cfg = tiny(E)
    torch.manual_seed(cfg.seed)
    net = SceneNetwork(cfg).eval()
    e = view()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    learned = learn_heads(
        net, Sticks(), statistics_of(e.example), [e, view(seed=1)], 200, rng()
    )
    changed = {k for k, v in net.state_dict().items() if not v.equal(before[k])}
    assert changed == {k for k in before if k.startswith("heads.")}
    for name, (first, last) in learned.items():
        assert last < 0.7 * first, name


def test_a_norm_is_that_of_what_the_loss_adds_to_the_gradient(monkeypatch):
    """However large the weights in the settings are: the table is there to choose them."""
    e, s = view(), 0.6
    fk, stats = Sticks(), statistics_of(e.example)

    def network(**weights: float) -> SceneNetwork:
        cfg = tiny(E)
        assert cfg.events is not None and cfg.physics is not None
        parts = {
            key: part.model_copy(
                update={
                    k: weights.get(k, 0.0)
                    for k in type(part).model_fields
                    if k.endswith("_weight")
                }
            )
            for key, part in (("events", cfg.events), ("physics", cfg.physics))
        }
        torch.manual_seed(cfg.seed)
        return awake(SceneNetwork(cfg.model_copy(update=parts))).eval()

    def gradient(net: SceneNetwork) -> torch.Tensor:
        """Of the whole objective, as an update takes it."""
        found = objective.losses(
            net,
            fk,
            e.example,
            stats,
            draw_at(s),
            rng(),
            nothing_is_drawn,
            None,
            e.known,
            regularized=False,
        )
        found.total.backward()
        grads = [p.grad for p in net.layers.parameters() if p.grad is not None]
        return torch.cat([g.flatten() for g in grads])

    base = gradient(network())
    found = pulls(network(event_weight=9.0), fk, stats, e, s, rng())
    assert found["e035"]["norm"] == pytest.approx(base.norm().item(), rel=1e-4)
    for name, weight, counts in (
        ("heatmap", dict(event_weight=1.0), 1.0),
        ("hitter", dict(hitter_weight=1.0), 1.0),
        ("reach", dict(reach_weight=1.0), s),
        ("dynamics", dict(dynamics_weight=1.0), s),
    ):
        added = (gradient(network(**weight)) - base).norm().item()
        assert added > 0
        assert found["terms"][name]["norm"] * counts == pytest.approx(added, rel=1e-3)
    # The view has no bounce that is seen from both sides, and that is no loss of zero.
    assert "bounce" not in found["terms"]
    assert found["terms"].keys() < NEEDS.keys() | REACH_BY.keys()

    # Of the reach, what is left of it if only the ball or only the player can move.
    def one_moves(ball: bool, player: bool):
        def loss(at, wrists, *others):
            at = at if ball else AtContacts(*(x.detach() for x in at))
            return reach_loss(at, wrists if player else wrists.detach(), *others)

        return loss

    parts = []
    for name, moving in (
        ("reach_by_ball", dict(ball=True, player=False)),
        ("reach_by_player", dict(ball=False, player=True)),
    ):
        monkeypatch.setattr(objective, "reach_loss", one_moves(**moving))
        parts.append(gradient(network(reach_weight=1.0)) - base)
        added = parts[-1].norm().item()
        assert added > 0
        assert found["terms"][name]["norm"] * s == pytest.approx(added, rel=1e-3)
    together = sum(parts).norm().item()
    assert found["terms"]["reach"]["norm"] * s == pytest.approx(together, rel=1e-3)


def test_the_table_compares_with_the_losses_of_e035_in_each_view():
    def row(quarter: int, s: float, norm: float, reach: float | None) -> dict:
        terms = dict(heatmap=dict(loss=1.0, norm=2 * norm))
        if reach is not None:
            terms["reach"] = dict(loss=0.1, norm=reach)
            terms["reach_by_ball"] = dict(loss=0.1, norm=reach / 2)
        return dict(quarter=quarter, s=s, e035=dict(loss=3.0, norm=norm), terms=terms)

    rows = [row(0, 0.1, 1.0, None), row(1, 0.3, 1.0, None), row(2, 0.6, 1.0, None)]
    rows += [row(3, 0.8, 1.0, 4.0), row(3, 1.0, 10.0, 10.0), row(3, 0.9, 5.0, None)]
    found = table(rows)
    assert found["e035"][3] == dict(views=3, loss=3.0, norm=5.0)
    assert found["heatmap"][3]["ratio"] == found["heatmap"][3]["counted"] == 2
    last = found["reach"][3]
    assert (last["views"], last["ratio"]) == (2, 2.5)
    assert last["counted"] == pytest.approx((3.2 + 1.0) / 2)
    ball = found["reach_by_ball"][3]
    assert ball["counted"] == pytest.approx(last["counted"] / 2)
    assert found["reach"][0] == found["reach_by_ball"][0] == dict(views=0)
    assert as_text(found).count("\n") == len(NEEDS) + len(REACH_BY) + 2


def test_the_weights_follow_the_registered_rule():
    """0.05 for each loss of the contacts and 0.04 for each of the flight, on average over
    all rows, and at most 0.3 in nearly all rows where a loss is active."""

    def row(s: float, **norms: float) -> dict:
        terms = {name: dict(loss=1.0, norm=norm) for name, norm in norms.items()}
        return dict(quarter=0, s=s, e035=dict(loss=1.0, norm=2.0), terms=terms)

    usual = dict(heatmap=0.2, tte=0.4, hitter=1.0, velocity=1.0, dynamics=4.0)
    rows = [row(0.5, **usual, reach=0.0, floor=0.0) for _ in range(90)]
    rows += [row(0.5, **usual, reach=0.8, bounce=2.0) for _ in range(8)]
    rows += [row(0.5, **usual, floor=5.0) for _ in range(2)]
    found = weights(rows)
    assert found.keys() == NEEDS.keys()
    # The norm is half as large beside that of E035, and what counts ``s`` a quarter.
    assert found["heatmap"]["weight"] == 0.5 and found["hitter"]["weight"] == 0.1
    assert found["tte"]["weight"] == 0.25 and found["tte"]["within_event"] == 0.5
    assert found["velocity"]["weight"] == 0.16 and found["dynamics"]["weight"] == 0.04
    # Active in 8 of 100: 0.05 / (0.08 * 0.2) is 3.1, and 0.2 times that is too much.
    assert found["reach"]["active"] == 8 and found["reach"]["capped"]
    assert found["reach"]["weight"] == 1.5
    assert found["bounce"]["weight"] == 0.6
    # Too rare for a median: at most 1, and at most 0.3 in the hardest of these rows.
    assert found["floor"] == dict(
        rows=100, active=2, at_limit=False, high=1.25, capped=True, weight=0.24
    )
    assert found["contact"] == dict(rows=100, active=0, at_limit=False, weight=1.0)
    assert not at_limit(found)
    # What was asked for, and what an upper bound left of it.
    assert found["hitter"]["reached"] == pytest.approx(0.05)
    assert found["bounce"]["target"] == pytest.approx(0.04)
    assert found["bounce"]["reached"] == pytest.approx(0.6 * 0.08 * 0.5)
    for r in rows[-2:]:
        r["terms"]["floor"]["norm"] = 0.4
    assert weights(rows)["floor"]["weight"] == 1.0
    # One outlier does not decide, and a tail does.
    rows[0]["terms"]["velocity"]["norm"] = 1000.0
    assert weights(rows)["velocity"]["weight"] == 0.16
    for r in rows[:6]:
        r["terms"]["velocity"]["norm"] = 1000.0
    assert weights(rows)["velocity"]["weight"] == 0.0012


def test_what_pulls_at_nothing_gets_no_weight_without_limit():
    """As heads that have learned to be right, beside the fresh ones of a run."""

    def row(**norms: float) -> dict:
        terms = {name: dict(loss=1.0, norm=norm) for name, norm in norms.items()}
        return dict(quarter=0, s=1.0, e035=dict(loss=1.0, norm=1.0), terms=terms)

    small = dict(heatmap=0.02, tte=1e-3, hitter=1e-7, reach=1e-4, velocity=0.005)
    found = weights([row(**small)] * 20)
    limited = {name for name, r in found.items() if r["at_limit"]}
    assert limited == {"heatmap", "tte", "hitter", "reach"}
    assert [found[n]["weight"] for n in small] == [2, 2, 2, 10, 8]
    assert found["tte"]["within_event"] == 1
    assert found["hitter"]["reached"] == pytest.approx(2e-7)
    lines = at_limit(found)
    assert len(lines) == 4 and lines[2].startswith("hitter: 2 is the largest weight")
    assert "2e-07 over all rows, and not its 0.05" in lines[2]


def test_the_table_has_to_be_that_of_the_settings(tmp_path, monkeypatch, capsys):
    """Before any video is read. Without one in the settings, the report says so."""
    path = tmp_path / "events.json"
    path.write_text("{}")
    source = SimpleNamespace(rows=[], manifest_sha="i")
    monkeypatch.setattr(gradients, "AllMatchInputs", lambda *_: source)
    monkeypatch.setattr(gradients, "choose", lambda *_: [])
    opened = Mock(side_effect=InterruptedError)
    monkeypatch.setattr(gradients, "EventTable", opened)
    names = "root", "checkpoint", "events", "videos", "encoder", "cache", "output"
    line = [x for name in names for x in (f"--{name}", str(path))]
    monkeypatch.setattr("sys.argv", ["gradients", *line])
    settings = load(CONDITIONS[E])
    assert settings.events is not None
    for chosen, error, told in (
        ("0" * 64, ValueError, ""),
        (None, InterruptedError, "No table is in the settings"),
        (file_sha256(path), InterruptedError, ""),
    ):
        part = settings.events.model_copy(update=dict(table_sha256=chosen))
        cfg = settings.model_copy(update=dict(events=part))
        monkeypatch.setattr(gradients, "load", lambda _, cfg=cfg: cfg)
        with pytest.raises(
            error, match="settings name 0" if error is ValueError else None
        ):
            gradients.main()
        assert told in capsys.readouterr().out
        assert opened.called == (error is InterruptedError)


def test_it_goes_on_from_a_checkpoint_of_e035_with_new_heads(tmp_path):
    torch.manual_seed(1)
    saved, stats = awake(SceneNetwork(tiny(NAME))), statistics_of(example())
    doc = dict(
        config=load().record(),
        model=saved.state_dict(),
        mean=tuple(stats.mean),
        std=tuple(stats.std),
        step=5000,
    )
    path = tmp_path / "resume-5000.ckpt"
    torch.save(doc, path)
    network, found, step = from_checkpoint(path, tiny(E), CPU)
    assert step == 5000 and found.mean.players.equal(stats.mean.players)
    state = network.state_dict()
    assert all(state[k].equal(v) for k, v in saved.state_dict().items())
    assert network.heads is not None and not network.training
    torch.save(doc | dict(config=load().record() | dict(seed=1)), path)
    with pytest.raises(ValueError, match="not a checkpoint of e035-selfcorrect"):
        from_checkpoint(path, tiny(E), CPU)
    del doc["model"]["ball_out.weight"]
    torch.save(doc, path)
    with pytest.raises(ValueError, match="other weights than expected"):
        from_checkpoint(path, tiny(E), CPU)
