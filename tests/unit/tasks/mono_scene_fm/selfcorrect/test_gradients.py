"""The table from which people choose the weights of the losses of the contacts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect import gradients, objective
from src.tasks.mono_scene_fm.selfcorrect.config import CONDITIONS, NAME, load
from src.tasks.mono_scene_fm.selfcorrect.gradients import (
    REACH_BY,
    Viewed,
    as_text,
    choose,
    draw_at,
    from_checkpoint,
    learn_heads,
    nothing_is_drawn,
    pulls,
    table,
    update_of,
)
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.physics import AtContacts, reach_loss
from src.tasks.mono_scene_fm.selfcorrect.weights import NEEDS, STEP
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import load_json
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


@pytest.mark.parametrize("update", [None, 5000])
def test_only_the_measurement_of_the_rule_reports_weights(
    tmp_path, monkeypatch, capsys, update
):
    path = tmp_path / "events.json"
    path.write_text("{}")
    settings = load(CONDITIONS[E])
    assert settings.events is not None
    part = settings.events.model_copy(update=dict(table_sha256=file_sha256(path)))
    cfg = settings.model_copy(update=dict(events=part))
    row = dict(
        name="v",
        s=0.5,
        e035=dict(loss=1.0, norm=1.0),
        terms={name: dict(loss=1.0, norm=1.0) for name in NEEDS},
    )
    opened = Mock(return_value=(None, None))
    for name, value in dict(
        load=lambda _: cfg,
        choose=lambda *_: [],
        AllMatchInputs=Mock(),
        EventTable=Mock(),
        AllMatch=Mock(),
        LimbFK=Mock(),
        encode=Mock(),
        from_checkpoint=opened,
        learn_heads=lambda *_: {},
        measure=lambda *_: [row | dict(quarter=q) for q in range(4)],
    ).items():
        monkeypatch.setattr(gradients, name, value)
    monkeypatch.setattr(gradients.encoders, "load", lambda *_: (torch.nn.Identity(), 0))
    names = "root", "checkpoint", "events", "videos", "encoder", "cache"
    line = [x for name in names for x in (f"--{name}", str(path))]
    line += ["--device", "cpu", "--output", str(tmp_path / "report.json")]
    line += [] if update is None else ["--reference", str(update)]
    monkeypatch.setattr("sys.argv", ["gradients", *line])
    gradients.main()
    report = load_json(tmp_path / "report.json")
    assert opened.call_args.args[-1] == report["step"] == (update or STEP)
    assert report["reference"] == (update is not None) != ("weights" in report)
    said = capsys.readouterr().out
    assert ("update 5000 gives no weights" in said) == (update is not None)


def test_the_update_of_the_weights_is_no_reference():
    assert update_of(None) == STEP
    with pytest.raises(ValueError, match="it is no reference"):
        update_of(STEP)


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
    with pytest.raises(ValueError, match="of update 5000, not 25000"):
        from_checkpoint(path, tiny(E), CPU, update_of(None))
    network, found = from_checkpoint(path, tiny(E), CPU, update_of(5000))
    assert found.mean.players.equal(stats.mean.players)
    state = network.state_dict()
    assert all(state[k].equal(v) for k, v in saved.state_dict().items())
    assert network.heads is not None and not network.training
    torch.save(doc | dict(config=load().record() | dict(seed=1)), path)
    with pytest.raises(ValueError, match="not a checkpoint of e035-selfcorrect"):
        from_checkpoint(path, tiny(E), CPU, 5000)
    del doc["model"]["ball_out.weight"]
    torch.save(doc, path)
    with pytest.raises(ValueError, match="other weights than expected"):
        from_checkpoint(path, tiny(E), CPU, 5000)
