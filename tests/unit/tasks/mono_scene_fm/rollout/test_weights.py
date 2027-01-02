"""From measured gradients to the weights of the losses of E038."""

import json

import pytest

from src.tasks.mono_scene_fm.rollout import weights as rule
from src.tasks.mono_scene_fm.rollout.config import NAME, PATHS, PILOT, load
from src.tasks.mono_scene_fm.rollout.study import kept_steps
from src.tasks.mono_scene_fm.rollout.weights import (
    GROUPS,
    LIMITS,
    as_text,
    by_loss,
    settings,
    weights,
)
from src.utils.io import load_json, save_json

NAMES = [name for group in GROUPS for name in group]


def row(**norms):
    """One draw whose basic losses pull with 2."""
    terms = {name: dict(norm=2 * norm) for name, norm in norms.items()}
    return dict(base=dict(norm=2.0), terms=terms)


def test_the_weights_follow_the_registered_rule():
    """Each of the five of a group gets 0.2 / 5 over all rows, and at most 0.3 in the
    hardest 5% of the rows where it is active."""
    usual = dict.fromkeys(NAMES, 1.0) | dict(nll=2.0, player_slide=20.0)
    rows = [row(**usual) for _ in range(40)]
    # Active in every second row, and with a tail.
    for i, r in enumerate(rows):
        if i % 2:
            del r["terms"]["bounce"]
        if i < 4:
            r["terms"]["contact"]["norm"] = 200.0
    start = dict.fromkeys(NAMES, 1.0) | dict(nll=10.0, player_pelvis=500.0)
    found = weights(rows, start)
    assert found.keys() == {"nll", *NAMES}
    for name in ("heatmap", "foot_state", "velocity", "player_turn"):
        assert found[name]["weight"] == 0.04, name
        assert found[name]["at_start"] == pytest.approx(0.04)
    assert found["bounce"]["weight"] == 0.08
    assert found["contact"]["weight"] == 0.003 and found["contact"]["capped"]
    assert found["player_slide"]["weight"] == 0.002
    # No loss begins with more than 2.
    assert found["player_pelvis"]["by_start"]
    assert found["player_pelvis"]["weight"] == 0.004
    # min(0.05 / P50, 0.30 / P95)
    assert found["nll"]["weight"] == 0.025
    assert found["nll"]["at_start"] == pytest.approx(0.25)


def test_no_weight_is_above_its_limit():
    rows = [row(nll=1.0, **dict.fromkeys(NAMES, 1e-5))] * 20
    found = weights(rows, dict.fromkeys((*NAMES, "nll"), 0.01))
    assert {name: found[name]["weight"] for name in NAMES} == LIMITS
    assert all(found[name]["at_limit"] for name in NAMES)
    # A slide of the feet that is never there has no weight that is larger than usual.
    rows = [row(nll=1.0, **dict.fromkeys(NAMES[:-1], 1.0))] * 20
    assert weights(rows, dict(nll=1.0))["player_slide"]["weight"] == 1.0


@pytest.fixture
def files(tmp_path, monkeypatch):
    """The settings with open weights, and a measurement with them."""
    for name, path in dict(PATHS).items():
        config = load_json(path)
        if name == NAME:
            config["undecided"] = list(settings(dict.fromkeys(("nll", *NAMES), ONE)))
        (tmp_path / path.name).write_text(as_text(config))
        monkeypatch.setitem(PATHS, name, tmp_path / path.name)
    rows = [row(**dict.fromkeys((*NAMES, "nll"), 1.0)) for _ in range(20)]
    found = weights(rows, dict.fromkeys((*NAMES, "nll"), 1.0))
    found["tte"]["weight"] = 0.02
    report = dict(config=load(PILOT).record(), weights=found, settings=settings(found))
    save_json(report, tmp_path / "gradients.json")
    return tmp_path


ONE = dict(weight=1.0)


def test_the_run_gets_the_weights_and_may_begin(files, monkeypatch, capsys):
    path, arguments = PATHS[NAME], ["weights", str(files / "gradients.json")]
    before, text = load().record(), path.read_text()
    pilot = load(PILOT).record()
    monkeypatch.setattr("sys.argv", arguments)
    rule.main()
    assert path.read_text() == text
    assert "| nll | 0.05 | 20/20 | 1 | 1 | 目標 | 0.05 |" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", [*arguments, "--write"])
    rule.main()
    cfg = load()
    cfg.require_decided()
    assert cfg.nll_weight == 0.05 and cfg.events.event_weight == 0.04
    # It counts within the loss of the contacts.
    assert cfg.events.tte_weight == 0.5
    assert cfg.feet.state_weight == cfg.physics.dynamics_weight == 0.04
    assert set(cfg.player_weights.model_dump().values()) == {0.04}
    # Nothing else has changed, and the file is as people write it.
    after = cfg.record()
    for record in (before, after):
        del record["undecided"], record["nll_weight"], record["player_weights"]
        for part in ("events", "physics", "feet"):
            record[part] = {
                k: v for k, v in record[part].items() if not k.endswith("_weight")
            }
    assert before == after
    assert "\n  \"rollout_rise\": [20000, 40000],\n" in path.read_text()
    # The pilot keeps the weights that it was trained with, so its table can be read again.
    assert load(PILOT).record() == pilot
    with pytest.raises(ValueError, match="everything that is undecided"):
        rule.main()
    monkeypatch.setattr("sys.argv", arguments)
    rule.main()


def test_weights_of_another_measurement_are_refused(files, monkeypatch):
    path = files / "gradients.json"
    report = json.loads(path.read_text())
    monkeypatch.setattr("sys.argv", ["weights", str(path), "--write"])
    text = PATHS[NAME].read_text()
    for harm in (
        dict(config=report["config"] | dict(seed=1)),
        dict(settings=report["settings"] | dict(nll_weight=None)),
        dict(settings={"nll_weight": 1.0}),
    ):
        save_json(report | harm, path)
        with pytest.raises(ValueError):
            rule.main()
        assert PATHS[NAME].read_text() == text


def test_which_checkpoints_stay():
    """Of the run those where its draws begin to change, and the last one."""
    assert kept_steps(load().record()) == [20_000, 40_000, 50_000]
    assert kept_steps(load(PILOT).record()) == [2500, 5000, 7500, 10_000]


def test_measurements_are_compared_where_a_loss_is_active():
    rows = [row(nll=1.0, reach=0.0), row(nll=3.0, reach=4.0), row(nll=2.0)]
    found = by_loss(rows)
    assert found["nll"] == pytest.approx(
        dict(draws=3, active=3, left_out=0, p50=2.0, p95=2.9)
    )
    assert found["reach"]["active"] == 1 and found["reach"]["p50"] == 4.0
