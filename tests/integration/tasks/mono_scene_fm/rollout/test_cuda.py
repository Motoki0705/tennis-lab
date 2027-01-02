"""E038 on a real GPU: what it computes there is what a CPU computes."""

from pathlib import Path

import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.rollout import objective, terms
from src.tasks.mono_scene_fm.rollout.calibration import Calibration
from src.tasks.mono_scene_fm.rollout.gradients import LOOKS, at_the_start, measure
from src.tasks.mono_scene_fm.rollout.timing import CASES
from src.tasks.mono_scene_fm.rollout.weights import settings, weights
from src.tasks.mono_scene_fm.selfcorrect.objective import noise
from src.tasks.mono_scene_fm.training.saving import LOG
from src.utils.io import read_jsonl
from tests.support.tasks.mono_scene_fm.rollout import (
    MarkedRenderer,
    decided,
    draw,
    film,
    lively,
    one_update,
    small_run,
    tables,
    tiny,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    Sticks,
    example,
    gradients,
    statistics_of,
)

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]
GPU = torch.device("cuda")
# Chosen before the first run on a GPU. On a CPU, the BF16 of the training moves the totals
# of these updates by at most 4e-4 of them, and ``NEAR`` is ten times that.
SAME, NEAR = 1e-3, 4e-3


def same_noise(draws, frames, players, rng):
    """Both generators give other numbers from one seed. This is that of the CPU."""
    found = noise(draws, frames, players, torch.Generator(CPU).manual_seed(0))
    return Scene(*(x.to(rng.device) for x in found))


def an_update(device, case, patch, exact):
    """Of all losses with their gradients, without dropout: its numbers differ, too.
    ``exact`` has FP32 everywhere. Only the features are rounded, as for the training."""
    patch.setattr(objective, "noise", same_noise)
    if exact:
        plain, real = torch.autocast(device.type, enabled=False), terms.clip_of

        def clip_of(*args):
            clip = real(*args)
            return clip._replace(features=clip.features.bfloat16().float())

        patch.setattr(objective.Passes, "autocast", lambda self: plain)
        patch.setattr(terms, "clip_of", clip_of)
    network = lively().to(device)
    kind, step, history, visual = CASES[case]
    found = one_update(
        network,
        [draw(kind, step, history=history, visual=visual), draw("first", 1)],
        device=device,
    )
    found.total.backward()
    losses = [{k: float(v.detach()) for k, v in x.terms.items()} for x in found.scored]
    return losses, {k: v.cpu() for k, v in gradients(network).items() if v is not None}


@pytest.mark.parametrize("case", CASES)
def test_the_losses_and_gradients_are_those_of_a_cpu(case, monkeypatch):
    losses, grads = an_update(CPU, case, monkeypatch, exact=True)
    there, found = an_update(GPU, case, monkeypatch, exact=True)
    assert there == [pytest.approx(x, rel=SAME, abs=1e-5) for x in losses]
    assert found.keys() == grads.keys()
    size = torch.stack([g.norm() for g in grads.values()]).norm()
    for name, grad in grads.items():
        assert (found[name] - grad).norm() <= SAME * (grad.norm() + 1e-2 * size), name


@pytest.mark.parametrize("case", CASES)
def test_the_short_numbers_of_the_training_are_near_them(case, monkeypatch):
    with monkeypatch.context() as patch:
        losses, _ = an_update(CPU, case, patch, exact=True)
    there, found = an_update(GPU, case, monkeypatch, exact=False)
    for x, y in zip(losses, there, strict=True):
        assert y["total"] == pytest.approx(x["total"], rel=NEAR)
    assert all(g.isfinite().all() for g in found.values())


def rows(root: Path) -> list[dict]:
    return list(read_jsonl(root / LOG))


def test_a_restart_goes_on_like_the_run(tmp_path):
    """A GPU may not repeat the last bits, so the losses are compared within a limit, and
    everything that is drawn has to be the same."""
    cfg = decided(tiny(visual=0.9, checkpoint_every=15, validate_every=20))
    small_run(cfg, tmp_path / "whole", MarkedRenderer(), device=GPU)
    (stop,) = (
        path
        for path in (tmp_path / "whole").rglob("*.ckpt")
        if torch.load(path, map_location="cpu", weights_only=True)["step"] == 15
    )
    small_run(cfg, tmp_path / "again", MarkedRenderer(), resume=stop, device=GPU)
    first, second = rows(tmp_path / "whole")[15:], rows(tmp_path / "again")
    assert len(second) == 5
    assert any(d["visual"] for r in second for d in r["draws"])
    for a, b in zip(first, second, strict=True):
        for key in ("step", "name", "flipped", "draws", "calls", "learning_rate"):
            assert a[key] == b[key]
        assert b["train"]["total"] == pytest.approx(a["train"]["total"], rel=SAME)


def test_the_measurement_behind_the_weights_of_the_losses():
    """As after the pilot, in the short numbers of the training."""
    view, fk, cfg = example(40), Sticks().to(GPU), tiny()
    stats, network = statistics_of(view).to(GPU), lively(cfg).to(GPU)
    found = {}
    for name in ("run", "drawn"):
        look, known = LOOKS[name], Calibration(cfg.log_variance)
        frames = film(view.frames).to(GPU) if look.drawn else None
        found[name] = measure(
            *(network, fk, stats, [(view, frames)], tables(), look),
            *(MarkedRenderer(), lambda row: None, known),
        )
        report = known.report()
        assert {(r["part"], r["kind"]) for r in report} == {
            (part, kind) for part in ("ball", "joints") for kind in ("image", "depth")
        }
        assert all(r["error"] > 0 and r["predicted"] > 0 for r in report)
    start = at_the_start(cfg, fk, stats, [view], tables(), GPU)
    chosen = settings(weights(found["run"], start))
    assert 0 < chosen["nll_weight"] < 10
