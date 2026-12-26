"""One-way stages. No automatic regeneration, relabeling or evaluation."""

from __future__ import annotations

from typing import Any

from src.tasks.mono_scene_fm.configuration.generation import Request

from .dataset import Inputs, generate_inputs
from .scene import read_scene
from .sheets import render_tasks
from .smoke import smoke
from .source import Match
from .tasks import TaskList, generate_tasks
from .teacher import generate_teacher


def generate(request: Request) -> dict[str, Any]:
    g = request.generation
    dataset = request.dataset
    match = Match.open(request.match)
    if g.stage == "inputs":
        return dict(
            directory=str(dataset / "inputs"), counts=generate_inputs(match, dataset)
        )
    inputs = Inputs(match, dataset)
    if g.stage == "toss_review":
        from ..toss.review import review

        return review(request, match, inputs)
    if g.stage.startswith("toss_"):
        from ..toss.pipeline import propose

        return propose(request, match, inputs)
    if g.stage == "tasks":
        return dict(directory=str(dataset), **generate_tasks(match, dataset, inputs))
    if g.stage == "annotate":
        return dict(
            directory=str(request.sheets),
            counts=render_tasks(match, dataset, inputs, request.sheets),
        )
    if g.stage == "smoke":
        return dict(
            directory=str(request.smoke), report=smoke(match, inputs, request.smoke)
        )
    if g.stage == "teacher":
        release = dataset / g.release_file
        if not release.is_file() or release.is_symlink():
            raise ValueError(f"Expected local release file {release}")
        summary = generate_teacher(
            (read_scene(match.clip(name)) for name in match.selected),
            dataset,
            inputs,
            release,
            allow_unreviewed_release=g.allow_unreviewed_release,
            test_only=False,
            tasks=TaskList.read(match, dataset, inputs),
        )
        return dict(directory=str(dataset / "teacher"), **summary)
    raise ValueError(f"Unknown stage {g.stage}")
