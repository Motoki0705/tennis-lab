"""Immutable proposal batches and a separate, never auto-approved review export."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from typing import Any

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import save_json

from ..configuration.generation import Request, TossSettings
from ..generate_dataset.contacts import (
    Release,
    Releases,
    Run,
    audit_spans,
    is_serve,
    validate_releases,
)
from ..generate_dataset.dataset import Inputs, provenance, publish
from ..generate_dataset.scene import Scene, read_scene
from ..generate_dataset.source import Match
from ..generate_dataset.tasks import TASKS
from .images import render
from .runner import execute, prompt, read_result
from .windows import estimate, window

Row = dict[str, Any]
SPECIAL = "クリップ開始時点でリリース済み"


def _scenes(match: Match, tasks: list[Row]) -> Iterator[tuple[Scene, Row]]:
    for name, group in groupby(tasks, key=lambda t: t["clip"]):
        scene = read_scene(match.clip(name))
        for task in group:
            yield scene, task


def _start(task: Row) -> int:
    return int(max(task["start_frame"], task["previous_end"] or 0))


def _prepare(
    root: Path, match: Match, inputs: Inputs, source: Row, cfg: TossSettings
) -> Row:
    tasks = source["tasks"]
    if (
        source["schema_version"] != 1
        or source["inputs_sha256"] != inputs.sha256
        or len(tasks) != source["tasks_count"]
        or {t["clip"] for t in tasks} != set(match.selected)
        or len({(t["clip"], t["serve_id"]) for t in tasks}) != len(tasks)
    ):
        raise ValueError("Inconsistent A1 task manifest")
    index = 0
    seen = set()
    for i, (scene, t) in enumerate(_scenes(match, tasks), 1):
        name = scene.clip.name
        runs = audit_spans(scene.events)
        if name not in seen:
            if not scene.hashes.items() <= source["source_sha256"].items() or [
                r.first.source_event_id for r in runs if is_serve(r.first)
            ] != [row["serve_id"] for row in tasks if row["clip"] == name]:
                raise ValueError(f"{name}: inconsistent A1 scene or serves")
            seen.add(name)
        n = t["run"] - 1
        f = t["serve_frame"]
        if (
            n < 0
            or runs[n].first.frame != f
            or runs[n].first.source_event_id != t["serve_id"]
            or runs[n].end != t["end_frame"]
            or t["previous_end"] != (runs[n - 1].end if n else None)
            or t["start_frame"] != max(0, f - 120)
            or t["split"] != scene.clip.split
        ):
            raise ValueError(f"{name}: inconsistent serve")
        t.update(task_id=f"T{i:03}", estimate=None, wrist=None, batch=None)
        if (name, t["serve_id"], f) == ("clip_039", "e001", 0):
            t["estimate_reason"] = SPECIAL
            continue
        server = scene.arrays["player_track_ids"].tolist().index(t["server_track_id"])
        guess = estimate(scene.arrays, server, _start(t), f)
        batch = f"batch_{index // cfg.batch_size + 1:02}"
        t.update(
            estimate=guess.frame,
            wrist=guess.wrist,
            estimate_reason=guess.reason,
            batch=batch,
        )
        folder = root / batch
        folder.mkdir(exist_ok=True)
        frames = window(_start(t), f, guess.frame, cfg)
        t["image"] = render(
            folder / f"{t['task_id']}.jpg", scene, inputs, t, frames, cfg
        )
        index += 1
    return dict(
        tasks=len(tasks),
        ai=index,
        estimated=sum(t["estimate"] is not None for t in tasks),
        batches=len(_batches(tasks)),
        images_bytes=sum(t["image"]["bytes"] for t in tasks if t["batch"]),
    )


def _batches(tasks: list[Row]) -> dict[str, list[Row]]:
    groups: dict[str, list[Row]] = {}
    for task in tasks:
        if task["batch"] is not None:
            groups.setdefault(task["batch"], []).append(task)
    return groups


def _run(root: Path, batch: list[Row], cfg: TossSettings) -> Row:
    name = batch[0]["batch"]
    folder = root / name
    log = root / "logs" / name
    with (folder / "prompt.txt").open("x") as out:
        out.write(prompt([t["task_id"] for t in batch]))
    return execute(folder, log, batch, cfg)


def _read(path: Path) -> Row:
    obj: Row = json_object(path.read_bytes(), str(path))
    return obj


def _results(root: Path, tasks: list[Row]) -> list[Row]:
    results = []
    for name, batch in _batches(tasks).items():
        result = read_result(root / "logs" / name, batch)
        for task in batch:
            task["answer"] = result["answers"][task["task_id"]]
        results.append(result)
    return results


def _uncertain(t: Row) -> bool:
    return t["batch"] is not None and (
        t["answer"]["conf"] == 0 or t["answer"]["frame"] == "out"
    )


def _retry(
    root: Path, tasks: list[Row], match: Match, inputs: Inputs, cfg: TossSettings
) -> Row:
    retry = [dict(t, batch="batch_retry") for t in tasks if _uncertain(t)]
    if not retry:
        return dict(retries=0)
    with publish(root / "batch_retry") as folder:
        for scene, t in _scenes(match, retry):
            frames = window(_start(t), t["serve_frame"], t["estimate"], cfg, retry=True)
            t["image"] = render(
                folder / f"{t['task_id']}.jpg", scene, inputs, t, frames, cfg
            )
            del t["answer"]
    save_json(dict(tasks=retry), root / "retry.json")
    result = _run(root, retry, cfg)
    return dict(retries=len(retry), usage=result["usage"])


def _decision(t: Row, retry: Row | None) -> Row:
    if _uncertain(t) != (retry is not None):
        raise ValueError(f"{t['task_id']}: incorrect retry set")
    history = []
    for attempt in (t, retry):
        if attempt is not None and attempt["batch"] is not None:
            history.append(
                dict(
                    batch=attempt["batch"],
                    camera=attempt["camera"],
                    frames=attempt["image"]["frames"],
                    **attempt["answer"],
                )
            )
    if history:
        last = history[-1]
        frame = last["frame"]
        conf = last["conf"]
        reason = last["reason"]
    else:
        if (t["clip"], t["serve_id"], t["serve_frame"]) != ("clip_039", "e001", 0):
            raise ValueError("Unexpected non-AI task")
        frame, conf, reason = 0, 0, SPECIAL
    return dict(
        task_id=t["task_id"],
        clip=t["clip"],
        serve_id=t["serve_id"],
        serve_frame=t["serve_frame"],
        camera=t["camera"],
        estimate=t["estimate"],
        estimate_reason=t["estimate_reason"],
        wrist=t["wrist"],
        proposal=frame,
        conf=conf,
        reason=reason,
        special=not history,
        attempts=history,
    )


def release(row: Row, run_id: str) -> Release:
    evidence = (
        SPECIAL
        if row["special"]
        else json.dumps(
            dict(run_id=run_id, **row), ensure_ascii=False, separators=(",", ":")
        )
    )
    return Release(
        clip=row["clip"],
        serve_id=row["serve_id"],
        serve_frame=row["serve_frame"],
        release_frame=row["proposal"],
        ai_proposal=row["proposal"],
        confidence=row["conf"] / 2,
        evidence=evidence,
        provenance="ai_proposed",
        reviewer=None,
        timestamp=datetime.now(UTC),
    )


def _finish(
    root: Path,
    tasks: list[Row],
    results: list[Row],
    match: Match,
    inputs: Inputs,
    cfg: TossSettings,
) -> Row:
    expected = [t["task_id"] for t in tasks if _uncertain(t)]
    retries = _read(root / "retry.json")["tasks"] if expected else []
    if [t["task_id"] for t in retries] != expected:
        raise ValueError("Incorrect retry identities")
    results.extend(_results(root, retries))
    retry = {t["task_id"]: t for t in retries}
    review = []
    items = []
    by_clip: dict[str, list[Run]] = {}
    unresolved = []
    with publish(root / "review") as folder:
        for scene, t in _scenes(match, tasks):
            row = _decision(t, retry.get(t["task_id"]))
            frame = row["proposal"]
            if frame == "out":
                unresolved.append(t["task_id"])
                center = t["estimate"] if t["estimate"] is not None else _start(t)
            else:
                if not _start(t) <= frame <= t["serve_frame"]:
                    raise ValueError("Release outside allowed interval")
                items.append(release(row, root.name))
                run = audit_spans(scene.events)[t["run"] - 1]
                by_clip.setdefault(t["clip"], []).append(run)
                center = frame
            frames = list(
                range(
                    max(0, center - cfg.review_radius),
                    min(scene.clip.count, center + cfg.review_radius + 1),
                )
            )
            row["image"] = render(
                folder / f"{t['task_id']}.jpg",
                scene,
                inputs,
                t,
                frames,
                cfg,
                review=True,
                highlight=None if frame == "out" else frame,
            )
            review.append(row)
        document = Releases(
            schema_version=1,
            version=root.name,
            created_by="mono_scene_fm/A2",
            test_only=False,
            items=items,
        )
        validate_releases(
            document, by_clip, allow_unreviewed_release=True, test_only=False
        )
        filename = "toss_releases.partial.json" if unresolved else "toss_releases.json"
        (folder / filename).write_text(document.model_dump_json(indent=2) + "\n")
        counts = Counter(r["conf"] for r in review if not r["special"])
        tokens: Counter[str] = Counter()
        for result in results:
            tokens.update(result["usage"])
        total = tokens["input_tokens"] + tokens["output_tokens"]
        summary = dict(
            tasks=len(review),
            ai=counts.total(),
            batches=len(results),
            retries=len(retry),
            conf=dict(counts),
            unresolved=unresolved,
            releases=filename,
            usage=dict(tokens),
            total_tokens=total,
            tokens_per_ai_task=total / counts.total(),
        )
        save_json(
            dict(run_id=root.name, summary=summary, items=review),
            folder / "review.json",
        )
    return summary


def propose(request: Request, match: Match, inputs: Inputs) -> Row:
    root = request.sheets
    stage = request.generation.stage
    cfg = request.generation.toss
    path = request.dataset / TASKS
    digest = file_sha256(path)
    if stage == "toss_prepare":
        source = _read(path)
        if source["version"] != request.dataset.name:
            raise ValueError("Wrong task version")
        with publish(root) as folder:
            summary = _prepare(folder, match, inputs, source, cfg)
            save_json(
                dict(
                    **provenance(root.name),
                    tasks_sha256=digest,
                    settings=cfg.model_dump(),
                    counts=summary,
                    tasks=source["tasks"],
                ),
                folder / "manifest.json",
            )
    else:
        plan = _read(root / "manifest.json")
        if (
            plan["schema_version"] != 1
            or plan["version"] != root.name
            or plan["tasks_sha256"] != digest
            or plan["settings"] != cfg.model_dump()
        ):
            raise ValueError("Run ID, settings or task file changed")
        tasks = plan["tasks"]
        original = _read(path)
        if (
            original["inputs_sha256"] != inputs.sha256
            or len(tasks) != len(original["tasks"])
            or any(
                t["task_id"] != f"T{i:03}" or not row.items() <= t.items()
                for i, (t, row) in enumerate(
                    zip(tasks, original["tasks"], strict=True), 1
                )
            )
        ):
            raise ValueError("Run tasks differ from A1")
        if stage == "toss_run":
            summary = {
                name: _run(root, batch, cfg)["usage"]
                for name, batch in _batches(tasks).items()
            }
        elif stage == "toss_retry":
            _results(root, tasks)
            summary = _retry(root, tasks, match, inputs, cfg)
        elif stage == "toss_finish":
            summary = _finish(root, tasks, _results(root, tasks), match, inputs, cfg)
        else:
            raise ValueError(stage)
    return dict(directory=str(root), **summary)
