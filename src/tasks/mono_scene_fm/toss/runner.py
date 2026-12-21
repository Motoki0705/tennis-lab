"""One isolated Codex call per batch. Preserve raw usage even on invalid CSV."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..configuration.generation import TossSettings

PROMPT = """Use only the attached tennis serve sheets, no tools. One task per image, ID at bottom left of first tile. Read left to right then down. Labels are original frame numbers at 59.94 Hz. Find toss release: the FIRST frame with a visible gap between ball and tossing hand. Check the previous tile and continued separation. Include underhand serves. For subsampled sheets choose the first displayed frame showing the gap. If release is outside the shown window (including already separated at start), use out.
Return only CSV, one row per listed ID in order, no header, quotes, blank lines or fences:
task_id,frame,conf
frame = displayed integer without f, or out. conf = 2 clear consecutive transition, 1 probable or sampled, 0 uncertain or out. ONLY for conf 0 append a fourth field with a reason in 1-10 English words, no commas.
IDs in image order: """


def prompt(ids: list[str]) -> str:
    return PROMPT + " ".join(ids) + "\n"


def parse_csv(text: str, windows: dict[str, list[int]]) -> dict[str, dict[str, Any]]:
    lines = text.splitlines()
    if not windows or len(lines) != len(windows):
        raise ValueError("Expected one CSV row per task")
    rows = {}
    for (task_id, frames), line in zip(windows.items(), lines, strict=True):
        match = re.fullmatch(
            r"(T[0-9]+),(out|0|[1-9][0-9]*),([012])(?:,([^,\x00-\x1f\x22]+))?", line
        )
        if not match or match[1] != task_id:
            raise ValueError(f"Invalid CSV for {task_id}: {line!r}")
        _, raw, level, reason = match.groups()
        conf = int(level)
        if (conf == 0) != (reason is not None) or (
            reason is not None
            and (reason.strip() != reason or not 1 <= len(reason.split()) <= 10)
        ):
            raise ValueError(f"Invalid reason for {task_id}")
        if raw != "out" and int(raw) not in frames:
            raise ValueError(f"Frame not shown for {task_id}")
        rows[task_id] = dict(
            frame=raw if raw == "out" else int(raw), conf=conf, reason=reason
        )
    return rows


def usage(events: str) -> dict[str, int]:
    turns = [
        e.get("usage")
        for e in map(json.loads, events.splitlines())
        if e["type"] == "turn.completed"
    ]
    if len(turns) != 1:
        raise ValueError("Expected one completed turn")
    counts = turns[0]
    keys = ("input_tokens", "cached_input_tokens", "output_tokens")
    if (
        not isinstance(counts, dict)
        or any(type(counts.get(k)) is not int or counts[k] < 0 for k in keys)
        or counts["cached_input_tokens"] > counts["input_tokens"]
    ):
        raise ValueError("Invalid Codex token usage")
    return {key: counts[key] for key in keys}


def command(cfg: TossSettings, ids: list[str], result: Path) -> list[str]:
    lead = shutil.which("lead")
    if not lead:
        raise ValueError("Cannot locate lead/agents.conf")
    pins = Path(lead).resolve().with_name("agents.conf")
    pairs = [
        p.split("=", 1)[1].split(",")
        for p in shlex.split(pins.read_text(), comments=True)
        if p.startswith("CODEX_ALLOWED_PAIRS=")
    ]
    if len(pairs) != 1 or f"{cfg.model}:{cfg.effort}" not in pairs[0]:
        raise ValueError("Model and effort must be in CODEX_ALLOWED_PAIRS")
    args = [
        "codex",
        "--disable",
        "daemon_auto_start",
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--json",
        "--enable",
        "skip_host_skill_discovery",
        "--model",
        cfg.model,
        "-c",
        f'model_reasoning_effort="{cfg.effort}"',
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="disabled"',
        "-c",
        "mcp_servers={}",
        "--output-last-message",
        str(result),
    ]
    for feature in (
        "apps",
        "hooks",
        "plugins",
        "multi_agent",
        "memories",
        "shell_tool",
    ):
        args.extend(["--disable", feature])
    for task_id in ids:
        args.extend(["-i", f"{task_id}.jpg"])
    return args


def execute(
    folder: Path, log: Path, batch: list[dict[str, Any]], cfg: TossSettings
) -> dict[str, Any]:
    folder = folder.resolve(strict=True)
    if any(
        (p / ".git").is_file() or (p / ".git" / "HEAD").is_file()
        for p in (folder, *folder.parents)
    ):
        raise ValueError("Use an output root outside a Git repository")
    ids = [t["task_id"] for t in batch]
    expected = {f"{t['task_id']}.jpg": t["image"]["sha256"] for t in batch}
    if len(expected) != len(batch) or {p.name for p in folder.iterdir()} != set(
        expected
    ) | {"prompt.txt"}:
        raise ValueError("Unexpected batch contents")
    for p in folder.iterdir():
        if p.is_symlink() or (
            p.name in expected and file_sha256(p) != expected[p.name]
        ):
            raise ValueError(f"Unexpected attachment: {p}")
    instructions = (folder / "prompt.txt").read_text()
    if instructions != prompt(ids):
        raise ValueError("Prompt mismatch")
    output = log.resolve() / "response.csv"
    args = command(cfg, ids, output)
    log.mkdir(parents=True)
    save_json(args, log / "command.json")
    with (
        (log / "events.jsonl").open("x") as events,
        (log / "stderr.log").open("x") as errors,
    ):
        subprocess.run(
            args,
            cwd=folder,
            input=instructions,
            text=True,
            stdout=events,
            stderr=errors,
            check=True,
        )
    tokens = usage((log / "events.jsonl").read_text())
    save_json(tokens, log / "usage.json")
    return read_result(log, batch)


def read_result(log: Path, batch: list[dict[str, Any]]) -> dict[str, Any]:
    tokens = usage((log / "events.jsonl").read_text())
    if tokens != json.loads((log / "usage.json").read_text()):
        raise ValueError(f"{log.name}: token counts disagree")
    answers = parse_csv(
        (log / "response.csv").read_text(),
        {t["task_id"]: t["image"]["frames"] for t in batch},
    )
    return dict(batch=log.name, usage=tokens, answers=answers)
