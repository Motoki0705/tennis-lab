#!/usr/bin/env python
"""Promote a finished training-queue run into the git-tracked knowledge graph.

This is the canonical entry point for the issue #533 workflow. Given a queue job
name (or an explicit ``--repro-dir``) it:

1. Copies the reproducibility bundle (``run.json`` / ``repro.sh`` /
   ``uncommitted.patch`` / ``git_status.txt``) and small metric summaries
   (``metrics.json`` / ``diagnostic_metrics.json`` / ``test_weights.json``) out of
   the gitignored
   ``.training_queue/`` staging area into git-tracked
   ``knowledge/runs/<run-id>/``.
2. Scaffolds a run node ``knowledge/nodes/<task>/<sequence>-<run-id>.md`` with frontmatter filled
   from ``run.json`` (provider / session / issue / commit / branch / remote /
   command), config from the command overrides, metrics from
   ``predictions/metrics.json`` (or the queue log), and ``artifacts`` pointing at
   the promoted bundle.

You still write the 考察 body and link ``parents`` / ``tags`` afterwards, then
run ``kg_validate.py``.

Usage:
    .venv/bin/python .agents/skills/knowledge-control/scripts/kg_register.py \
        i525_asym --task plcs --issue 525 --provider claude
    .venv/bin/python .agents/skills/knowledge-control/scripts/kg_register.py \
        --repro-dir .training_queue/repro/<jobid> --task plcs --id run-i525-asym --issue 525
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from kg_artifacts import RUN_LIMIT, removal_reason
from kg_lib import (
    config_from_command,
    nodes_dir,
    portable_path,
    queue_dir,
    repo_root,
    test_metrics_from_log,
)
from kg_schema import PROVIDERS, STATUSES, iso_date
from kg_storage import check_identity, prepare_node, registration_lock, write_node

sys.path.insert(0, str(repo_root()))
from src.utils.training_queue import latest_named_job  # noqa: E402

QUEUE_DIR: Path = queue_dir()
BUNDLE_FILES = ("run.json", "repro.sh", "uncommitted.patch", "git_status.txt", "output_dir.txt")
METRIC_FILES = (
    "metrics.json",
    "diagnostic_metrics.json",
    "test_weights.json",
)


def portable_output_dir(raw: str, run: dict) -> str:
    """Make the runner's output dir portable for ``artifacts.output_dir``.

    The runner records the Lightning ``version_N/checkpoints`` dir; the
    TensorBoard event files live in its parent ``version_N``. Drop a trailing
    ``checkpoints`` and store the path relative to the checkout that produced it,
    so kg_curves can resolve the event dir directly (no fingerprint scan)."""
    odir = Path(raw)
    if odir.name == "checkpoints":
        odir = odir.parent
    cwd = run.get("cwd")
    if cwd and odir.is_relative_to(cwd):
        return str(odir.relative_to(cwd))
    return portable_path(odir)


def find_repro_dir(name: str) -> Path | None:
    """Locate the repro dir for a queue job by name (jobid = job filename stem)."""
    job = latest_named_job(QUEUE_DIR, name)
    return QUEUE_DIR / "repro" / job[:-4] if job else None


def find_log(name: str, *, run_id: str | None = None) -> Path | None:
    job = latest_named_job(QUEUE_DIR, name) if run_id is None else run_id + ".job"
    log = QUEUE_DIR / "logs" / f"{job[:-4]}.log" if job else None
    return log if log is not None and log.is_file() else None


def parse_metrics_from_log(log: Path | None) -> dict[str, float]:
    if log and log.exists():
        return test_metrics_from_log(log.read_text(encoding="utf-8", errors="replace"))
    return {}


def load_metrics(repro: Path, name: str) -> tuple[dict[str, float], list[str]]:
    """The headline metrics, and the names of those that the run left undefined."""
    path = repro / "predictions" / "metrics.json"
    if not path.exists():
        return parse_metrics_from_log(find_log(name, run_id=repro.name)), []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        metrics = {k: round(float(v), 6) for k, v in raw.items() if v is not None}
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError(f"unreadable metrics: {path}: {error}") from error
    return metrics, sorted(raw.keys() - metrics.keys())


def tested_weights(repro: Path) -> str:
    """One line on the weights behind the metrics; empty for runs that did not record them."""
    path = repro / "predictions" / "test_weights.json"
    if not path.exists():
        return ""
    weights = json.loads(path.read_text(encoding="utf-8"))
    if weights["checkpoint"] is not None:
        return f"- metrics は checkpoint `{weights['checkpoint']}` での test の値。\n"
    return (
        f"- metrics は学習の最後の重み（{weights['completed_epochs']} epoch、{weights['optimizer_steps']} step）での"
        " test の値。validation で選んだ checkpoint の値ではない。\n"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="?", help="queue job name (e.g. i525_asym)")
    p.add_argument("--repro-dir", type=Path, help="explicit .training_queue/repro/<jobid>")
    p.add_argument("--task", required=True)
    p.add_argument("--papers", nargs="*", default=[])
    p.add_argument("--id", help="node id (default: run-<name>)")
    p.add_argument("--issue", type=int)
    p.add_argument("--provider", choices=sorted(PROVIDERS))
    p.add_argument("--date", help="actual experiment date; overrides bundle capture date")
    p.add_argument("--status", choices=sorted(STATUSES), default="done")
    p.add_argument("--force", action="store_true", help="overwrite existing node / bundle")
    args = p.parse_args()
    if args.date and not iso_date(args.date):
        p.error("date must be YYYY-MM-DD")
    if args.issue is not None and args.issue <= 0:
        p.error("issue must be positive")

    repro = args.repro_dir
    if repro is None and args.name:
        repro = find_repro_dir(args.name)
    if repro is None or not repro.exists():
        p.error("could not locate a repro dir; pass a job name or --repro-dir")

    run = {}
    run_json = repro / "run.json"
    if run_json.exists():
        run = json.loads(run_json.read_text(encoding="utf-8"))

    name = args.name or run.get("name") or repro.name
    provider = args.provider or run.get("provider")
    issue = args.issue
    if issue is None and str(run.get("issue", "")).isdigit():
        issue = int(run["issue"])
    cmd = run.get("command", "")
    config = config_from_command(cmd) or {"model": "", "loss": "", "data": ""}

    node_id = args.id or f"run-{name.replace('_', '-')}"
    with registration_lock():
        # Tie runs/ to the same knowledge base as nodes/ (honors KNOWLEDGE_DIR).
        run_dir = nodes_dir().parent / "runs" / node_id
        meta = {"id": node_id, "type": "run", "task": args.task, "papers": args.papers}
        check_identity(meta)
        # Validate the complete proposed bundle before allocating or copying.
        # Raw predictions remain at the source; they are never promoted to Git.
        sources = {fn: repro / fn for fn in BUNDLE_FILES if (repro / fn).exists()}
        sources.update({fn: repro / "predictions" / fn for fn in METRIC_FILES if (repro / "predictions" / fn).exists()})
        for fn, src in sources.items():
            if src.is_symlink() or not src.is_file():
                p.error(f"not a regular bundle file: {src}")
            reason = removal_reason(Path(fn), src.stat().st_size)
            if reason:
                p.error(f"bundle rejected before copying: {src}: {reason}")
        try:
            metrics, undefined = load_metrics(repro, name)
        except ValueError as exc:
            p.error(str(exc))
        existing = {path.relative_to(run_dir).as_posix(): path for path in run_dir.rglob("*") if path.is_file()}
        proposed = {**existing, **sources}
        if sum(path.stat().st_size for path in proposed.values()) > RUN_LIMIT:
            p.error("bundle rejected before copying: run exceeds 2 MiB")
        try:
            node_path = prepare_node(meta, args.force)
        except ValueError as exc:
            p.error(str(exc))
        if (run_dir.exists() or node_path.exists()) and not args.force:
            p.error(f"{node_id} already registered (use --force)")
        run_dir.mkdir(parents=True, exist_ok=True)

        copied: list[str] = []
        for fn, src in sources.items():
            shutil.copy2(src, run_dir / fn)
            copied.append(fn)

        try:
            rel_run_dir = run_dir.relative_to(repo_root())
        except ValueError:
            rel_run_dir = run_dir
        artifacts: dict[str, str] = {"run_dir": str(rel_run_dir)}
        log = find_log(name, run_id=repro.name)
        if log and log.exists():
            artifacts["log"] = portable_path(log)
        out_txt = repro / "output_dir.txt"
        if out_txt.exists():
            odir = out_txt.read_text(encoding="utf-8").strip()
            if odir:
                artifacts["output_dir"] = portable_output_dir(odir, run)

        repro_meta = {k: run[k] for k in ("commit", "branch", "remote") if run.get(k)}
        if cmd:
            repro_meta["command"] = cmd

        meta["title"] = name
        if issue is not None:
            meta["issue"] = issue
        if provider:
            meta["provider"] = provider
        if run.get("session"):
            meta["session"] = run["session"]
        date = args.date or (run.get("captured_at") or "")[:10]
        if date:
            meta["date"] = date
        meta["status"] = args.status
        meta["config"] = config
        meta["metrics"] = metrics
        if repro_meta:
            meta["repro"] = repro_meta
        meta["artifacts"] = artifacts
        meta["parents"] = []
        meta["relations"] = []
        meta["tags"] = []

        body = (
            "## 考察 / Findings\n\n"
            f"<!-- run `{name}` の結果と考察を書く。parents/tags も埋め、"
            " 主要 metrics は frontmatter と一致させること。 -->\n"
            f"{tested_weights(repro)}"
        )
        write_node(node_path, meta, body)

    def _rel(path: Path) -> Path:
        try:
            return path.relative_to(repo_root())
        except ValueError:
            return path

    print(f"registered {node_id}")
    print(f"  node:   {_rel(node_path)}")
    print(f"  bundle: {rel_run_dir} (copied: {', '.join(copied) or 'nothing'})")
    raw_predictions = repro / "predictions" / "pred_test.npz"
    if raw_predictions.exists():
        print(f"  not copied (raw predictions): {raw_predictions}")
    if run.get("untracked_files") or run.get("unsaved_files"):
        print(f"  not copied (untracked files of the run; knowledge/ is public): {repro / 'untracked.json'}")
    print(f"  metrics: {len(metrics)} | config: {list(config)}")
    if undefined:
        print(f"  not recorded (undefined in metrics.json): {', '.join(undefined)}")
    print("Next: write the 考察 body, set parents/tags, then run kg_validate.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
