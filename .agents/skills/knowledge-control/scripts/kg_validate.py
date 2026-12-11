#!/usr/bin/env python
"""Validate the knowledge library under ``knowledge/``.

Checks node frontmatter, graph edges, the registries (tasks, relation types,
deployed checkpoints), papers, run storage and research record file types.
``--check-summary`` adds the narrative documents. ``--base-ref`` checks immutable
identities, deletion records, metadata of added nodes and, with ``--check-summary``,
summary review declarations against the Git base. Exits non-zero on any error
so it can gate CI and commits.

Usage:
    .venv/bin/python .agents/skills/knowledge-control/scripts/kg_validate.py --check-summary --base-ref origin/main
"""

from __future__ import annotations

import argparse
from pathlib import Path

from kg_artifacts import validate_runs
from kg_changes import validate_added_nodes, validate_summary_review
from kg_citations import load_citations, validate_library
from kg_history import load_base, validate_identity
from kg_lib import load_nodes, nodes_dir, validate
from kg_reading_library import (
    load_reading_library,
    validate_paper_references,
    validate_reading_library,
)
from kg_reference_paths import pinned_path_exists
from kg_registry import load_tasks, validate_registry
from kg_storage import validate_counters
from kg_summary import check_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-summary", action="store_true", help="also check summary.md and the other narrative documents")
    parser.add_argument("--base-ref", help="Git base for identity, deletion and added-node checks (for example origin/main)")
    parser.add_argument("--reference-tree", help="check linked repository paths against this pinned checkout HEAD")
    args = parser.parse_args()
    directory = nodes_dir()
    try:
        if not directory.is_dir():
            raise ValueError(f"{directory}: missing nodes directory")
        for path in directory.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"{path}: symlinks are not allowed in node storage")
        exists = pinned_path_exists(directory.parent.parent.resolve(), args.reference_tree) if args.reference_tree else Path.exists
        nodes = load_nodes(directory)
        res = validate(nodes)
        res.errors.extend(validate_counters(nodes))
        reading_library = load_reading_library()
        papers = list(reading_library.papers.values())
        res.errors.extend(validate_reading_library(reading_library, nodes, exists=exists))
        res.errors.extend(validate_paper_references(nodes, reading_library.papers))
        if not res.errors:
            res.errors.extend(validate_library(load_citations(), papers))
        res.errors.extend(validate_registry(nodes, papers, exists=exists))
        res.errors.extend(validate_runs(directory.parent, nodes, args.base_ref))
        research = directory.parent / "research"
        if research.is_symlink() or (research.exists() and not research.is_dir()):
            raise ValueError(f"{research}: research storage must be a directory")
        for path in sorted(research.rglob("*")):
            if path.is_symlink() or (
                not path.is_dir() and (not path.is_file() or not path.name.endswith(".md"))
            ):
                res.errors.append(f"{path}: research storage only allows regular Markdown (.md) files")
        if args.check_summary:
            res.errors.extend(check_summary(exists=exists))
        if args.base_ref:
            base = load_base(args.base_ref)
            res.errors.extend(validate_identity(nodes, base))
            errors, warnings = validate_added_nodes(nodes, base, load_tasks(exists=exists)[0])
            res.errors.extend(errors)
            res.warnings.extend(warnings)
            if args.check_summary:
                res.errors.extend(validate_summary_review(nodes, base))
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1
    for w in res.warnings:
        print(f"WARN: {w}")
    for e in res.errors:
        print(f"ERROR: {e}")

    runs = sum(1 for n in nodes if n.type == "run")
    groups = sum(1 for n in nodes if n.type == "group")
    print(
        f"\n{len(nodes)} nodes ({runs} run, {groups} group) in {directory} — "
        f"{len(res.errors)} error(s), {len(res.warnings)} warning(s)."
    )
    if not args.base_ref:
        print("NOTE: no --base-ref; identity, deletion-record, added-node and summary-review checks were skipped.")
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
