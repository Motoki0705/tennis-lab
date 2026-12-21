"""Rank the reading-library evaluation queries with two versions of the search CLI.

This reproduces the comparison in ``evidence.md`` (読書ライブラリ検索の順位). Run it
from the repository root with the repository's Python::

    .venv/bin/python scripts/ci_metrics/4762/reading_search_eval.py \\
        --before cf7b7ca53 --after HEAD --corpus 8ff6a1cb5 --previous-corpus 7d528a8de^ \\
        --ranks scripts/ci_metrics/4762/reading-search-ranks.tsv \\
        --growth scripts/ci_metrics/4762/reading-search-growth.tsv

Every input comes from Git: the search scripts of ``--before`` and ``--after``, and
``knowledge/`` of the two corpus revisions. Each implementation runs in its own
interpreter per corpus, which loads, validates and indexes the corpus once and then
answers every query through ``main(["--limit", "0", "--", query])``. The ranks are
those of the command. A query whose paper is not in the corpus has an empty cell;
a registered paper that the search does not return fails the run.

The largest corpus adds each card of the corpus revision's ``knowledge/nodes`` as a
fake paper (title from ``title`` or the node ID, summary from the body or the
title). The growth table samples these fake papers with ``random.Random(seed)``
for seeds 0, 1 and 2.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ".agents/skills/knowledge-control/scripts"
# kg_openalex imports lit_search from the research-session skill of the same revision.
IMPLEMENTATION = (SCRIPTS, ".agents/skills/research-session/scripts")
FIXED = ROOT / "tests/fixtures/knowledge/reading-search-queries.json"
HELDOUT = Path(__file__).with_name("reading-search-heldout.json")
GROWTH_SIZES = (0, 125, 250, 500)
SEEDS = (0, 1, 2)
MODELS = ("before", "after")
# The runner prints one JSON list of ranks; None marks a paper that is not in the corpus.
RUNNER = """
import contextlib, io, json, os, sys
scripts, root, queries = sys.argv[1:4]
sys.path.insert(0, scripts)
os.environ["KNOWLEDGE_DIR"] = root
import kg_search_reading as search
# Load, validate and index the corpus once. main() still ranks each query.
library = search.load_reading_library()
errors = search.validate_reading_library(library, list(search._linked_nodes(library, []).values()))
if errors:
    raise SystemExit("\\n".join(errors))
records = search._paper_records(library)
index_fields = search._indexed_fields
indexed = {}
search.load_reading_library = lambda: library
search.validate_reading_library = lambda *args, **kwargs: []
search._paper_records = lambda _: records
def cached_fields(record, library, author):
    key = (record.paper.id, author)
    if key not in indexed:
        indexed[key] = index_fields(record, library, author)
    return indexed[key]
search._indexed_fields = cached_fields
papers = set(library.papers)
ranks = []
for case in json.loads(open(queries, encoding="utf-8").read()):
    if case["paper_id"] not in papers:
        ranks.append(None)
        continue
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        status = search.main(["--limit", "0", "--", case["query"]])
    if status != 0:
        raise SystemExit(f"search failed with {status} for {case['query']!r}: {output.getvalue()}")
    ids = [result["id"] for result in json.loads(output.getvalue())["results"]]
    if case["paper_id"] not in ids:
        raise SystemExit(f"{case['paper_id']} is registered but not returned for {case['query']!r}")
    ranks.append(ids.index(case["paper_id"]) + 1)
print(json.dumps(ranks))
"""


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def _extract(revision: str, paths: Sequence[str], destination: Path) -> str:
    """Write ``paths`` of ``revision`` under ``destination`` and return the full commit ID."""
    commit = _git("rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    with tarfile.open(fileobj=BytesIO(_git("archive", commit, "--", *paths))) as archive:
        archive.extractall(destination, filter="data")
    return commit


def _knowledge(revision: str, destination: Path) -> str:
    """Extract ``knowledge/`` and the code paths its relations point to, which validation checks."""
    commit = _extract(revision, ["knowledge/reading_library", "knowledge/nodes", "knowledge/registry"], destination)
    targets = sorted({
        relation.meta["to"]["id"] for path in (destination / "knowledge/reading_library/relations").glob("*.md")
        if (relation := _parse_node(path)).meta["to"]["type"] == "code"
    })
    if targets:
        _extract(commit, targets, destination)
    return commit


def _parse_node(path: Path) -> Any:
    sys.path.insert(0, str(ROOT / SCRIPTS))
    from kg_lib import parse_node  # type: ignore[import-not-found]

    return parse_node(path)


def _fake_papers(nodes: Path) -> list[dict[str, Any]]:
    papers = []
    for index, path in enumerate(sorted(nodes.rglob("*.md"))):
        node = _parse_node(path)
        title = str(node.meta.get("title") or node.id)
        identity = f"paper-2000-fake-node-{index:04d}"
        doi = f"10.5555/{identity}"
        papers.append({
            "id": identity, "type": "paper", "schema_version": 1, "author": "ai", "title": title,
            "year": 2000, "authors": ["Fake Node"], "source": f"https://doi.org/{doi}",
            "external_ids": {"doi": doi}, "summaries": [node.body or title],
            "registrations": [{"source": "ai_registration"}], "reading": [{"author": "ai", "status": "unverified"}],
        })
    return papers


def _corpus(source: Path, destination: Path, fakes: Sequence[dict[str, Any]]) -> Path:
    """Copy an extracted checkout with ``fakes`` added and return its knowledge root."""
    shutil.copytree(source, destination, symlinks=True)
    for paper in fakes:
        text = f"---\n{yaml.safe_dump(paper, allow_unicode=True)}---\n"
        (destination / "knowledge/reading_library/papers" / f"{paper['id']}.md").write_text(text, encoding="utf-8")
    return destination / "knowledge"


def _ranks(scripts: Path, corpus: Path, queries: Path) -> list[int | None]:
    completed = subprocess.run(
        [sys.executable, "-I", "-c", RUNNER, str(scripts), str(corpus), str(queries)],
        check=False, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"{scripts} on {corpus.name} exited {completed.returncode}: {completed.stderr.strip()}")
    ranks: list[int | None] = json.loads(completed.stdout)
    return ranks


def _stats(ranks: Sequence[int | None]) -> dict[str, float]:
    known = [rank for rank in ranks if rank is not None]
    return {
        "queries": len(known), "top1": sum(rank == 1 for rank in known), "top5": sum(rank <= 5 for rank in known),
        "mrr": round(sum(1 / rank for rank in known) / len(known), 3), "worst": max(known),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", required=True, help="revision of the search scripts before the change")
    parser.add_argument("--after", required=True, help="revision of the search scripts after the change")
    parser.add_argument("--corpus", required=True, help="revision of knowledge/ for the current corpus")
    parser.add_argument("--previous-corpus", required=True, help="revision of knowledge/ for the smaller corpus")
    parser.add_argument("--ranks", required=True, type=Path, help="TSV of every query's rank")
    parser.add_argument("--growth", required=True, type=Path, help="TSV of the fake-paper growth runs")
    parser.add_argument("--jobs", type=int, default=2, help="interpreters running at once (default: 2)")
    args = parser.parse_args(argv)

    sets = [("fixture", case | {"kind": "fixed"}) for case in json.loads(FIXED.read_text(encoding="utf-8"))]
    sets += [("heldout", case) for case in json.loads(HELDOUT.read_text(encoding="utf-8"))]
    with tempfile.TemporaryDirectory(prefix="reading-search-eval-") as temporary:
        work = Path(temporary)
        queries = work / "queries.json"
        queries.write_text(json.dumps([case for _, case in sets], ensure_ascii=False), encoding="utf-8")
        commits = {model: _extract(revision, IMPLEMENTATION, work / model) for model, revision in (
            ("before", args.before), ("after", args.after),
        )}
        commits["corpus"] = _knowledge(args.corpus, work / "current")
        commits["previous corpus"] = _knowledge(args.previous_corpus, work / "previous")
        fakes = _fake_papers(work / "current/knowledge/nodes")
        corpora = {
            "current": work / "current/knowledge",
            "previous": work / "previous/knowledge",
            "fake-all": _corpus(work / "current", work / "fake-all", fakes),
        }
        samples = {(size, seed): random.Random(seed).sample(range(len(fakes)), size) for size in GROWTH_SIZES[1:] for seed in SEEDS}
        for (size, seed), picked in samples.items():
            corpora[f"fake-{size}-{seed}"] = _corpus(
                work / "current", work / f"fake-{size}-{seed}", [fakes[index] for index in sorted(picked)],
            )
        jobs = [(model, name) for name in corpora for model in MODELS]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = dict(zip(jobs, pool.map(
                lambda job: _ranks(work / job[0] / SCRIPTS, corpora[job[1]], queries), jobs,
            ), strict=True))
        papers = {name: len(list(path.glob("reading_library/papers/*.md"))) for name, path in corpora.items()}

    columns = [("current", papers["current"]), ("previous", papers["previous"]), ("fake-all", papers["fake-all"])]
    with args.ranks.open("w", encoding="utf-8") as output:
        output.write("\t".join(["set", "kind", "paper_id", "query", *(
            f"{model}_{count}" for _, count in columns for model in MODELS
        )]) + "\n")
        for index, (group, case) in enumerate(sets):
            cells = ["" if (rank := results[(model, name)][index]) is None else str(rank) for name, _ in columns for model in MODELS]
            output.write("\t".join([group, case["kind"], case["paper_id"], case["query"], *cells]) + "\n")
    with args.growth.open("w", encoding="utf-8") as output:
        output.write("fake_papers\tseed\tmodel\tqueries\ttop1\ttop5\tmrr\tworst\n")
        runs: list[tuple[int, str, str]] = [
            (0, "", "current"), *((size, str(seed), f"fake-{size}-{seed}") for size, seed in samples),
            (len(fakes), "", "fake-all"),
        ]
        for count, label, name in runs:
            for model in MODELS:
                stats = _stats(results[(model, name)])
                output.write("\t".join(map(str, (count, label, model, *stats.values()))) + "\n")

    print("| Commit | |\n|---|---|")
    print("\n".join(f"| {name} | `{commit[:9]}` |" for name, commit in commits.items()))
    print("\n| Queries | Papers | Model | Top 1 | Top 5 | MRR | Worst |\n|---|---:|---|---:|---:|---:|---:|")
    for group in ("fixture", "heldout"):
        indices = [index for index, (name, _) in enumerate(sets) if name == group]
        for name, count in columns:
            for model in MODELS:
                stats = _stats([results[(model, name)][index] for index in indices])
                print(f"| {group} {stats['queries']} | {count} | {model} | {stats['top1']} | {stats['top5']} | {stats['mrr']:.3f} | {stats['worst']} |")
    sizes = [0, *GROWTH_SIZES[1:], len(fakes)]
    print("\n| Fake papers | " + " | ".join(map(str, sizes)) + " |\n|---|" + "---:|" * len(sizes))
    for metric in ("mrr", "top5"):
        for model in MODELS:
            means = []
            for size in sizes:
                names = [name for run_size, _, name in runs if run_size == size]
                means.append(sum(_stats(results[(model, name)])[metric] for name in names) / len(names))
            print(f"| {metric} ({model}) | " + " | ".join(f"{mean:.3f}".rstrip("0").rstrip(".") for mean in means) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
