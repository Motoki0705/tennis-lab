#!/usr/bin/env python
"""Search the local reading library and return ranked papers as JSON."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, cast

from kg_lib import Node, nodes_dir, parse_node
from kg_query import issues as node_issues
from kg_reading import JsonArgumentParser
from kg_reading_library import (
    READING_STATES,
    RECORD_IDS,
    WRITERS,
    ReadingLibrary,
    load_reading_library,
    reading_root,
    validate_reading_library,
)
from kg_registry import load_deployments, registry_dir
from kg_schema import ID_RE, TASK_RE, iso_date

JAPANESE_RUN = re.compile(r"([ぁ-ゖァ-ヺー々〆〇\u3400-\u4dbf\u4e00-\u9fff]+)")
HIRAGANA = re.compile(r"[ぁ-ゖ]")
WORD = re.compile(r"[^\W_]+")
KANA_FOLD = {code: code + 0x60 for code in range(0x3041, 0x3097)}
TERM_WEIGHTS = {
    "word": 2.0, "latin-3": 0.25, "ja-1": 1.0, "ja-2": 0.35, "ja-3": 0.5,
    "ja-content-2": 0.65, "ja-content-3": 1.0, "equivalent": 3.0,
}
FIELD_WEIGHTS = {
    "title": 2.0, "authors": 1.0, "summary": 1.5, "note": 1.5, "relation": 1.0, "adoption": 0.8, "identifier": 1.5,
}
# Standard BM25 constants for one occurrence. Field lengths count distinct terms.
BM25_K1 = 1.2
BM25_B = 0.75
# Vocabulary entries apply to text on both sides. No entry identifies a paper.
EQUIVALENT_TERMS = (
    ("正解率", "正答率", "accuracy"),
    ("外れ値", "アウトライア", "outlier", "outliers"),
    ("チャネル", "チャンネル", "channel", "channels"),
    ("重み減衰", "ウェイトディケイ", "重みを縮める", "weight decay"),
    ("バウンディングボックス", "境界箱", "bounding box", "bbox"),
    ("混合比", "混ぜる比率", "混ぜる割合", "mixture ratio"),
    ("近接", "接近", "絡み合う", "close interaction"),
    ("複数人物", "複数人", "複数の人", "二人", "2人", "multi-person"),
)
Term = tuple[str, str]
Span = tuple[Term, int, int]
Endpoint = tuple[str, str]


@dataclass
class PaperRecords:
    paper: Node
    notes: list[Node] = field(default_factory=list)
    relations: list[tuple[Endpoint, Node]] = field(default_factory=list)

    @property
    def reading_dates(self) -> list[str]:
        return [event["date"] for event in self.paper.meta["reading"] if "date" in event]

    @property
    def adoptions(self) -> dict[str, list[dict[str, str]]]:
        return cast(dict[str, list[dict[str, str]]], self.paper.meta.get("adoptions", {}))

    def by_writer(self, author: str) -> bool:
        return (
            any(note.meta["author"] == author for note in self.notes)
            or any(relation.meta["author"] == author for _, relation in self.relations)
            or any(event["author"] == author and event["status"] == "read" for event in self.paper.meta["reading"])
            or any(entry["author"] == author for entries in self.adoptions.values() for entry in entries)
        )


def _endpoint(value: dict[str, Any]) -> Endpoint:
    return value["type"], str(value["id"])


def _attached_papers(library: ReadingLibrary, endpoint: Endpoint) -> list[str]:
    kind, target = endpoint
    if kind == "paper":
        return [target]
    if kind == "note":
        return cast(list[str], library.notes[target].meta["papers"])
    return []


def _linked_nodes(library: ReadingLibrary, targets: list[Endpoint]) -> dict[str, Node]:
    wanted = {target for kind, target in targets if kind == "node"}
    scan_issues = any(kind == "issue" for kind, _ in targets)
    for relation in library.relations.values():
        target = relation.meta.get("to")
        if isinstance(target, dict) and target.get("type") == "node" and isinstance(target.get("id"), str):
            wanted.add(target["id"])
    if not wanted and not scan_issues:
        return {}
    # Only an issue lookup needs to read nodes whose IDs were not specified.
    nodes: dict[str, Node] = {}
    for path in sorted(nodes_dir().rglob("*.md")):
        node_id = path.stem.partition("-")[2]
        if node_id in wanted or scan_issues:
            node = parse_node(path)
            if node.id != node_id or node_id in nodes:
                raise ValueError(f"{path}: mismatched or duplicate knowledge node ID {node_id}")
            nodes[node_id] = node
    return nodes


def _code_matches(path: str, target: str) -> bool:
    return path == target or path.startswith(target + "/")


def _paper_references(record: dict[str, Any], location: str) -> set[str]:
    references = record.get("papers", [])
    if not isinstance(references, list) or any(not isinstance(ref, str) for ref in references):
        raise ValueError(f"{location}: papers must be a list of paper IDs")
    return set(references)


def _backlinks(targets: list[Endpoint], nodes: dict[str, Node]) -> dict[Endpoint, set[str]]:
    backlinks: dict[Endpoint, set[str]] = {endpoint: set() for endpoint in targets}
    for (kind, target), papers in backlinks.items():
        if kind == "node" and target in nodes:
            node = nodes[target]
            papers.update(_paper_references(node.meta, str(node.path)))
        elif kind == "issue":
            for node in nodes.values():
                if int(target) in node_issues(node):
                    papers.update(_paper_references(node.meta, str(node.path)))
    code_targets = {target: papers for (kind, target), papers in backlinks.items() if kind == "code"}
    registry = registry_dir()
    if code_targets and (registry.exists() or registry.is_symlink()):
        _, deployments = load_deployments()
        for entry in deployments:
            config = entry.get("config")
            if not isinstance(config, str) or not config:
                raise ValueError("registry/deployments.yaml: deployment needs a config path")
            for target, papers in code_targets.items():
                if _code_matches(config, target):
                    papers.update(_paper_references(entry, f"registry/deployments.yaml: {config}"))
    return backlinks


def _paper_records(library: ReadingLibrary) -> dict[str, PaperRecords]:
    records = {paper_id: PaperRecords(paper) for paper_id, paper in library.papers.items()}
    for note in library.notes.values():
        for paper_id in note.meta["papers"]:
            records[paper_id].notes.append(note)
    for relation in library.relations.values():
        if relation.meta["status"] != "confirmed":
            continue
        source, target = _endpoint(relation.meta["from"]), _endpoint(relation.meta["to"])
        for end, opposite in ((source, target), (target, source)):
            for paper_id in _attached_papers(library, end):
                records[paper_id].relations.append((opposite, relation))
    return records


def _registration_dates() -> dict[str, str]:
    root = reading_root().parent

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, text=True, timeout=15,
            env={**os.environ, "GIT_ALLOW_PROTOCOL": ""},
        ).stdout

    try:
        if git("rev-parse", "--is-shallow-repository").strip() != "false":
            raise ValueError("registration dates require a checkout with full Git history")
        log = git(
            "log", "--first-parent", "--diff-merges=first-parent", "--diff-filter=A", "--no-renames",
            "--format=date:%cs", "--name-only", "--relative", "HEAD", "--", "reading_library/papers/",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("cannot read registration dates from the local Git history") from exc
    dates: dict[str, str] = {}
    day = ""
    for line in log.splitlines():
        if line.startswith("date:"):
            day = line.removeprefix("date:")
        elif line.startswith("reading_library/papers/"):
            # Git traverses from HEAD towards the root. An older addition wins.
            dates[Path(line).stem] = day
    return dates


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


EQUIVALENTS = tuple(
    (group[0], re.compile("|".join(
        rf"(?<![a-z0-9]){re.escape(value)}(?![a-z0-9])" if value.isascii() else re.escape(value.translate(KANA_FOLD))
        for value in group
    )))
    for group in EQUIVALENT_TERMS
)


def _term_spans(text: str, *, query: bool = False) -> Iterator[Span]:
    """Yield each term with the character range it covers in the normalized text."""
    normalized = _normalize(text)
    kana_folded = normalized.translate(KANA_FOLD)
    offset = 0
    for index, segment in enumerate(JAPANESE_RUN.split(normalized)):
        if index % 2:
            folded = kana_folded[offset:offset + len(segment)]
            if not query or len(segment) == 1:
                yield from ((("ja-1", character), offset + i, offset + i + 1) for i, character in enumerate(folded))
            for size in (2, 3):
                for start in range(len(segment) - size + 1):
                    end = start + size
                    gram = folded[start:end]
                    yield (f"ja-{size}", gram), offset + start, offset + end
                    # Kana folding accepts phonetic queries. In documents, kanji
                    # and katakana chunks score above fragments of grammar.
                    if query or not HIRAGANA.search(segment[start:end]):
                        yield (f"ja-content-{size}", gram), offset + start, offset + end
        else:
            for match in WORD.finditer(segment):
                word, start = match.group(), offset + match.start()
                yield ("word", word), start, start + len(word)
                if len(word) >= 4:
                    yield from ((("latin-3", word[i:i + 3]), start + i, start + i + 3) for i in range(len(word) - 2))
        offset += len(segment)
    for name, pattern in EQUIVALENTS:
        yield from ((("equivalent", name), match.start(), match.end()) for match in pattern.finditer(kana_folded))


def _terms(text: str) -> set[Term]:
    return {term for term, _, _ in _term_spans(text)}


def _length_factor(length: int, average: float) -> float:
    """BM25 weight of one occurrence in a field of ``length`` distinct terms."""
    return (BM25_K1 + 1) / (1 + BM25_K1 * (1 - BM25_B + BM25_B * length / average))


def _coverage(spans: list[Span], evidence: dict[Term, float], size: int) -> float:
    """Credit each query character once, with the strongest matched term covering it.

    Overlapping n-grams of one word and the gram families describe the same text.
    Each term spreads its weight over its own span, so a long word counts about
    once instead of once per overlapping n-gram. A term repeated in the query
    covers only its first occurrence, so repeating a word adds nothing.
    """
    credit = [0.0] * size
    counted: set[Term] = set()
    for term, start, end in spans:
        if term in evidence and term not in counted:
            counted.add(term)
            share = evidence[term] / (end - start)
            for position in range(start, end):
                credit[position] = max(credit[position], share)
    return math.fsum(credit)


def _indexed_fields(
    record: PaperRecords, library: ReadingLibrary, author: str | None,
) -> dict[str, set[Term]]:
    paper = record.paper
    relation_text: list[str] = []
    for (kind, target), relation in record.relations:
        if author is None or relation.meta["author"] == author:
            label = library.papers[target].title if kind == "paper" else ""
            relation_text.extend((kind, target, label, relation.meta["kind"], relation.meta["evidence"]))
    return {
        "title": _terms(paper.title),
        "authors": _terms("\n".join(paper.meta["authors"])),
        "summary": _terms("\n".join([*paper.meta["summaries"], paper.body])),
        "note": _terms("\n".join(note.body for note in record.notes if author is None or note.meta["author"] == author)),
        "relation": _terms("\n".join(relation_text)),
        "adoption": _terms("\n".join(
            f"{task}\n{entry['reason']}" for task, entries in record.adoptions.items() for entry in entries
            if author is None or entry["author"] == author
        )),
        "identifier": _terms("\n".join([paper.id, paper.meta["source"], *paper.meta["external_ids"].values()])),
    }


def _matches_related(record: PaperRecords, endpoint: Endpoint, backlinks: set[str]) -> bool:
    kind, target = endpoint
    return record.paper.id in backlinks or any(
        other == endpoint or (kind == other[0] == "code" and _code_matches(other[1], target))
        for other, _ in record.relations
    )


def _in_range(value: str, after: str | None, before: str | None) -> bool:
    return (after is None or after <= value) and (before is None or value <= before)


def _matches_filters(
    record: PaperRecords, args: argparse.Namespace, backlinks: dict[Endpoint, set[str]], registered: str | None,
) -> bool:
    if args.reading_status and record.paper.meta["reading"][-1]["status"] != args.reading_status:
        return False
    if (args.read_from or args.read_to) and not any(
        _in_range(value, args.read_from, args.read_to) for value in record.reading_dates
    ):
        return False
    if (args.registered_from or args.registered_to) and (
        registered is None or not _in_range(registered, args.registered_from, args.registered_to)
    ):
        return False
    if args.author and not record.by_writer(args.author):
        return False
    if args.task and args.task not in record.adoptions:
        return False
    return all(_matches_related(record, endpoint, papers) for endpoint, papers in backlinks.items())


def _search(args: argparse.Namespace) -> dict[str, Any]:
    library = load_reading_library()
    nodes = _linked_nodes(library, args.related)
    errors = validate_reading_library(library, list(nodes.values()))
    if errors:
        raise ValueError("\n".join(errors))
    backlinks = _backlinks(args.related, nodes)
    records = _paper_records(library)
    with_dates = bool(args.registered_from or args.registered_to)
    dates = _registration_dates() if with_dates else {}
    query = _normalize(args.query).translate(KANA_FOLD)
    query_spans = list(_term_spans(args.query, query=True))
    query_terms = {term for term, _, _ in query_spans}
    if query and not query_terms:
        raise ValueError("query has no searchable text")

    fields = {paper_id: _indexed_fields(record, library, args.author) for paper_id, record in records.items()} if query else {}
    counts = Counter(term for by_field in fields.values() for term in set().union(*by_field.values()) & query_terms)
    idf = {term: math.log1p((len(records) - count + 0.5) / (count + 0.5)) for term, count in counts.items()}
    average_length = {
        name: math.fsum(lengths) / len(lengths) if lengths else 1.0
        for name in FIELD_WEIGHTS
        for lengths in [[len(by_field[name]) for by_field in fields.values() if by_field[name]]]
    }

    knowledge_root = reading_root().parent
    results: list[dict[str, Any]] = []
    for paper_id, record in records.items():
        registered = dates.get(paper_id)
        if not _matches_filters(record, args, backlinks, registered):
            continue
        weights: dict[Term, float] = {}
        matched_fields = []
        for name, tokens in fields.get(paper_id, {}).items():
            if matches := query_terms & tokens:
                matched_fields.append(name)
                # A match in a long field is weaker evidence: long notes and relations
                # contain more fragments of any query by chance.
                weight = FIELD_WEIGHTS[name] * _length_factor(len(tokens), average_length[name])
                for term in matches:
                    weights[term] = max(weights.get(term, 0.0), weight)
        if query and not weights:
            continue
        evidence = {term: weight * TERM_WEIGHTS[term[0]] * idf[term] for term, weight in weights.items()}
        score = _coverage(query_spans, evidence, len(query))
        paper = record.paper
        exact = bool(query) and any(query == _normalize(value).translate(KANA_FOLD) for value in (
            paper.title, *paper.meta["authors"], paper.id, paper.meta["source"], *paper.meta["external_ids"].values(),
        ))
        result = {
            "id": paper_id, "title": paper.title, "year": paper.meta["year"], "source": paper.meta["source"],
            "external_ids": paper.meta["external_ids"], "summary": paper.meta["summaries"][-1],
            "path": paper.path.relative_to(knowledge_root).as_posix(),
            "reading_status": paper.meta["reading"][-1]["status"], "read_date": max(record.reading_dates, default=None),
            "exact_match": exact, "matched_fields": matched_fields, "score": round(score, 6),
        }
        if with_dates:
            result["registered_date"] = registered
        results.append(result)

    if query:
        results.sort(key=lambda result: (-result["exact_match"], -result["score"], result["id"]))
    else:
        # The library loader supplies ascending IDs, which break ties here.
        results.sort(key=lambda result: result["read_date"] or "", reverse=True)
    return {"ok": True, "total": len(results), "results": results[:args.limit or None]}


def _related_argument(value: str) -> Endpoint:
    kind, _, target = value.partition(":")
    if kind in RECORD_IDS and RECORD_IDS[kind].fullmatch(target):
        return kind, target
    if kind == "node" and ID_RE.fullmatch(target):
        return kind, target
    if kind in {"issue", "pr"} and re.fullmatch(r"[1-9][0-9]*", target):
        return kind, target
    if kind == "code":
        target = target.removesuffix("/")
        path = PurePosixPath(target)
        if path.parts and not path.is_absolute() and ".." not in path.parts and "\\" not in target and path.as_posix() == target:
            return kind, target
    raise argparse.ArgumentTypeError("expected code:PATH, node:ID, issue:NUMBER, pr:NUMBER, paper:ID or note:ID")


def _parser() -> argparse.ArgumentParser:
    parser: argparse.ArgumentParser = JsonArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("query", nargs="?", default="", help="paper description, title or identifying text")
    parser.add_argument("--reading-status", choices=READING_STATES)
    parser.add_argument("--author", choices=WRITERS, help="writer of a note, reading, adoption or relation")
    parser.add_argument("--task", help="task that adopted the paper")
    parser.add_argument("--related", type=_related_argument, action="append", default=[], metavar="TYPE:TARGET")
    for date_kind in ("read", "registered"):
        parser.add_argument(f"--{date_kind}-from", metavar="YYYY-MM-DD", help="inclusive start date")
        parser.add_argument(f"--{date_kind}-to", metavar="YYYY-MM-DD", help="inclusive end date")
    parser.add_argument("--limit", type=int, default=20, help="maximum number of results, or 0 for all (default: 20)")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.limit < 0:
            raise ValueError("--limit must be nonnegative")
        if args.task is not None and not TASK_RE.fullmatch(args.task):
            raise ValueError("--task must be a task slug")
        for start, end in ((args.read_from, args.read_to), (args.registered_from, args.registered_to)):
            if any(value is not None and not iso_date(value) for value in (start, end)):
                raise ValueError("date bounds must be valid YYYY-MM-DD dates")
            if start and end and start > end:
                raise ValueError("date range start must be on or before its end")
        result = _search(args)
    except (ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
