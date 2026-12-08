"""Acquire, screen and audit a pilot corpus of tennis prose."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.domain_corpus import (
    wide_audit,
    wide_pilot,
    wide_pmc,
    wide_review,
    wide_wikipedia,
)
from src.tasks.event_vlm.domain_corpus.collector import Collector
from src.tasks.event_vlm.domain_corpus.curation_jobs import publish_json
from src.tasks.event_vlm.domain_corpus.curation_release import BodyTokenizer
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import (
    EvaluationIndex,
    file_hash,
    load_meiji_evaluation,
    with_sft_evaluation,
)
from src.tasks.event_vlm.domain_corpus.schemas import Language, Split
from src.tasks.event_vlm.domain_corpus.store import (
    CorpusStore,
    exclusive_file,
    validate_id,
)
from src.tasks.event_vlm.domain_corpus.wide_inputs import (
    existing_sources,
    pmc_sources,
    wiki_sources,
)
from src.tasks.event_vlm.domain_corpus.wide_supply import (
    WIKI_AGENT,
    SupplyLimit,
    WideDownloads,
)
from src.utils.io import load_json
from src.utils.paths import PROJECT_ROOT


def _wikipedia(args: argparse.Namespace) -> None:
    store = CorpusStore(args.version)
    root = store.request_state_dir.parent / args.version
    with exclusive_file(root / "locks" / f"wiki-{args.language}.lock"):
        wide_wikipedia.collect_wikipedia(
            WideDownloads(root, Collector(store, user_agent=WIKI_AGENT)),
            args.language,
            index_only=args.index_only,
            category_source=args.category_source,
        )


def _pmc(args: argparse.Namespace) -> None:
    prior = (
        (args.prior_inventory, args.inventory_sha256)
        if args.prior_inventory is not None
        else None
    )
    store = CorpusStore(args.version)
    root = store.request_state_dir.parent / args.version
    with exclusive_file(root / "locks" / "pmc.lock"):
        wide_pmc.collect_pmc(
            WideDownloads(root, Collector(store)), prior_inventory=prior
        )


def _load_evaluation(config: dict[str, Any]) -> EvaluationIndex:
    pinned = config["meiji"]
    if not isinstance(pinned, dict):
        raise ValueError("meiji evaluation must be an object")
    unexpected = set(pinned) - {"match_directory", "teacher_files"}
    if unexpected:
        raise ValueError(f"Unexpected meiji evaluation keys: {', '.join(sorted(unexpected))}")
    evaluation = load_meiji_evaluation(
        PROJECT_ROOT / pinned["match_directory"],
        [PROJECT_ROOT / name for name in pinned["teacher_files"]],
    )
    sft = config["known_sft_evaluation"]
    return with_sft_evaluation(
        evaluation,
        PROJECT_ROOT / sft["manifest"],
        manifest_sha256=sft["manifest_sha256"],
        checksums_sha256=sft["sha256sums_sha256"],
    )


def _population(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    config = load_json(args.inputs)
    evaluation = _load_evaluation(config)
    store = CorpusStore(args.version)
    root = store.request_state_dir.parent / args.version
    lang_manifests: dict[Language, str | None] = {
        "ja": args.wiki_ja_manifest_sha256,
        "en": args.wiki_en_manifest_sha256,
    }
    with exclusive_file(root / "locks" / f"{validate_id(args.stage)}.lock"):
        previous = config["collection"]
        existing, blocked, hashes = existing_sources(
            store.registry_dir.parent.parent,
            previous["version"],
            previous["selection_sha256"],
            previous["manifest_sha256"],
        )
        sources = [*existing, *pmc_sources(root, args.pmc_manifest_sha256)]
        for language, digest in lang_manifests.items():
            if digest is not None:
                sources.extend(wiki_sources(root, language, digest))
        reference = config["previous_holdout_groups"]
        if set(reference["dev"]) & set(reference["test"]):
            parser.error("previous dev and test groups overlap")
        inherited: dict[str, Split] = {source.group: "train" for source in existing}
        inherited.update({name: "dev" for name in reference["dev"]})
        inherited.update({name: "test" for name in reference["test"]})
        result = wide_pilot.prepare_population(
            store,
            sources,
            evaluation,
            BodyTokenizer("M2", args.hub_cache),
            inherited,
            {
                "config_sha256": file_hash(args.inputs),
                "collection": hashes,
                "collection_not_selected": blocked,
                "pmc_manifest_sha256": args.pmc_manifest_sha256,
                "wikimedia_manifest_sha256": lang_manifests,
            },
            stage=args.stage,
        )
    path = root / args.stage / "population.json"
    print(
        f"{result['candidate_train_tokens']} candidate train tokens; SHA-256 {file_hash(path)}"
    )


def _draw(args: argparse.Namespace) -> None:
    if file_hash(args.population) != args.sha256:
        raise ValueError("population changed before audit registration")
    population = load_json(args.population)
    receipt = args.population.with_name(f"audit-{args.stage}-draw.json")
    draw = wide_audit.audit_draw(population["sections"], args.sha256, args.stage)
    publish_json(receipt, draw)
    print(f"{receipt.name} SHA-256 {file_hash(receipt)}")


def _prepare_review(args: argparse.Namespace) -> None:
    plan = wide_review.prepare_review(
        args.population,
        args.population_sha256,
        args.draw,
        args.draw_sha256,
        args.inputs,
        BodyTokenizer("M2", args.hub_cache),
    )
    value = load_json(plan)
    print(
        f"review plan {file_hash(plan)}: {len(value['batches'])} packets, estimate {value['estimate']}"
    )


def _run_review(args: argparse.Namespace) -> None:
    result = wide_review.run_review(
        args.plan, args.registration, args.draw, args.parallel
    )
    print(f"review result SHA-256 {file_hash(result)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    wiki = commands.add_parser("wikipedia", help="read versioned Wikimedia dumps")
    wiki.add_argument("--version", required=True)
    wiki.add_argument(
        "--language", required=True, choices=tuple(wide_wikipedia.DUMP_DATES)
    )
    wiki.add_argument("--index-only", action="store_true")
    wiki.add_argument(
        "--category-source", choices=("tables", "articles"), default="tables"
    )
    wiki.set_defaults(action=_wikipedia)

    pmc = commands.add_parser("pmc", help="acquire a fixed CC BY sample")
    pmc.add_argument("--version", required=True)
    pmc.add_argument("--prior-inventory", type=Path)
    pmc.add_argument("--inventory-sha256")
    pmc.set_defaults(action=_pmc)

    population = commands.add_parser(
        "population", help="screen the pinned source manifests"
    )
    population.add_argument("--version", required=True)
    population.add_argument("--inputs", type=Path, required=True)
    population.add_argument("--hub-cache", type=Path, required=True)
    population.add_argument("--stage", required=True)
    population.add_argument("--pmc-manifest-sha256", required=True)
    population.add_argument("--wiki-ja-manifest-sha256")
    population.add_argument("--wiki-en-manifest-sha256")
    population.set_defaults(action=lambda args: _population(args, population))

    draw = commands.add_parser("draw", help="freeze the source-group audit sample")
    draw.add_argument("--population", type=Path, required=True)
    draw.add_argument("--sha256", required=True)
    draw.add_argument("--stage", choices=("comparison", "acceptance"), required=True)
    draw.set_defaults(action=_draw)

    review = commands.add_parser("review", help="prepare or run the registered review")
    phases = review.add_subparsers(dest="phase", required=True)
    prepare = phases.add_parser("prepare")
    prepare.add_argument("--population", type=Path, required=True)
    prepare.add_argument("--population-sha256", required=True)
    prepare.add_argument("--draw", type=Path, required=True)
    prepare.add_argument("--draw-sha256", required=True)
    prepare.add_argument("--inputs", type=Path, required=True)
    prepare.add_argument("--hub-cache", type=Path, required=True)
    prepare.set_defaults(action=_prepare_review)
    run = phases.add_parser("run")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--registration", type=Path, required=True)
    run.add_argument("--draw", type=Path, required=True)
    run.add_argument("--parallel", type=int, default=4)
    run.set_defaults(action=_run_review)

    args = parser.parse_args()
    if args.command == "pmc" and (args.prior_inventory is None) != (
        args.inventory_sha256 is None
    ):
        pmc.error("--prior-inventory and --inventory-sha256 must be passed together")
    try:
        args.action(args)
    except (
        wide_pmc.PmcUnavailable,
        wide_wikipedia.WikiUnavailable,
        SupplyLimit,
    ) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
