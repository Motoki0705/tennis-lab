"""S0 preflight, S1 comparison, S2 extremes and full extraction on meiji-ia."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.utils.io import save_json

from ..generate_dataset.dataset import publish
from .inputs import (
    INPUT_SHA,
    Batch,
    Row,
    VideoInputs,
    encode,
    processor_from_cache,
    token_info,
)
from .prefill import differences, full_forward, overlap, prefill, selections
from .runtime import environment, frozen_model, verified_snapshot
from .store import (
    bind_version,
    check_example,
    example_key,
    finish,
    metadata,
    save_example,
)


def stats(start: float) -> Row:
    torch.cuda.synchronize()
    return dict(
        seconds=time.monotonic() - start,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )


def compare(model: Any, batch: Batch, chunk: int) -> Row:
    def measured(
        size: int | None,
    ) -> tuple[torch.Tensor, dict[int, list[torch.Tensor]], Row]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with selections(model) as trace:
            states = (
                full_forward(model, batch)
                if size is None
                else prefill(model, batch, size)
            )
        return states, trace, stats(start)

    a, reference, full_stats = measured(None)
    b, split, split_stats = measured(chunk)
    rates = {str(i): overlap(reference[i], split[i]) for i in reference}
    mask = batch["mm_token_type_ids"] == 2
    return dict(
        **token_info(batch),
        full=full_stats,
        split=split_stats,
        all_tokens=differences(a, b),
        video=differences(a[mask], b[mask]),
        qsa_recall=rates,
        mean_qsa_recall=sum(rates.values()) / len(rates),
    )


def extract_one(
    source: VideoInputs,
    row: Row,
    destination: Path,
    identity: Row,
    processor: Any,
    model: Any,
) -> Row:
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    table = source.read(row)
    expected = metadata(row, table, identity)
    reuse = (destination / example_key(row)).exists()
    if not reuse:
        if (destination / "manifest.json").exists():
            raise ValueError("Missing example in finalized feature version")
        batch = encode(processor, source.decode(row, table))
        states = prefill(model, batch, identity["chunk"])
        features = states[batch["mm_token_type_ids"] == 2].reshape(expected["shape"])
        save_example(
            destination,
            features,
            {
                **expected,
                **token_info(batch),
                **stats(start),
                "job": os.environ["LSB_JOBID"],
            },
        )
    record = check_example(destination, expected)
    print(
        json.dumps(dict(**record, reused=reuse, wall_seconds=time.monotonic() - start)),
        flush=True,
    )
    return record


def run(stage: str, data: Path, cache: Path, destination: Path, chunk: int) -> Row:
    start = time.monotonic()
    env = environment()
    source = VideoInputs(data)
    if stage == "s0":
        source.verify()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (
            TemporaryDirectory(dir=destination.parent) as scratch,
            publish(Path(scratch) / "probe", shared=True),
        ):
            pass
    snapshot, weights = verified_snapshot(cache)
    processor = processor_from_cache(cache)
    model, frozen = frozen_model(snapshot)
    identity = dict(
        version=destination.name, chunk=chunk, frozen=frozen, **env, **weights
    )
    report: Row = dict(
        stage=stage,
        job=os.environ["LSB_JOBID"],
        identity=identity,
        input_manifest_sha256=INPUT_SHA,
        setup=stats(start),
    )
    samples = [
        next(r for r in source.rows if r["clip"] == clip and r["camera"] == "cam0")
        for clip in ("clip_057", "clip_035")
    ]
    if stage == "s0":
        report["verified_examples"] = len(source.rows)
    elif stage in {"s1", "s1diag"}:
        row = samples[0]
        batch = encode(processor, source.decode(row, source.read(row))[:64])
        sample = dict(clip=row["clip"], camera=row["camera"], frames=64)
        if stage == "s1diag":
            from .diagnostics import diagnose

            if (
                batch["input_ids"].shape != (1, 11028)
                or len(model.language_model.layers) != 40
            ):
                raise ValueError("Expected the 11,028-token S1 input and 40 LM layers")
            report["diagnostic"] = dict(
                **sample, **token_info(batch), **diagnose(model, batch, chunk)
            )
        else:
            report["comparison"] = dict(**sample, **compare(model, batch, chunk))
    else:
        bind_version(destination, identity)
        records = [
            extract_one(source, r, destination, identity, processor, model)
            for r in (samples if stage == "s2" else source.rows)
        ]
        report["examples"] = records
        if stage == "all":
            report["manifest_sha256"] = finish(destination, identity, records)
    report["total_seconds"] = time.monotonic() - start
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["s0", "s1", "s1diag", "s2", "all"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--chunk", required=True, type=int, choices=[1024, 2048, 4096])
    args = parser.parse_args()
    if args.stage == "s1diag" and args.chunk != 1024:
        parser.error("s1diag requires --chunk 1024")
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    # Disallow SDPA math materialization of [1,16,chunk,L] on a long clip.
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]):
        report = run(args.stage, args.data, args.cache, args.destination, args.chunk)
    save_json(report, output / "summary.json")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("examples", "identity", "diagnostic")
            }
        )
    )


if __name__ == "__main__":
    main()
