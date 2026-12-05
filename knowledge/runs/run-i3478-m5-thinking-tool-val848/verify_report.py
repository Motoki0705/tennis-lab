"""Verify the saved M4 and M5 validation outputs and repeat strict scoring."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.contact_tool import parse_contact_tool
from src.tasks.event_vlm.evaluation.inference import candidate_seed
from src.tasks.event_vlm.evaluation.scoring import (
    RawPrediction,
    parse_prediction,
    read_raw,
    score,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def verify_file(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        found = hashlib.file_digest(handle, "sha256").hexdigest()
    require(found == expected, f"{path}: incorrect SHA-256")


def compare_metrics(actual: Any, saved: Any, field: str) -> None:
    if isinstance(saved, dict) and isinstance(actual, dict):
        require(actual.keys() == saved.keys(), f"Metric fields differ at {field}")
        for key in saved:
            compare_metrics(actual[key], saved[key], f"{field}.{key}")
    elif isinstance(saved, float) and isinstance(actual, float):
        # The pinned M5 image and replay environment use different Python sum implementations.
        require(
            math.isclose(actual, saved, rel_tol=1e-12, abs_tol=1e-13),
            f"Metric differs at {field}",
        )
    else:
        require(actual == saved, f"Metric differs at {field}")


def verify_run(
    result: Path, pins: dict[str, Any], order: str, dataset: str
) -> tuple[list[RawPrediction], dict[str, Any]]:
    for name, digest in pins["sha256"].items():
        verify_file(result / name, digest)
    request = load(result / "run_request.json")
    run = load(result / "run.json")
    require(
        request["dataset_sha256"] == dataset
        and request["candidate_order_sha256"] == order
        and run["split"] == "val"
        and all(run[key] == value for key, value in request.items()),
        f"{result}: run identity or request differs",
    )
    rows = sorted(read_raw(result / "raw.jsonl"), key=lambda row: row.sample_index or 0)
    require(
        len(rows) == len({row.candidate_id for row in rows}) == request["count"] == 848
        and [row.sample_index for row in rows] == list(range(848))
        and hashlib.sha256(
            json.dumps([row.candidate_id for row in rows]).encode()
        ).hexdigest()
        == order,
        f"{result}: incorrect candidates or order",
    )
    generation = request["generation"]
    require(
        generation["answer_format"] == "tool_call"
        and generation["enable_thinking"]
        and generation["seed"] == 0
        and generation["max_new_tokens"] == 65536
        and generation["sampling"] == {"temperature": 1.0, "top_k": 20, "top_p": 0.95}
        and run["runtime"]["chat_template_kwargs"]
        == {"enable_thinking": True, "reasoning_effort": "xhigh"},
        f"{result}: incorrect generation settings",
    )
    for row in rows:
        require(
            row.generation.model_dump(mode="json") == generation
            and row.request_seed == candidate_seed(0, row.candidate_id)
            and row.prompt_tokens + generation["max_new_tokens"]
            <= generation["max_length"]
            and row.thinking_end_token_id == 248069
            and row.finish_reason == "stop"
            and row.stop_token_id == 248046
            and not row.tool_parser_mismatch
            and row.final_answer is not None
            and row.final_answer.startswith(pins["answer_prefix"]),
            f"{result}/{row.sample_index}: request, budget, or output differs",
        )
        parse_contact_tool(row.final_answer or "")
    metrics = score(rows)
    compare_metrics(metrics, load(result / "metrics.json"), result.name)
    return rows, metrics


def summarize(rows: list[RawPrediction], metrics: dict[str, Any]) -> dict[str, Any]:
    invalid = Counter()
    for row in rows:
        arguments = parse_contact_tool(row.final_answer or "")
        if parse_prediction(arguments).status == "invalid_label":
            value = json.loads(arguments)
            invalid[value["status"], value["kind"], value["subtype"]] += 1
    return {
        "overall": metrics["overall"],
        "by_source": metrics["by_source"],
        "max_generated_tokens": max(row.generated_tokens for row in rows),
        "invalid_arguments": [
            {"status": status, "kind": kind, "subtype": subtype, "count": count}
            for (status, kind, subtype), count in invalid.most_common()
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m5", type=Path)
    parser.add_argument("m4", type=Path)
    parser.add_argument("context_report", type=Path)
    parser.add_argument(
        "--pins",
        type=Path,
        default=Path(__file__).with_name("verification-inputs.json"),
    )
    args = parser.parse_args()
    pins = load(args.pins)
    order = pins["candidate_order_sha256"]
    dataset = pins["dataset_sha256"]
    m5, m5_metrics = verify_run(args.m5, pins["m5"], order, dataset)
    m4, m4_metrics = verify_run(args.m4, pins["m4"], order, dataset)
    verify_file(args.context_report, pins["m5"]["context_sha256"])
    context = load(args.context_report)
    require(
        context["dataset_sha256"] == dataset
        and context["candidate_order_sha256"] == order
        and len(context["samples"]) == len(m5)
        and all(
            sample["index"] == row.sample_index
            and sample["source"] == row.source
            and sample["prompt_tokens"] == row.prompt_tokens
            for sample, row in zip(context["samples"], m5, strict=True)
        ),
        "CPU input lengths differ from the evaluation",
    )
    pair_fields = (
        "candidate_id",
        "dataset_sha256",
        "source",
        "reference",
        "label_disputed",
        "input",
        "input_sha256",
        "question_sha256",
        "visual_tokens",
        "request_seed",
    )
    for left, right in zip(m4, m5, strict=True):
        require(
            all(getattr(left, key) == getattr(right, key) for key in pair_fields),
            f"Comparison input differs at index {left.sample_index}",
        )
    print(
        json.dumps(
            {
                "matched_rows": len(m5),
                "m4": summarize(m4, m4_metrics),
                "m5": summarize(m5, m5_metrics),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
