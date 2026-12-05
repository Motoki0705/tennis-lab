"""Rescore the pinned M4 evaluations and check the comparison inputs."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.tasks.event_vlm.contact_tool import parse_contact_tool
from src.tasks.event_vlm.evaluation.inference import candidate_seed
from src.tasks.event_vlm.evaluation.scoring import read_raw, score


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def verify_files(directory, expected):
    for name, pin in expected.items():
        with (directory / name).open("rb") as handle:
            found = hashlib.file_digest(handle, "sha256").hexdigest()
        require(found == pin, f"{directory.name}/{name}: incorrect SHA-256")


def verify_run(root, name, pins, experiment):
    directory = root / name
    verify_files(directory, pins["sha256"])
    status = load(directory / "status.json")
    require(
        status["lsf_job_id"] == pins["lsf_job_id"]
        and status["run_id"] == pins["run_id"]
        and status["git"]["commit"] == experiment["evaluation_commit"]
        and status["state"] == "completed"
        and status["exit_code"] == 0
        and bool(status["outputs"]["last_saved_at"]),
        f"{name}: terminal record differs",
    )
    request = load(directory / "run_request.json")
    run = load(directory / "run.json")
    require(
        run["split"] == "val"
        and request["dataset_sha256"] == experiment["val_manifest_sha256"]
        and request["model_files_sha256"] == experiment["model_files_sha256"],
        f"{name}: dataset or model identity differs",
    )
    require(
        all(run[key] == value for key, value in request.items()),
        f"{name}: request differs",
    )
    rows = read_raw(directory / "raw.jsonl")
    require(len(rows) == pins["rows"] == run["count"], f"{name}: wrong row count")
    require(
        {row.sample_index for row in rows} == set(range(len(rows))),
        f"{name}: missing index",
    )
    generation = request["generation"]
    thinking = generation["enable_thinking"]
    runtime = run["runtime"]
    require(
        runtime["tool_choice"]["function"]["name"] == "submit_contact"
        and not runtime["parallel_tool_calls"]
        and runtime["tools"][0]["function"]["strict"],
        f"{name}: wrong tool protocol",
    )
    for row in rows:
        require(
            row.prompt_tokens + generation["max_new_tokens"]
            <= generation["max_length"],
            f"{name}/{row.sample_index}: insufficient generation budget",
        )
        require(
            row.finish_reason == "stop"
            and row.stop_token_id == 248046
            and not row.tool_parser_mismatch,
            f"{name}/{row.sample_index}: stop or parser contract differs",
        )
        answer = row.text
        if thinking:
            answer = row.final_answer or ""
            require(
                row.thinking_end_token_id == 248069
                and row.request_seed == candidate_seed(0, row.candidate_id)
                and answer.startswith("\n\n<tool_call>"),
                f"{name}/{row.sample_index}: seed or thinking boundary differs",
            )
        parse_contact_tool(answer)
    metrics = score(rows)
    require(
        metrics == load(directory / "metrics.json"), f"{name}: strict rescore differs"
    )
    return run, metrics, {row.candidate_id: row.model_dump(mode="json") for row in rows}


def match_inputs(reference, current):
    keys = (
        "source",
        "reference",
        "dataset_sha256",
        "input_sha256",
        "question_sha256",
        "visual_tokens",
    )
    require(reference.keys() <= current.keys(), "Missing comparison candidates")
    for cid, row in reference.items():
        require(
            all(row[key] == current[cid][key] for key in keys),
            f"Comparison input differs: {cid}",
        )


def mode_report(runs, mode):
    preflight, _, sample = runs[f"{mode}-smoke"]
    run, metrics, rows = runs[mode]
    match_inputs(sample, rows)
    fields = (
        "generation",
        "batch_size",
        "max_num_batched_tokens",
        "mtp_tokens",
        "model_files_sha256",
    )
    require(
        all(run[key] == preflight[key] for key in fields),
        f"{mode}: changed inference settings",
    )
    for key in ("sampling_params", "structured_outputs_config", "chat_template_kwargs"):
        require(
            run["runtime"][key] == preflight["runtime"][key],
            f"{mode}: changed runtime {key}",
        )
    return {
        "rows": metrics["overall"]["count"],
        "sources": {
            source: group["count"] for source, group in metrics["by_source"].items()
        },
        "status_counts": metrics["overall"]["status_counts"],
        "finish_reason_counts": metrics["overall"]["finish_reason_counts"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    root = parser.parse_args().artifacts
    pins = load(Path(__file__).with_name("verification-inputs.json"))
    runs = {
        name: verify_run(root, name, info, pins) for name, info in pins["runs"].items()
    }
    _, _, nonthinking = runs["nonthinking"]
    _, _, thinking = runs["thinking"]
    match_inputs(nonthinking, thinking)
    require(
        nonthinking.keys() == thinking.keys(), "The evaluated candidate sets differ"
    )
    require(
        all(
            row["sample_index"] == thinking[cid]["sample_index"]
            for cid, row in nonthinking.items()
        ),
        "The evaluated candidate order differs",
    )
    require(
        Counter(row["source"] for row in thinking.values())
        == {"oracle_gt": 111, "upstream_pred": 129, "web_annotation": 608},
        "Unexpected counts by source",
    )
    for name, info in pins["references"].items():
        directory = root / name
        verify_files(directory, info["sha256"])
        with (directory / "raw.jsonl").open() as handle:
            records = [json.loads(line) for line in handle]
        previous = {row["candidate_id"]: row for row in records}
        require(
            len(records) == len(previous) == info["rows"],
            f"{name}: wrong comparison count",
        )
        match_inputs(previous, nonthinking)
        if name == "thinking-tool-val64":
            require(
                all(
                    row["request_seed"] == thinking[cid]["request_seed"]
                    for cid, row in previous.items()
                ),
                "Thinking seeds differ from the prior 64-row evaluation",
            )
    print(
        json.dumps(
            {mode: mode_report(runs, mode) for mode in ("nonthinking", "thinking")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
