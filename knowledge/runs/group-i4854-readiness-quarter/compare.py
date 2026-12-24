"""Render #4854 tables solely from the published summaries and #4018 group."""

import csv
import hashlib
import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent
PINS = json.loads(
    (RUNS / "group-i4370-readiness-pilot/time-estimates.json").read_bytes()
)
SCORES = (
    "pass@1",
    "pass@64",
    "cover@0.50",
    "token_entropy_nats",
    "answer_entropy_nats",
)
TAGS = ("m2", "epoch-01", "epoch-02", "epoch-03")


def read(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {path}")
    return json.loads(raw)


def metrics(summary):
    yield "overall", "all", summary["overall"]
    for axis in ("by_task", "by_source", "by_kind", "by_subtype", "by_question_type"):
        for name, part in summary[axis].items():
            yield axis, name, part


def breakdown(destination, summary):
    with destination.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "axis",
                "slice",
                "mode",
                "metric",
                "questions",
                "clusters",
                "value",
                "low",
                "high",
            ]
        )
        for axis, name, part in metrics(summary):
            modes = {"diagnostics": part["diagnostics"], **part["scores"]}
            for mode, estimates in modes.items():
                for metric, estimate in estimates.items():
                    bounds = estimate["ci95"] or [None, None]
                    writer.writerow(
                        [
                            axis,
                            name,
                            mode,
                            metric,
                            estimate["questions"],
                            estimate["clusters"],
                            estimate["value"],
                            *bounds,
                        ]
                    )


def six(part, mode):
    return [part["scores"][mode][key]["value"] for key in SCORES] + [
        part["diagnostics"]["zero_variance_rate"]["value"]
    ]


def main(target):
    target.mkdir(exist_ok=True, parents=True)
    # Published Thinking Greedy percentages in 000051, A1 post pass@1 uses N=8.
    node = (
        RUNS.parent
        / "nodes/event_vlm/000051-group-i4018-m2-thinking-grpo-controlled.md"
    )
    if (
        hashlib.sha256(node.read_bytes()).hexdigest()
        != "5df1112aefc25b8317316e7971f674fabffb6a45ae92a05ca5e4085bc835e5bf"
    ):
        raise ValueError("Check #4018 source table before updating the comparison")
    reference = {
        "epoch-01": (
            "A",
            [(25, 72.67, 75.11), (19.49, 54.53, 56.51), (5.97, 47.73, None)],
        ),
        "m2": ("B", [(0, 52.33, 52.50), (0, 25.25, 24.25), (0.48, 30.79, None)]),
    }
    evidence = json.loads(
        (RUNS / "group-i4854-readiness-quarter/evidence.json").read_bytes()
    )
    with (
        (target / "pilot.csv").open("w", newline="") as pf,
        (target / "rl.csv").open("w", newline="") as rf,
    ):
        pilot = csv.writer(pf, lineterminator="\n")
        rl = csv.writer(rf, lineterminator="\n")
        pilot.writerow(
            [
                "model",
                "mode",
                "metric",
                "pilot112",
                "common112",
                "quarter317",
                "common_minus_pilot",
                "quarter_minus_pilot",
            ]
        )
        rl.writerow(
            [
                "arm",
                "model",
                "mode",
                *SCORES,
                "task_zero_variance_rate",
                "greedy_pre_pct",
                "greedy_post_pct",
                "gain_pt",
                "post_pass1_n8_pct",
            ]
        )
        for tag in TAGS:
            folder = RUNS / f"run-i4854-{tag}-readiness-quarter"
            pin = PINS["models"]["pilot-m2-batch2" if tag == "m2" else tag]
            old = read(RUNS / pin["run"] / "summary.json", pin["pilot_summary_sha256"])
            hashes = evidence[tag]["sha256"]
            quarter = read(folder / "summary.json", hashes["summary"])
            common = read(folder / "common.json", hashes["common"])
            if (
                common["question_ids_sha256"]
                != old["run_request"]["question_ids_sha256"]
                or common["quarter_summary_sha256"] != hashes["summary"]
            ):
                raise ValueError("Wrong pilot or quarter")
            breakdown(target / f"{tag}.csv", quarter)
            for section in ("scores", "diagnostics"):
                old_part = old["overall"][section]
                modes = old_part if section == "scores" else {"diagnostics": old_part}
                for mode, values in modes.items():
                    for metric in values:
                        triple = []
                        for item in (old, common, quarter):
                            data = item["overall"][section]
                            triple.append(
                                (data[mode] if section == "scores" else data)[metric][
                                    "value"
                                ]
                            )
                        base, fixed, full = triple
                        pilot.writerow(
                            [tag, mode, metric, *triple, fixed - base, full - base]
                        )
            if tag in reference:
                arm, actual = reference[tag]
                for mode, (pre, post, sampled) in zip(
                    ("a1_kind", "a1_subtype", "db_qa"), actual, strict=True
                ):
                    task = quarter["by_task"]["db_qa" if mode == "db_qa" else "a1"]
                    rl.writerow(
                        [
                            arm,
                            tag,
                            mode,
                            *six(task, mode),
                            pre,
                            post,
                            round(post - pre, 2),
                            sampled,
                        ]
                    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
