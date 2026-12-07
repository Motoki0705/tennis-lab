"""Compare fixed V6 snapshots and attribute practical changes to linked ledger evidence."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS

MODES = ("reviewed_sequence", "annotated_sequence", "auto")
POINTS = {
    "point_correspondence",
    "scoring_team",
    "point_server_team",
    "point_server_pair",
    "point_server_player",
}
WINNERS = {"point_winner", "point_winner_pair"}
SERVES = {"serve_number", "serve_result", "serve_replay_index"}
CONTACTS = {
    "contact_kind",
    "contact_subtype",
    "shot_hitter",
    "player_identity",
    "court_pair",
    "scoring_team",
}


def read(path):
    return json.loads(path.read_bytes())


def key(row):
    filters = {
        key: value
        for key, value in row["filters"].items()
        if key
        not in (
            "generation",
            "confirmation_evidence",
            "fact_policy_sha256",
            "fact_policy",
        )
    }
    return (
        row["metric_id"],
        row["subject_type"],
        row["subject_id"],
        json.dumps(filters, sort_keys=True),
    )


def evidence(row):
    return row["filters"]["confirmation_evidence"]["practical_estimate"]


def sample_index(samples):
    indexed = defaultdict(list)
    for sample in samples:
        indexed[sample[0]].append(sample)
    return indexed


def changed_samples(old, new):
    a, b = sample_index(old), sample_index(new)
    ids = set(a) | set(b)
    for event in ids:
        if [(r[1], r[2]) for r in a[event]] != [(r[1], r[2]) for r in b[event]]:
            yield from a[event]
            yield from b[event]


def relevant_kinds(row):
    metric = row["metric_id"]
    bins = row["filters"].get("bins", {})
    kinds = set()
    if metric.startswith(
        ("point.", "score.", "game.", "serve.", "return.", "conditional.")
    ):
        kinds.update(POINTS)
    if metric.startswith(("score.", "game.")):
        kinds.update(WINNERS | {"score_before", "score_after"})
    if metric in (
        "point.win_rate",
        "point.terminal_cause_count",
        "serve.point_win_rate",
        "return.point_win_rate",
        "serve.first_point_win_rate",
        "serve.second_point_win_rate",
        "conditional.point_win_rate",
        "conditional.landing_point_win_rate",
        "point.unforced_error_count",
        "point.forced_error_count",
    ):
        kinds.update(WINNERS)
    if metric.startswith(("shot.", "conditional.")):
        kinds.update(CONTACTS)
    if metric in (
        "shot.miss_rate",
        "shot.terminal_error_rate",
        "shot.net_error_rate",
        "shot.out_long_rate",
        "shot.out_wide_rate",
        "shot.out_both_rate",
        "conditional.shot_error_rate",
    ):
        kinds.update({"shot_outcome", "landing_result", "terminal_cause"})
    if metric.startswith("conditional.landing_"):
        kinds.add("landing_result")
    if metric == "point.terminal_cause_count":
        kinds.add("terminal_cause")
    if metric.startswith("serve."):
        kinds.update(SERVES)
    if metric == "serve.course_share":
        kinds.add("landing_result")
    if metric in ("shot.mean_speed", "serve.mean_speed"):
        kinds.add("outgoing_speed")
    if metric == "shot.mean_contact_height":
        kinds.add("contact_height")
    kinds.update({"contact_zone" if axis == "zone" else axis for axis in bins})
    return kinds


class LedgerGroups:
    def __init__(self, ledger, policy, practical):
        self.by_unit = defaultdict(list)
        self.games_by_point = defaultdict(set)
        self.points_by_game = defaultdict(set)
        for row in ledger["records"]:
            subject = row["subject"]
            for unit, field in (
                ("shot", "event_id"),
                ("point", "point_id"),
                ("serve", "serve_attempt_id"),
            ):
                if subject[field] is not None:
                    self.by_unit[unit, subject[field]].append(row)
            point_id = subject["point_id"]
            if row["kind"] == "score_before" and point_id is not None:
                candidate = row["prediction"]
                score = (
                    row["value"]
                    if row["value"] is not None
                    else candidate["value"]
                    if candidate
                    else None
                )
                if score is not None:
                    game = tuple(score.get("sets") or ()), tuple(score["games"])
                    self.games_by_point[point_id].add(game)
                    self.points_by_game[game].add(point_id)
        self.adopted = {row["id"] for row in practical["records"]}
        self.policy = {
            (row["kind"], row["hold_reason"], row["prediction_source_kind"]): row[
                "decision"
            ]
            for row in policy["groups"]
        }

    def linked(self, row, samples):
        ids = defaultdict(set)
        for sample in samples:
            unit = METRIC_DEFINITIONS[row["metric_id"]].unit
            if sample[0] is not None:
                ids[
                    {"shot_attempt": "shot", "serve_attempt": "serve"}.get(
                        unit, "point"
                    )
                ].add(sample[0])
            for axis, column in (("shot", 3), ("point", 4), ("serve", 5)):
                ids[axis].update(sample[column])
        if not ids["point"] or row["metric_id"].startswith(("score.", "game.")):
            for name, values in row["source_ids"].items():
                if name.endswith("_point_ids"):
                    ids["point"].update(values)
        if not ids["shot"]:
            for name, values in row["source_ids"].items():
                if name.endswith("_ball_event_ids"):
                    ids["shot"].update(values)
        linked = {}
        kinds = relevant_kinds(row)
        for unit, values in ids.items():
            for value in values:
                linked.update(
                    (fact["id"], fact)
                    for fact in self.by_unit[unit, value]
                    if fact["kind"] in kinds
                )
        return linked.values()

    def _count_groups(self, facts):
        found = Counter()
        for fact in facts:
            candidate = fact["prediction"]
            source = (candidate["source"] if candidate else fact["source"])["kind"]
            reason = fact["hold_reason"]
            group = (fact["kind"], reason, source)
            if fact["decision"] == "held":
                if candidate is None:
                    decision = "missing_prediction"
                elif group not in self.policy:
                    decision = "unknown_group"
                else:
                    decision = self.policy[group] or "unmeasured"
                found[(*group, decision)] += 1
            elif fact["id"] in self.adopted:
                found[(*group, "confirmed")] += 1
        return found

    def _rejected_game_context(self, facts):
        """Find withheld transitions in the games containing the lost opportunities."""
        points = {fact["subject"]["point_id"] for fact in facts}
        games = {
            game for point in points for game in self.games_by_point.get(point, ())
        }
        game_facts = (
            fact
            for point in {
                point for game in games for point in self.points_by_game[game]
            }
            for fact in self.by_unit["point", point]
            if fact["kind"] in WINNERS | {"score_before", "score_after"}
        )
        return Counter(
            {
                group: count
                for group, count in self._count_groups(game_facts).items()
                if group[-1] == "reject"
            }
        )

    def groups(self, row, old, new, change):
        linked = list(self.linked(row, changed_samples(old, new)))
        found = self._count_groups(linked)
        if (
            change == "value_to_missing"
            and "most_likely_path" in evidence(row)["by_source"]
        ):
            rejected = Counter(
                {
                    group: count
                    for group, count in found.items()
                    if group[-1] == "reject"
                }
            )
            if rejected:
                return rejected, "sample"
            if row["metric_id"].startswith("score."):
                rejected = self._rejected_game_context(linked)
                if rejected:
                    return rejected, "game_context"
        return found, "sample"


def classification(before, after):
    if before == after:
        return "same"
    if after is None:
        return "value_to_missing"
    if before is None:
        return "missing_to_value"
    return "changed_value"


def categories(cells):
    def practical_kind(row):
        item = evidence(row)
        if item["value"] is None:
            return "bounds" if item.get("lower_bound") is not None else "unavailable"
        if (
            item["estimated_count"]
            or item["unknown_count"]
            or row["estimate_kind"] != "exact"
            or item["value"] != row["value"]
        ):
            return "reference"
        return "exact"

    return {
        "strict": dict(Counter(row["estimate_kind"] for row in cells)),
        "practical": dict(Counter(practical_kind(row) for row in cells)),
    }


def compare(old, new, audit, out):
    out.mkdir(parents=True, exist_ok=True)
    overall = {}
    with (out / "practical-cell-diff.csv").open("w", newline="") as csv_stream:
        csv_rows = csv.writer(csv_stream)
        csv_rows.writerow(
            (
                "mode",
                "metric",
                "subject_type",
                "subject",
                "filters",
                "change",
                "before_value",
                "after_value",
                "before_denominator",
                "after_denominator",
                "fact_groups",
                "group_scope",
            )
        )
        for mode in MODES:
            before = read(old / f"{mode}-statistics.json")
            after = read(new / f"{mode}-statistics.json")
            group_reader = LedgerGroups(
                *(
                    read(audit / f"{mode}-{kind}.json")
                    for kind in ("facts", "policy", "practical")
                )
            )
            cells = []
            rate_intervals = []
            changes = Counter()
            groups = Counter()
            missing_classifications = Counter()
            with (
                gzip.open(old / f"{mode}-samples.jsonl.gz", "rt") as from_trace,
                gzip.open(new / f"{mode}-samples.jsonl.gz", "rt") as to_trace,
            ):
                for a, b, trace_a, trace_b in zip(
                    before, after, from_trace, to_trace, strict=True
                ):
                    assert key(a) == key(b)
                    av, bv = evidence(a), evidence(b)
                    change = classification(av["value"], bv["value"])
                    changes[change] += 1
                    reasons, group_scope = (
                        group_reader.groups(
                            a, json.loads(trace_a), json.loads(trace_b), change
                        )
                        if change != "same"
                        else ({}, None)
                    )
                    if change != "same" and not reasons:
                        missing_classifications[change] += 1
                    for reason in reasons:
                        groups[(change, reason)] += 1
                    if bv.get("lower_bound") is not None:
                        rate_intervals.append(
                            {
                                "cell": key(b),
                                "value": bv["value"],
                                "lower": bv["lower_bound"],
                                "upper": bv["upper_bound"],
                                "unresolved_points": bv["unresolved_point_count"],
                            }
                        )
                    cell = {
                        "cell": key(a),
                        "change": change,
                        "before_value": av["value"],
                        "after_value": bv["value"],
                        "before_denominator": av["denominator"],
                        "after_denominator": bv["denominator"],
                        "before_sources": av["by_source"],
                        "after_sources": bv["by_source"],
                        "fact_groups": [
                            {"group": list(group), "records": count}
                            for group, count in sorted(
                                reasons.items(), key=lambda item: repr(item[0])
                            )
                        ],
                        "has_reject": any(group[-1] == "reject" for group in reasons),
                        "group_scope": group_scope,
                    }
                    cells.append(cell)
                    csv_rows.writerow(
                        (
                            mode,
                            *cell["cell"],
                            change,
                            av["value"],
                            bv["value"],
                            av["denominator"],
                            bv["denominator"],
                            json.dumps(
                                cell["fact_groups"],
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                            group_scope,
                        )
                    )
            (out / f"{mode}-practical-cells.json").write_text(
                json.dumps(cells, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            overall[mode] = {
                "before": categories(before),
                "after": categories(after),
                "changes": dict(changes),
                "changes_without_linked_groups": dict(missing_classifications),
                "causes": [
                    {"change": change, "group": group, "cells": count}
                    for (change, group), count in sorted(
                        groups.items(), key=lambda item: repr(item[0])
                    )
                ],
                "value_to_missing_from_reject": sum(
                    cell["change"] == "value_to_missing" and cell["has_reject"]
                    for cell in cells
                ),
                "value_to_missing_cells": [
                    cell for cell in cells if cell["change"] == "value_to_missing"
                ],
                "point_rate_intervals": rate_intervals,
            }
    (out / "practical-summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2) + "\n"
    )
    files = sorted(out.glob("*.json")) + [out / "practical-cell-diff.csv"]
    (out / "sha256sums.txt").write_text(
        "".join(
            f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("old", "new", "audit", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    compare(args.old, args.new, args.audit, args.output)
