"""Measure changes that a policy-group intervention can explain."""

from collections import defaultdict
from dataclasses import replace
from math import isclose

from src.tennis_scene.analytics.facts.policy import PolicyDecision, group_key
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, METRIC_DEFINITIONS
from src.tennis_scene.analytics.statistics import (
    PracticalPopulation,
    Subject,
    _practical_estimate,
)
from src.tennis_scene.analytics.statistics_inputs import practical_input


def evidence(row):
    return row["filters"]["confirmation_evidence"]["practical_estimate"]


def signature(row):
    return {
        name: row.get(name)
        for name in ("value", "numerator", "denominator", "measurement_sum")
    }


def approaches_baseline(before, after, alternative):
    if alternative == after:
        return False
    if before is None:
        return alternative is None
    if after is None:
        return alternative is not None
    return alternative is not None and abs(alternative - before) < abs(after - before)


def measure_interventions(tables, ledger, input_policy, policy, before, after):
    groups = defaultdict(int)
    for fact in ledger.records:
        if fact.prediction is not None and fact.decision == "held":
            groups[group_key(fact)] += 1

    targets = {
        index: (a, b)
        for index, (a, b) in enumerate(zip(before, after, strict=True))
        if evidence(a)["value"] != evidence(b)["value"]
        and not b["metric_id"].startswith(("rally.", "position."))
    }

    def evaluate(decisions, selected):
        variant = replace(policy, decisions=decisions)
        data = practical_input(tables, ledger, input_policy, variant)
        population = PracticalPopulation(
            tables,
            data,
            sequence=input_policy.mode == ANNOTATED_SEQUENCE,
            clip_subset=None,
            reference_below_high=input_policy.outcome_gt is not None
            and input_policy.outcome_gt.reference_below_high,
        )
        for index in selected:
            _, row = targets[index]
            definition = METRIC_DEFINITIONS[row["metric_id"]]
            subject = Subject(row["subject_type"], row["subject_id"])
            estimate = _practical_estimate(
                definition, population.samples(definition, subject, row["filters"])
            )
            yield index, signature(estimate.to_record())

    for index, current in evaluate(policy.decisions, targets):
        assert current == signature(evidence(targets[index][1])), targets[index][1][
            "metric_id"
        ]

    observed = defaultdict(list)
    held_back = []
    for group in sorted(groups, key=repr):
        decision = policy.decisions.get(group, "unknown_group")
        excluded = decision in (PolicyDecision.REJECT, "unknown_group")
        if decision == PolicyDecision.REJECT:
            held_back.append(group)
        decisions = {
            **policy.decisions,
            group: None if excluded else PolicyDecision.REJECT,
        }
        for index, alternative in evaluate(decisions, targets):
            old, current = (evidence(row)["value"] for row in targets[index])
            if approaches_baseline(old, current, alternative["value"]):
                observed[index].append(
                    {
                        "groups": [[*group, decision or "unmeasured"]],
                        "operation": "admit" if excluded else "withhold",
                        "records_in_group": groups[group],
                        "counterfactual": alternative,
                        "restores_value": alternative["value"] == old,
                    }
                )

    # A score path can need a winner and both scores together. Check their
    # joint effect, then remove each group to test whether the effect persists.
    losses = [
        index
        for index, (a, b) in targets.items()
        if evidence(a)["value"] is not None and evidence(b)["value"] is None
    ]
    if len(held_back) > 1 and losses:
        joint = {**policy.decisions, **dict.fromkeys(held_back)}
        restored = {
            index: result
            for index, result in evaluate(joint, losses)
            if result["value"] is not None
        }
        necessary = defaultdict(list)
        for group in held_back:
            for index, result in evaluate(
                {**joint, group: PolicyDecision.REJECT}, restored
            ):
                joint_result = restored[index]["value"]
                if result["value"] is None or not isclose(
                    joint_result, result["value"], rel_tol=1e-12
                ):
                    necessary[index].append([*group, "reject"])
        for index, result in restored.items():
            observed[index].append(
                {
                    "groups": necessary[index],
                    "operation": "admit_reject_groups_together",
                    "tested_groups": [[*group, "reject"] for group in held_back],
                    "counterfactual": result,
                    "restores_value": result["value"]
                    == evidence(targets[index][0])["value"],
                }
            )
    return dict(observed)
