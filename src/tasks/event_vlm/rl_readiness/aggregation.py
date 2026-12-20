"""Per-question metrics, dataset slices, and cluster bootstrap intervals."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any, get_args

import numpy as np

from src.utils.sampling_metrics import (
    RewardGroup,
    answer_entropy,
    classify_reward_group,
    compute_pass_at_k,
    cover_at_tau,
)

from .grading import (
    FAILURE_NAMES,
    FAILURES,
    VERSIONS,
    AnswerCategory,
    CompletionGrade,
    Question,
)
from .records import GROUP_SIZE, Task, TokenEntropyRecord

SPEC_VERSION = "event_vlm.rl_readiness.v1"
COVER_THRESHOLDS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
ZERO_VAR_EPS = 1e-6
Values = dict[str, float | None]


@dataclass(frozen=True)
class Bootstrap:
    replicates: int = 2000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.replicates < 0 or self.seed < 0:
            raise ValueError("Bootstrap replicates and seed must be nonnegative")


DEFAULT_BOOTSTRAP = Bootstrap()


@dataclass(frozen=True)
class QuestionMetrics:
    question: Question
    n_samples: int
    pass_ks: tuple[int, ...]
    zero_var_eps: float
    scores: dict[str, Values]
    diagnostics: Values
    counts: Counter[str]
    reward_groups: tuple[RewardGroup, ...] | None

    @property
    def cluster(self) -> tuple[Task, str]:
        return self.question.task, self.question.cluster_id


def _observe(values: Sequence[float | None]) -> float | None:
    observed = [value for value in values if value is not None]
    return mean(observed) if observed else None


def _group_outcomes(
    rewards: Sequence[float], zero_var_eps: float
) -> tuple[RewardGroup, ...]:
    from src.tasks.event_vlm.rl.grpo import compute_group_advantages

    outcomes = []
    for start in range(0, len(rewards), GROUP_SIZE):
        group = list(rewards[start : start + GROUP_SIZE])
        _, _, _, skipped = compute_group_advantages(group, zero_var_eps=zero_var_eps)
        outcomes.append(classify_reward_group(group, skipped_zero_var=skipped))
    return tuple(outcomes)


def _rate(groups: Sequence[RewardGroup]) -> float:
    return (len(groups) - groups.count("nonzero_variance")) / len(groups)


def _answer_metrics(
    correct: Sequence[bool],
    categories: Sequence[AnswerCategory],
    pass_ks: tuple[int, ...],
) -> Values:
    c, n = sum(correct), len(correct)
    if len(categories) != n:
        raise ValueError(
            "Correctness and answer categories must cover the same samples"
        )
    entropy = answer_entropy(categories, failures=FAILURES)
    return {
        **{
            f"pass@{k}": compute_pass_at_k(n, c, k) if k <= n else None for k in pass_ks
        },
        **{f"cover@{tau:.2f}": cover_at_tau([c], n, tau) for tau in COVER_THRESHOLDS},
        "answer_entropy_nats": entropy.all_nats,
        "answer_entropy_valid_nats": entropy.valid_nats,
        "valid_answer_rate": entropy.valid_count / n,
    }


def summarize_question(
    question: Question,
    grades: Sequence[CompletionGrade],
    *,
    pass_ks: tuple[int, ...] = (1, 64),
    zero_var_eps: float = ZERO_VAR_EPS,
    token_entropy: Sequence[TokenEntropyRecord] | None = None,
) -> QuestionMetrics:
    """Reduce one question's complete sample list in sample-index order."""
    n = len(grades)
    if not n or n % GROUP_SIZE or not pass_ks or min(pass_ks) < 1 or zero_var_eps <= 0:
        raise ValueError(
            "A question requires complete groups, positive k and positive zero_var_eps"
        )
    rewards = [grade.reward for grade in grades if grade.reward is not None]
    if rewards and len(rewards) != n:
        raise ValueError("Mixed reward availability within a question")
    counts: Counter[str] = Counter(dict.fromkeys(FAILURE_NAMES, 0))
    for grade in grades:
        if grade.failure is not None:
            counts[grade.failure] += 1
        if grade.finish_reason is not None:
            counts[f"finish_{grade.finish_reason}"] += 1
    exact = [grade.exact_correct for grade in grades]
    categories = [grade.category for grade in grades]
    scores = {"exact": _answer_metrics(exact, categories, pass_ks)}
    scores["a1_exact" if question.task == "a1" else "db_qa"] = scores["exact"]
    if (
        question.contact_label is not None
        and question.contact_label.status == "resolved"
    ):
        scores["a1_kind"] = _answer_metrics(
            [grade.kind_correct is True for grade in grades],
            [
                grade.kind_category
                for grade in grades
                if grade.kind_category is not None
            ],
            pass_ks,
        )
        scores["a1_subtype"] = scores["exact"]

    binary = _group_outcomes([float(flag) for flag in exact], ZERO_VAR_EPS)
    counts["binary_zero_var_groups"] = sum(
        group != "nonzero_variance" for group in binary
    )
    reward_groups = (
        _group_outcomes([reward.reward for reward in rewards], zero_var_eps)
        if rewards
        else None
    )
    if question.task == "a1" and rewards:
        for grade, reward in zip(grades, rewards, strict=True):
            disagreement = grade.exact_correct != reward.exact_correct
            counts["a1_exact_disagree"] += disagreement
            if disagreement:
                counts[f"a1_exact_disagree_{grade.failure or 'valid'}"] += 1
            if grade.kind_correct is not None:
                counts["a1_kind_disagree"] += grade.kind_correct != reward.kind_correct
                counts["a1_kind_compared"] += 1
        counts["a1_exact_compared"] = n
    values: Values = {
        "zero_variance_rate": _rate(reward_groups)
        if reward_groups is not None
        else None,
        "binary_zero_variance_rate": _rate(binary),
        "think_closed_rate": sum(g.think_closed for g in grades) / n,
        "truncation_rate": _observe(
            [None if g.truncated is None else float(g.truncated) for g in grades]
        ),
        "syntax_failure_rate": sum(g.syntax_failure for g in grades) / n,
        "mean_generated_tokens": _observe([g.token_count for g in grades]),
    }
    if token_entropy is not None:
        if len(token_entropy) != n:
            raise ValueError("Token entropy must cover every completion")
        entropy_values = {
            "token_entropy_nats": _observe(
                [row.total.mean_nats for row in token_entropy]
            ),
            "token_entropy_reasoning_nats": _observe(
                [row.reasoning.mean_nats for row in token_entropy]
            ),
            "token_entropy_answer_nats": _observe(
                [row.answer.mean_nats for row in token_entropy]
            ),
        }
        values.update(entropy_values)
        scores = {name: {**score, **entropy_values} for name, score in scores.items()}
    return QuestionMetrics(
        question, n, pass_ks, zero_var_eps, scores, values, counts, reward_groups
    )


def _estimates(
    rows: Sequence[tuple[tuple[Task, str], Values]], bootstrap: Bootstrap
) -> dict[str, Any]:
    """Resample clips and points within task, retaining all questions in each draw."""
    keys = sorted({key for _, values in rows for key in values})
    grouped: dict[tuple[Task, str], list[Values]] = defaultdict(list)
    for cluster, values in rows:
        grouped[cluster].append(values)
    clusters = sorted(grouped)
    sums = []
    counts = []
    for cluster in clusters:
        data = np.array(
            [[values.get(key) for key in keys] for values in grouped[cluster]],
            dtype=float,
        )
        sums.append(np.nansum(data, axis=0))
        counts.append(np.sum(~np.isnan(data), axis=0))
    cluster_sums = np.stack(sums)
    cluster_counts = np.stack(counts)
    totals = cluster_sums.sum(axis=0)
    support = cluster_counts.sum(axis=0)
    cluster_support = (cluster_counts > 0).sum(axis=0)

    intervals: dict[str, list[float]] = {}
    if bootstrap.replicates and np.any(cluster_support >= 2):
        rng = np.random.default_rng(bootstrap.seed)
        draws_sum = np.zeros((bootstrap.replicates, len(keys)))
        draws_n = np.zeros_like(draws_sum)
        for task in sorted({task for task, _ in clusters}):
            indices = [i for i, cluster in enumerate(clusters) if cluster[0] == task]
            size = len(indices)
            weights = rng.multinomial(
                size, [1 / size] * size, size=bootstrap.replicates
            )
            draws_sum += np.einsum("rc,cm->rm", weights, cluster_sums[indices])
            draws_n += np.einsum("rc,cm->rm", weights, cluster_counts[indices])
        for i, key in enumerate(keys):
            if cluster_support[i] >= 2:
                usable = draws_n[:, i] > 0
                if usable.any():
                    draws = draws_sum[usable, i] / draws_n[usable, i]
                    bounds = np.asarray(np.quantile(draws, [0.025, 0.975]))
                    intervals[key] = [float(bounds[0]), float(bounds[1])]

    return {
        key: {
            "value": float(totals[i] / support[i]) if support[i] else None,
            "questions": int(support[i]),
            "clusters": int(cluster_support[i]),
            "ci95": intervals.get(key),
        }
        for i, key in enumerate(keys)
    }


def _summarize(rows: Sequence[QuestionMetrics], bootstrap: Bootstrap) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    groups: Counter[RewardGroup] = Counter()
    scores: dict[str, list[tuple[tuple[Task, str], Values]]] = defaultdict(list)
    score_completions: Counter[str] = Counter()
    valid_answers: Counter[str] = Counter()
    for row in rows:
        counts.update(row.counts)
        groups.update(row.reward_groups or ())
        for name, values in row.scores.items():
            scores[name].append((row.cluster, values))
            score_completions[name] += row.n_samples
            fraction = values["valid_answer_rate"]
            assert fraction is not None
            valid_answers[name] += round(fraction * row.n_samples)
    return {
        "questions": len(rows),
        "completions": sum(row.n_samples for row in rows),
        "clusters": len({row.cluster for row in rows}),
        "fixed_groups": sum(row.n_samples // GROUP_SIZE for row in rows),
        "counts": dict(sorted(counts.items())),
        "reward_groups": {name: groups[name] for name in get_args(RewardGroup)}
        if groups
        else None,
        "diagnostics": _estimates(
            [(row.cluster, row.diagnostics) for row in rows], bootstrap
        ),
        "score_support": {
            name: {
                "questions": len(scores[name]),
                "completions": score_completions[name],
                "valid_answers": valid_answers[name],
            }
            for name in sorted(scores)
        },
        "scores": {
            name: _estimates(values, bootstrap)
            for name, values in sorted(scores.items())
        },
    }


def _strata(
    rows: Mapping[str, Sequence[QuestionMetrics]], bootstrap: Bootstrap
) -> dict[str, Any]:
    return {key: _summarize(items, bootstrap) for key, items in sorted(rows.items())}


def summarize(
    metrics: Sequence[QuestionMetrics], *, bootstrap: Bootstrap = DEFAULT_BOOTSTRAP
) -> dict[str, Any]:
    """Summarize one single-profile run or one legacy training round."""
    rows = sorted(metrics, key=lambda row: row.question.key)
    identities = {
        (row.question.split, row.n_samples, row.pass_ks, row.zero_var_eps)
        for row in rows
    }
    if len(identities) != 1 or len({row.question.key for row in rows}) != len(rows):
        raise ValueError(
            "Summary requires distinct questions with one split, N and metric configuration"
        )
    split, n, pass_ks, zero_var_eps = next(iter(identities))
    by_task: dict[str, list[QuestionMetrics]] = defaultdict(list)
    by_source: dict[str, list[QuestionMetrics]] = defaultdict(list)
    by_kind: dict[str, list[QuestionMetrics]] = defaultdict(list)
    by_subtype: dict[str, list[QuestionMetrics]] = defaultdict(list)
    by_question_type: dict[str, list[QuestionMetrics]] = defaultdict(list)
    for row in rows:
        question = row.question
        by_task[question.task].append(row)
        by_source[question.source].append(row)
        if question.question_type is not None:
            by_question_type[question.question_type].append(row)
        if (
            question.contact_label is not None
            and question.contact_label.status == "resolved"
        ):
            assert (
                question.contact_label.kind is not None
                and question.contact_label.subtype is not None
            )
            by_kind[question.contact_label.kind].append(row)
            by_subtype[question.contact_label.subtype].append(row)
    return {
        "schema_version": SPEC_VERSION,
        "versions": VERSIONS,
        "split": split,
        "n_samples": n,
        "group_size": GROUP_SIZE,
        "cover_thresholds": COVER_THRESHOLDS,
        "cover_resolution": 1 / n,
        "pass_ks": pass_ks,
        "zero_var_eps": zero_var_eps,
        "bootstrap": {"replicates": bootstrap.replicates, "seed": bootstrap.seed},
        "overall": _summarize(rows, bootstrap),
        "by_task": _strata(by_task, bootstrap),
        "by_source": _strata(by_source, bootstrap),
        "by_kind": _strata(by_kind, bootstrap),
        "by_subtype": _strata(by_subtype, bootstrap),
        "by_question_type": _strata(by_question_type, bootstrap),
    }
