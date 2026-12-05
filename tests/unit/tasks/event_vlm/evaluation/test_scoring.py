from pathlib import Path

import pytest

from src.tasks.event_vlm.evaluation.format_comparison import compare_formats
from src.tasks.event_vlm.evaluation.scoring import (
    AnswerFormat,
    GenerationSettings,
    RawPrediction,
    SamplingSettings,
    Status,
    compare,
    parse_prediction,
    read_raw,
    score,
)
from src.tasks.event_vlm.schema import ContactLabel, Source
from src.tasks.event_vlm.sft.chat import WEB_SETTINGS

BOUNCE = '{"status":"resolved","kind":"bounce","subtype":"bounce"}'
SHOT = '{"status":"resolved","kind":"shot","subtype":"volley_center"}'
TOOL_BOUNCE = """<tool_call>
<function=submit_contact>
<parameter=status>
resolved
</parameter>
<parameter=kind>
bounce
</parameter>
<parameter=subtype>
bounce
</parameter>
</function>
</tool_call>"""


@pytest.mark.parametrize(
    ("text", "status"),
    [
        (f" \n{BOUNCE}\n", "resolved"),
        ('{"status":"no_event","kind":null,"subtype":null}', "no_event"),
        ('{"status":"unresolved","kind":null,"subtype":null}', "unresolved"),
        ('{"status":"resolved","kind":"shot","subtype":"bounce"}', "invalid_label"),
        ('{"status":"unresolved","kind":null,"subtype":"bounce"}', "invalid_label"),
        ('{"kind":null,"subtype":null}', "parse_error"),
        (
            '{"status":"resolved","status":"no_event","kind":null,"subtype":null}',
            "parse_error",
        ),
        (f"```json\n{BOUNCE}\n```", "parse_error"),
        (f"[{BOUNCE}]", "parse_error"),
    ],
)
def test_distinguishes_format_errors_from_illegal_labels(
    text: str, status: Status
) -> None:
    assert parse_prediction(text).status == status


def _row(index: int, source: Source, truth: str, text: str) -> RawPrediction:
    return RawPrediction(
        dataset_sha256="a" * 64,
        candidate_id=str(index),
        source=source,
        reference=ContactLabel.model_validate_json(truth),
        label_disputed=False,
        model="M2",
        revision="b" * 40,
        checkpoint=None,
        engine="transformers",
        input=WEB_SETTINGS,
        input_sha256="c" * 64,
        question_sha256="d" * 64,
        show_upstream_kind=False,
        generation=GenerationSettings(),
        text=text,
        prompt_tokens=20,
        visual_tokens=12,
        generated_tokens=6,
        batch_size=2,
        prepare_seconds=0.25,
        inference_seconds=0.75,
        peak_vram_mib=100,
    )


def test_classification_keeps_failed_predictions_and_separates_unresolved_reference() -> (
    None
):
    unresolved = '{"status":"unresolved","kind":null,"subtype":null}'
    metrics = score(
        [
            _row(0, "oracle_gt", BOUNCE, BOUNCE),
            _row(1, "upstream_pred", BOUNCE, SHOT),
            _row(2, "upstream_pred", unresolved, unresolved),
            _row(3, "web_annotation", SHOT, "not JSON"),
        ]
    )
    overall = metrics["overall"]
    assert overall["status_confusion"]["unresolved"]["unresolved"] == 1
    assert overall["status_counts"] == {
        "resolved": 2,
        "unresolved": 1,
        "no_event": 0,
        "parse_error": 1,
        "invalid_label": 0,
    }
    assert overall["kind"]["support"] == 3
    assert overall["kind"]["accuracy"] == pytest.approx(1 / 3)
    assert overall["kind"]["macro_f1"] == pytest.approx(1 / 3)
    assert overall["kind"]["confusion"]["bounce"]["shot"] == 1
    assert overall["subtype"]["confusion"]["volley_center"]["parse_error"] == 1
    assert overall["kind"]["per_class"]["bounce"]["recall"] == 0.5
    assert overall["rejection_rate"] == overall["parse_error_rate"] == 0.25
    assert overall["performance"]["visual_tokens"] == 48
    assert overall["performance"]["samples_per_second"] == 1
    assert metrics["by_source"]["oracle_gt"]["kind"]["accuracy"] == 1
    assert metrics["by_source"]["upstream_pred"]["rejection_rate"] == 0.5
    assert metrics["by_source"]["web_annotation"]["parse_error_rate"] == 1


def test_parity_compares_parsed_outcomes_and_original_text_on_the_same_input() -> None:
    base = [_row(i, "oracle_gt", BOUNCE, BOUNCE) for i in range(64)]
    base[0] = base[0].model_copy(update={"text": "not JSON"})
    illegal = '{"status":"resolved","kind":"shot","subtype":"bounce"}'
    base[1] = base[1].model_copy(update={"text": illegal})
    other = [row.model_copy(update={"engine": "vllm"}) for row in base]
    other[0] = other[0].model_copy(update={"text": f"[{BOUNCE}]"})
    other[1] = other[1].model_copy(update={"text": illegal.replace("shot", "unknown")})
    other[2:5] = [row.model_copy(update={"text": "not JSON"}) for row in other[2:5]]
    metrics = compare(base, list(reversed(other)))
    assert metrics["outcome_matches"] == 61
    assert metrics["text_matches"] == 59
    assert metrics["parse_error_rate_difference"] == 3 / 64
    assert metrics["passed"]
    other[5] = other[5].model_copy(update={"text": SHOT})
    assert not compare(base, other)["passed"]
    other[0] = other[0].model_copy(update={"input_sha256": "e" * 64})
    with pytest.raises(ValueError, match="Parity input differs"):
        compare(base, other)
    first_weights = [
        row.model_copy(update={"model_files_sha256": "1" * 64}) for row in base
    ]
    changed_weights = [
        row.model_copy(update={"model_files_sha256": "2" * 64}) for row in base
    ]
    with pytest.raises(ValueError, match="Parity model files differ"):
        compare(first_weights, changed_weights)


def test_thinking_scores_only_the_answer_and_counts_unfinished_thought_separately() -> (
    None
):
    settings = GenerationSettings(
        do_sample=True,
        enable_thinking=True,
        seed=0,
        max_length=32768,
        max_new_tokens=16384,
        sampling=SamplingSettings(temperature=1.0, top_p=0.95, top_k=20),
    )
    rows = [
        RawPrediction.model_validate(
            {
                **_row(
                    i,
                    "oracle_gt",
                    BOUNCE,
                    "reasoning" if answer is None else f"reasoning</think>{answer}",
                ).model_dump(),
                "model": "M4",
                "generation": settings,
                "thinking_text": "reasoning",
                "thinking_tokens": thinking_tokens,
                "generated_tokens": generated_tokens,
                "final_answer": answer,
                "finish_reason": reason,
            }
        )
        for i, (answer, reason, thinking_tokens, generated_tokens) in enumerate(
            [
                (BOUNCE, "stop", 3, 20),
                (None, "length", 16384, 16384),
                (None, "stop", 6, 7),
                (f"[{BOUNCE}]", "length", 10, 16384),
            ]
        )
    ]
    overall = score(rows)["overall"]
    assert overall["status_counts"]["resolved"] == 1
    assert overall["status_counts"]["parse_error"] == 2
    assert overall["kind"]["confusion"]["bounce"]["truncated"] == 1
    assert overall["finish_reason_counts"] == {"stop": 2, "length": 2}
    assert overall["thinking"] == {
        "mean_tokens": 4100.75,
        "median_tokens": 8,
        "p95_tokens": 16384,
        "max_tokens": 16384,
        "truncated_rate": 0.25,
        "token_limit_count": 2,
        "token_limit_rate": 0.5,
        "seconds_per_sample": 1.0,
    }


def test_tool_format_errors_and_illegal_labels_keep_distinct_scored_outcomes() -> None:
    inputs = [
        TOOL_BOUNCE,
        TOOL_BOUNCE.replace("\nbounce\n", "\nunknown kind\n"),
        BOUNCE,
        TOOL_BOUNCE + "\n" + TOOL_BOUNCE,
        TOOL_BOUNCE.replace("submit_contact", "inspect_contact"),
        TOOL_BOUNCE.replace("<parameter=kind>", "<parameter=status>"),
        TOOL_BOUNCE.replace("<parameter=kind>", "<parameter=color>"),
        "Explanation.\n" + TOOL_BOUNCE,
        TOOL_BOUNCE,
    ]
    generation = GenerationSettings(answer_format="tool_call")
    rows = [
        _row(i, "web_annotation", BOUNCE, text).model_copy(
            update={
                "generation": generation,
                "tool_parser_mismatch": i == 8,
            }
        )
        for i, text in enumerate(inputs)
    ]
    metrics = score(rows)["by_source"]["web_annotation"]
    assert metrics["parse_error_reasons"] == {
        "missing_call": 1,
        "multiple_calls": 1,
        "wrong_name": 1,
        "invalid_arguments": 2,
        "malformed_call": 1,
        "parser_mismatch": 1,
    }
    assert metrics["status_counts"]["invalid_label"] == 1
    assert metrics["kind"]["accuracy"] == 1 / 9
    assert metrics["format_completion_rate"] == 2 / 9


@pytest.mark.parametrize(
    ("model", "prefix", "end_id"), [("M4", "\n\n", 42), ("M5", "", 248069)]
)
def test_thinking_tool_counts_where_the_generation_limit_is_reached(
    model: str, prefix: str, end_id: int, tmp_path: Path
) -> None:
    generation = GenerationSettings(
        answer_format="tool_call",
        do_sample=True,
        enable_thinking=True,
        seed=0,
        sampling=SamplingSettings(temperature=1.0, top_p=0.95, top_k=20),
    )
    partial_arguments = TOOL_BOUNCE[: TOOL_BOUNCE.index("<parameter=subtype>") + 19]
    reasoning = "Thinking about </think> as literal text."
    rows = [
        RawPrediction.model_validate(
            {
                **_row(i, "oracle_gt", BOUNCE, TOOL_BOUNCE).model_dump(),
                "model": model,
                "generation": generation,
                "text": reasoning if final is None else f"{reasoning}</think>{final}",
                "final_answer": final,
                "thinking_text": reasoning,
                "thinking_tokens": 4,
                "thinking_end_token_id": None if final is None else end_id,
                "finish_reason": "length",
            }
        )
        for i, final in enumerate(
            (None, "", prefix + partial_arguments, prefix + TOOL_BOUNCE)
        )
    ]
    raw = tmp_path / "raw.jsonl"
    raw.write_text(
        "".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8"
    )
    metrics = score(read_raw(raw))["overall"]
    assert metrics["tool_token_limit_stages"] == {
        "reasoning": 1,
        "before_tool_call": 1,
        "tool_arguments": 1,
        "after_tool_call": 1,
    }
    assert metrics["parse_error_reasons"] == {"missing_call": 1, "malformed_call": 1}
    assert metrics["performance"]["thinking_tokens"] == 16
    assert metrics["status_counts"]["resolved"] == 1
    assert metrics["status_counts"]["truncated"] == 1

    free = rows[0].model_copy(
        update={"generation": generation.model_copy(update={"answer_format": "free"})}
    )
    comparison = compare_formats([free], [rows[0]], count=1)
    assert comparison["transitions"]["truncated"]["truncated"] == 1
    assert comparison["candidates"][0]["alternative"]["status"] == "truncated"

    legacy = RawPrediction.model_validate_json(
        rows[0].model_dump_json(exclude={"thinking_end_token_id"})
    )
    with pytest.raises(ValueError, match="Saved thinking boundary is ambiguous"):
        score([legacy])


def test_format_comparison_links_candidates_and_rejects_different_visual_inputs() -> (
    None
):
    base = [
        _row(0, "oracle_gt", BOUNCE, f"[{BOUNCE}]"),
        _row(1, "web_annotation", BOUNCE, SHOT),
    ]
    tool = [
        row.model_copy(
            update={
                "text": TOOL_BOUNCE,
                "generation": GenerationSettings(answer_format="tool_call"),
            }
        )
        for row in base
    ]
    result = compare_formats(base, tool[::-1], count=2)
    assert result["transitions"]["parse_error"]["resolved"] == 1
    assert (
        result["by_source_transitions"]["web_annotation"]["resolved"]["resolved"] == 1
    )
    assert result["candidates"][1]["candidate_id"] == "1"
    assert result["candidates"][1]["reference"]["label"]["subtype"] == "volley_center"
    assert result["candidates"][1]["alternative"]["label"]["subtype"] == "bounce"
    pinned_base = [
        row.model_copy(update={"model_files_sha256": "a" * 64}) for row in base
    ]
    pinned_tool = [
        row.model_copy(update={"model_files_sha256": "b" * 64}) for row in tool
    ]
    with pytest.raises(ValueError, match="Format comparison model files differ"):
        compare_formats(pinned_base, pinned_tool, count=2)
    tool[1] = tool[1].model_copy(update={"visual_tokens": 13})
    with pytest.raises(ValueError, match="input differs for 1"):
        compare_formats(base, tool, count=2)


@pytest.mark.parametrize(
    ("answer_format", "answer"), (("free", BOUNCE), ("tool_call", TOOL_BOUNCE))
)
@pytest.mark.parametrize(
    ("model", "prefix", "end_id"), [("M4", "\n\n", 42), ("M5", "", 248069)]
)
def test_rescore_reads_token_delimited_answer_after_literal_marker(
    tmp_path: Path,
    answer_format: AnswerFormat,
    answer: str,
    model: str,
    prefix: str,
    end_id: int,
) -> None:
    reasoning = "reasoning about the literal </think> marker"
    row = RawPrediction.model_validate(
        {
            **_row(
                0, "oracle_gt", BOUNCE, f"{reasoning}</think>{prefix}{answer}"
            ).model_dump(),
            "model": model,
            "generation": GenerationSettings(
                answer_format=answer_format,
                do_sample=True,
                enable_thinking=True,
                seed=0,
                max_length=32768,
                max_new_tokens=16384,
                sampling=SamplingSettings(temperature=1.0, top_p=0.95, top_k=20),
            ),
            "thinking_text": reasoning,
            "final_answer": prefix + answer,
            "thinking_tokens": 4,
            "thinking_end_token_id": end_id,
            "generated_tokens": 20,
            "finish_reason": "stop",
        }
    )
    path = tmp_path / "raw.jsonl"
    path.write_text(row.model_dump_json() + "\n", encoding="utf-8")
    overall = score(read_raw(path))["overall"]
    assert overall["kind"]["accuracy"] == 1
    assert overall["status_counts"]["resolved"] == 1

    # Without the token boundary, the old raw format cannot disambiguate this row.
    legacy = row.model_copy(update={"thinking_end_token_id": None})
    with pytest.raises(ValueError, match="Saved thinking boundary is ambiguous"):
        score([legacy])


@pytest.mark.parametrize(
    ("has_end_id", "text", "error"),
    [
        (False, "reasoning" + TOOL_BOUNCE, "boundary is ambiguous or missing"),
        (False, "reasoning</think>broken", "split differs from raw output"),
        (True, "reasoning</think>broken", "split differs from raw output"),
        (
            True,
            "different reasoning</think>" + TOOL_BOUNCE,
            "split differs from raw output",
        ),
    ],
)
@pytest.mark.parametrize(("model", "end_id"), [("M4", 42), ("M5", 248069)])
def test_rescore_rejects_unverifiable_or_inconsistent_thinking_splits(
    has_end_id: bool, text: str, error: str, model: str, end_id: int
) -> None:
    generation = GenerationSettings(
        answer_format="tool_call",
        enable_thinking=True,
        do_sample=True,
        seed=0,
        sampling=SamplingSettings(temperature=1.0, top_p=0.95, top_k=20),
    )
    row = RawPrediction.model_validate(
        {
            **_row(0, "oracle_gt", BOUNCE, text).model_dump(),
            "model": model,
            "generation": generation,
            "thinking_text": "reasoning",
            "thinking_tokens": 4,
            "thinking_end_token_id": end_id if has_end_id else None,
            "final_answer": TOOL_BOUNCE,
            "finish_reason": "stop",
        }
    )
    with pytest.raises(ValueError, match=error):
        score([row])
