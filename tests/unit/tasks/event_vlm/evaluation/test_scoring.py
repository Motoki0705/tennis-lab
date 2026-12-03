import pytest

from src.tasks.event_vlm.evaluation.scoring import (
    GenerationSettings,
    RawPrediction,
    Status,
    compare,
    parse_prediction,
    score,
)
from src.tasks.event_vlm.schema import ContactLabel, Source
from src.tasks.event_vlm.sft.chat import WEB_SETTINGS

BOUNCE = '{"status":"resolved","kind":"bounce","subtype":"bounce"}'
SHOT = '{"status":"resolved","kind":"shot","subtype":"volley_center"}'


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


def test_parity_compares_the_same_input_and_applies_both_thresholds() -> None:
    base = [_row(i, "oracle_gt", BOUNCE, BOUNCE) for i in range(64)]
    other = [row.model_copy(update={"engine": "vllm"}) for row in base]
    other[:3] = [row.model_copy(update={"text": SHOT}) for row in other[:3]]
    other[0] = other[0].model_copy(update={"text": "not JSON"})
    assert compare(base, list(reversed(other)))["passed"]
    other[1] = other[1].model_copy(update={"text": "not JSON"})
    assert not compare(base, other)["passed"]
    other[0] = other[0].model_copy(update={"input_sha256": "e" * 64})
    with pytest.raises(ValueError, match="Parity input differs"):
        compare(base, other)
