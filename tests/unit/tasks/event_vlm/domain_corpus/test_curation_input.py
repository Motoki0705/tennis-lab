"""Check leakage guards and meaning-preserving near-duplicate calibration."""

from __future__ import annotations

from src.tasks.event_vlm.domain_corpus.curation_input import calibrate_duplicates
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import EvaluationIndex


def test_calibration_identifies_true_copy_and_preserves_rule_variants() -> None:
    rows = calibrate_duplicates()
    assert {(row["language"], row["case"]) for row in rows} == {
        (language, case)
        for language in ("en", "ja")
        for case in ("copy", "rule_number", "edition", "negation")
    }
    assert {row["case"] for row in rows if row["automatically_removed"]} == {"copy"}
    near = [row for row in rows if row["case"] != "copy"]
    assert all(row["match"]["method"] == "minhash" for row in near)


def test_meiji_contamination_screen_finds_lineage_exact_text_and_near_variant() -> None:
    # A long, specific held-out annotation has few n-grams in common with
    # independent public prose. Replacing only the player color preserves
    # most of the evaluation annotation and must still trigger the screen.
    evaluation_sentence = (
        "the player in a red shirt hits the ball near the doubles sideline "
        "before the far camera cuts."
    )
    index = EvaluationIndex(
        frozenset({"video_000/clip_041"}),
        frozenset(),
        (evaluation_sentence,),
        {},
        1,
        0,
    )
    assert index.text_matches(
        [
            "Copied annotation. " + evaluation_sentence.upper(),
            evaluation_sentence.replace("red shirt", "blue shirt"),
            "Use video_000%2Fclip_041 for the replay.",
            "A doubles sideline is a court marking.",
        ]
    ) == {
        0: "evaluation_text_exact",
        1: "evaluation_text_near",
        2: "evaluation_clip_id",
    }
