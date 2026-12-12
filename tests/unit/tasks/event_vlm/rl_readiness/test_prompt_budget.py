from src.tasks.event_vlm.rl_readiness.prompt_budget import (
    PromptBudgetRow,
    summarize_prompt_budget,
)


def test_prompt_budget_includes_the_boundary_and_reports_overlong_questions() -> None:
    rows: list[PromptBudgetRow] = [
        {
            "scope": "val",
            "task": "a1",
            "question_id": "at-limit",
            "prompt_tokens": 6800,
            "prompt_token_ids_sha256": "a" * 64,
        },
        {
            "scope": "val",
            "task": "db_qa",
            "question_id": "over-limit",
            "prompt_tokens": 6801,
            "prompt_token_ids_sha256": "b" * 64,
        },
        {
            "scope": "pilot",
            "task": "db_qa",
            "question_id": "over-limit",
            "prompt_tokens": 6801,
            "prompt_token_ids_sha256": "b" * 64,
        },
    ]

    report = summarize_prompt_budget(rows, max_length=11920, max_new_tokens=5120)

    assert report["question_counts"] == {"val/a1": 1, "val/db_qa": 1, "pilot/db_qa": 1}
    assert report["max_prompt_tokens"] == {
        "val/a1": 6800,
        "val/db_qa": 6801,
        "pilot/db_qa": 6801,
    }
    assert report["over_budget"] == rows[1:]
