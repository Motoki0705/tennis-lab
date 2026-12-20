from src.tasks.event_vlm.rl_readiness.records import (
    CompletionRecord,
)


def _completion(question_id: str, index: int) -> CompletionRecord:
    return CompletionRecord(
        question_id=question_id,
        task="a1",
        split="val",
        sample_index=index,
        group_index=index // 8,
        text="example",
        token_ids=[17, 31],
        finish_reason="stop",
        truncated=False,
        prompt_token_ids_sha256="1" * 64,
        prompt_token_count=14,
    )
