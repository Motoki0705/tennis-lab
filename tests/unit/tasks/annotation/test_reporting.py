from __future__ import annotations

from src.tasks.annotation.__main__ import compact_status


def test_compact_status_preserves_publication_and_counts_failures() -> None:
    status = {
        "state": "blocked",
        "annotation": {
            "complete": True,
            "products": [
                {
                    "task": "ball",
                    "product": "frames",
                    "status": "published",
                    "publication": "receipt",
                }
            ],
        },
        "workflow": {"state": "complete", "reason": "publication receipt verified"},
        "failures": [{"state": "failed", "reason": str(i)} for i in range(12)],
    }
    result = compact_status(status)
    assert result["annotation"] == status["annotation"]
    assert result["workflow"] == status["workflow"]
    assert result["failure_count"] == 12
    assert len(result["failures"]) == 10
