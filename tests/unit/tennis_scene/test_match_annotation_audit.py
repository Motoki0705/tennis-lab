"""Count logged command signatures without executing the commands."""

import json
from pathlib import Path

from src.tennis_scene.match_pipeline.annotation_audit import audit_annotation_logs


def test_annotation_audit_counts_commands_per_attempt_and_keeps_log_locations(
    tmp_path: Path,
) -> None:
    def event(kind: str, key: int, command: str) -> str:
        return json.dumps(
            {
                "type": kind,
                "item": {
                    "type": "command_execution",
                    "id": f"item_{key}",
                    "command": command,
                },
            }
        )

    interrupted = tmp_path / "clip.attempt-1.log.jsonl"
    interrupted.write_text(
        "\n".join(
            (
                event("item.started", 0, "curl https://example.invalid"),
                event("item.completed", 0, "curl https://example.invalid"),
                event("item.started", 1, "python -m pip install fixture"),
                "{",
            )
        )
    )
    completed = tmp_path / "clip.attempt-2.log.jsonl"
    completed.write_text(
        "\n".join(
            (
                event("item.completed", 0, "wget https://example.invalid/fixture"),
                event("item.completed", 1, "git clone fixture"),
                event("item.completed", 2, "python -c 'import ultralytics; YOLO()'"),
                event(
                    "item.completed", 3, "python -c 'torch.load(\"TrackNetFast.pt\")'"
                ),
                event("item.completed", 4, "./check"),
            )
        )
    )

    assert audit_annotation_logs([interrupted, completed]) == {
        "commands": 7,
        "unparsed_lines": 1,
        "external_acquisition_commands": 4,
        "detector_commands": 2,
        "external_acquisition_locations": [
            {"file": interrupted.name, "line": 2},
            {"file": interrupted.name, "line": 3},
            {"file": completed.name, "line": 1},
            {"file": completed.name, "line": 2},
        ],
        "detector_locations": [
            {"file": completed.name, "line": 3},
            {"file": completed.name, "line": 4},
        ],
    }
