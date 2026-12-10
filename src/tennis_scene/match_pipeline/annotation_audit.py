"""Count commands that mention external acquisition or detector use."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_EXTERNAL_ACQUISITION = re.compile(
    r"\b(?:curl|wget|pip[23]?|pipx|aria2c)\b|\bgit\s+clone\b|\b(?:https?|ftp)://"
    r"|\b(?:urlopen|urlretrieve|requests\.(?:get|post)|hf_hub_download)\b",
    re.IGNORECASE,
)
_DETECTOR = re.compile(
    r"\b(?:torch\.(?:load|hub\.load)|load_state_dict|ultralytics|cv2\.dnn"
    r"|yolo\w*|tracknet\w*)\b",
    re.IGNORECASE,
)


def audit_annotation_logs(logs: Sequence[Path]) -> dict[str, Any]:
    """Use one record per command and retain the line of any match."""
    commands = 0
    unparsed = 0
    external: list[dict[str, Any]] = []
    detectors: list[dict[str, Any]] = []
    for path in logs:
        records: dict[str, tuple[int, str]] = {}
        with path.open("rb") as stream:
            for line, raw in enumerate(stream, start=1):
                try:
                    event = json.loads(raw)
                except ValueError:
                    unparsed += 1
                    continue
                if not isinstance(event, dict):
                    unparsed += 1
                    continue
                if event.get("type") not in ("item.started", "item.completed"):
                    continue
                item = event.get("item")
                if not isinstance(item, dict):
                    unparsed += 1
                    continue
                if item.get("type") != "command_execution":
                    continue
                key, command = item.get("id"), item.get("command")
                if not isinstance(key, str) or not isinstance(command, str):
                    unparsed += 1
                    continue
                # A terminated command may only have its start event.
                records[key] = (line, command)
        commands += len(records)
        for line, command in records.values():
            location = {"file": path.name, "line": line}
            if _EXTERNAL_ACQUISITION.search(command):
                external.append(location)
            if _DETECTOR.search(command):
                detectors.append(location)
    return {
        "commands": commands,
        "unparsed_lines": unparsed,
        "external_acquisition_commands": len(external),
        "detector_commands": len(detectors),
        "external_acquisition_locations": external,
        "detector_locations": detectors,
    }
