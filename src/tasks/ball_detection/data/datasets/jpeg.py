"""Check JPEG byte-range boundaries without decoding pixels."""

from __future__ import annotations

import re

# Within entropy-coded data, FF00 escapes a literal FF, D0–D7 are restart
# markers, and repeated FF bytes may pad the next marker.
_SCAN_MARKER = re.compile(rb"\xff[^\x00\xff\xd0-\xd7]")


def check_jpeg(payload: bytes) -> None:
    """Require a single JPEG codestream that consumes the entire byte range."""
    if payload.startswith(b"\xff\xd8") and payload.endswith(b"\xff\xd9"):
        size = len(payload)
        position = 2
        saw_scan = False
        while position + 1 < size and payload[position] == 0xFF:
            position += 1
            while position < size and payload[position] == 0xFF:
                position += 1
            if position == size:
                break
            marker = payload[position]
            position += 1
            if marker == 0xD9:
                if saw_scan and position == size:
                    return
                break
            if marker in (0x00, 0xD8) or 0xD0 <= marker <= 0xD7:
                break
            if marker == 0x01:
                continue
            if position + 2 > size:
                break
            length = int.from_bytes(payload[position : position + 2], "big")
            if length < 2 or position + length > size:
                break
            position += length
            if marker == 0xDA:
                saw_scan = True
                found = _SCAN_MARKER.search(payload, position)
                if found is None:
                    break
                position = found.start()
    raise ValueError("Expected one complete JPEG in byte range")
