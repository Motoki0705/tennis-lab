"""Publish a checked one-line excerpt of the most recent usable action."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

from .safety import Guard

_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")


def _inline_text(tokens: list[Token]) -> str:
    pieces = []
    for token in tokens:
        if token.type in {"text", "code_inline"}:
            pieces.append(token.content)
        elif token.type in {"softbreak", "hardbreak"}:
            pieces.append(" ")
        elif token.type == "image" and token.children:
            pieces.append(_inline_text(token.children))
    return "".join(pieces)


def _first_paragraph(value: str) -> str:
    """Read prose without code blocks, retaining link labels and inline code."""
    tokens = _MARKDOWN.parse(value)
    heading = ""
    header: list[str] = []
    header_finished = False
    for previous, token in pairwise(tokens):
        if token.type == "thead_close":
            header_finished = True
        if token.type != "inline" or not token.children:
            continue
        text = " ".join(_inline_text(token.children).split())
        if previous.type == "paragraph_open" and text:
            return text
        if previous.type == "heading_open" and not heading:
            heading = text
        elif previous.type == "th_open" and not header_finished:
            header.append(text)
    return heading or " ".join(header).strip()


def summarize_actions(
    guard: Guard, actions: Sequence[tuple[str | None, str | None]]
) -> dict[str, Any]:
    """Pick a publishable excerpt from chronological (text, received_at) pairs."""
    hidden = unavailable = 0
    for value, when in reversed(actions):
        checked = guard.text(value)
        if value is not None and checked["status"] == "visible":
            # Markdown can join pieces of a private identifier. Validate the
            # resulting text with the same secrets as the unmodified history.
            checked = guard.text(_first_paragraph(value) or None)
        if checked["status"] == "visible":
            return {
                **checked,
                "received_at": when,
                "hidden_after": hidden,
                "unavailable_after": unavailable,
            }
        if checked["status"] == "hidden":
            hidden += 1
        else:
            unavailable += 1
    return {
        "status": "hidden" if hidden else "unavailable",
        "text": None,
        "truncated": False,
        "received_at": actions[-1][1] if actions else None,
        "hidden_after": 0,
        "unavailable_after": 0,
    }
