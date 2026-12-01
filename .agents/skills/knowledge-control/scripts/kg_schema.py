"""Shared, dependency-light value checks used by knowledge writers and readers."""
from __future__ import annotations

import math
import re
from datetime import date
from ipaddress import IPv4Address, IPv6Address
from typing import Any

TASK_RE = re.compile(r"^[a-z][a-z0-9_]*$")
ID_RE = re.compile(r"^(?:run|group)-[a-z0-9]+(?:-[a-z0-9]+)*$")
NODE_TYPES = {"run", "group"}
STATUSES = {"done", "failed", "running", "planned"}
PROVIDERS = {"claude", "codex", "gemini", "human", "other"}
# Declared by nodes that a branch adds or whose status it changes (see kg_changes.py).
SUMMARY_IMPACTS = {"updated", "none"}


def nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def iso_date(value: Any) -> bool:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)):
        return False
    try:
        date.fromisoformat(str(value))
    except ValueError:
        return False
    return True


def http_url(value: Any) -> bool:
    """Validate the portable absolute-URL syntax in knowledge/docs/papers-and-citations.md.

    Check the original text, rather than accepting a parser's repaired URL.
    The TypeScript reader uses the same lexical host/port and IP checks.
    """
    if not isinstance(value, str) or re.search(r"[\x00-\x20\x7f-\x9f\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff\\]", value):
        return False
    match = re.fullmatch(r"https?://([^/?#]+)(?:[/?#].*)?", value, flags=re.IGNORECASE | re.ASCII)
    if match is None:
        return False
    authority = match[1]
    if authority.startswith("["):
        host_port = re.fullmatch(r"\[([0-9a-fA-F:.]+)\](?::([0-9]{1,5}))?", authority)
        if host_port is None:
            return False
        try:
            IPv6Address(host_port[1])
        except ValueError:
            return False
    else:
        host_port = re.fullmatch(r"([a-zA-Z0-9.-]+)(?::([0-9]{1,5}))?", authority)
        if host_port is None:
            return False
        host = host_port[1]
        dns_name = host.removesuffix(".")
        labels = dns_name.split(".")
        if len(dns_name) > 253 or any(not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label) for label in labels):
            return False
        # Browsers interpret a numeric/hex final label as an IPv4 address.
        if re.fullmatch(r"[0-9]+|0[xX][0-9a-fA-F]+", labels[-1]):
            try:
                IPv4Address(host)
            except ValueError:
                return False
    port = host_port[2]
    return port is None or int(port) <= 65535


def json_value(value: Any) -> bool:
    """Match values that can be passed through the Web UI's JSON boundary."""
    if value is None or type(value) in (str, int, bool):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if isinstance(value, list):
        return all(json_value(item) for item in value)
    if isinstance(value, dict):
        return all(nonempty_text(k) and json_value(v) for k, v in value.items())
    return False


def has_prose(body: str) -> bool:
    """Reject empty scaffolds, without dictating the wording or heading order."""
    visible = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    return any(line.strip() and not line.lstrip().startswith("#") for line in visible.splitlines())
