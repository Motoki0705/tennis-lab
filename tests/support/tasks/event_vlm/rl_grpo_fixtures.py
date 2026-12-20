from __future__ import annotations

from tests.support.tasks.event_rl import round_files as round_files


def _tool_xml(status: str, kind: str, subtype: str) -> str:
    return (
        "<tool_call>\n"
        "<function=submit_contact>\n"
        f"<parameter=status>\n{status}\n</parameter>\n"
        f"<parameter=kind>\n{kind}\n</parameter>\n"
        f"<parameter=subtype>\n{subtype}\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
