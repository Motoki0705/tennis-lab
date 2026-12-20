from __future__ import annotations

from typing import Any

from src.tasks.event_vlm.db_qa import (
    generate_db_qa_records,
)
from src.tasks.event_vlm.db_qa.schema import LedgerQaRecord
from src.tennis_scene.analytics.facts.contracts import (
    FactLedger,
)
from src.tennis_scene.analytics.facts.policy import (
    FactPolicy,
    PolicyDecision,
)
from src.tennis_scene.analytics.facts.readings import (
    ReadingMode,
    read_view,
)
from tests.support.tasks.event_qa import (
    _FAKE_SHA,
    _project,
)


def _policy(
    ledger: FactLedger,
    decisions: dict[tuple[str, str, str | None], PolicyDecision | None] | None = None,
) -> FactPolicy:
    return FactPolicy(
        _FAKE_SHA, {}, {"ingest": ledger.input_configuration}, decisions or {}
    )


def _generate(
    snapshot: dict[str, Any],
    *,
    ledger: FactLedger | None = None,
    policy: FactPolicy | None = None,
    **kwargs: Any,
) -> tuple[list[LedgerQaRecord], str | None]:
    if ledger is None:
        ledger = _project(snapshot)
    result: tuple[list[LedgerQaRecord], str | None] = generate_db_qa_records(
        snapshot,
        ledger,
        read_view(ledger, ReadingMode.TEACHER, policy or _policy(ledger)),
        **kwargs,
    )
    return result
