"""Knowledge evidence and provenance cards shared by checkpoint consumers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode

import yaml

__all__ = ["KnowledgeNode", "ProvenanceCard", "build_card", "load_node"]


@dataclass(frozen=True)
class KnowledgeNode:
    node_id: str
    title: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    artifacts: dict[str, Any]
    link: str

    def require_digest(self, artifact: str, expected: str) -> None:
        recorded = self.artifacts["sha256"][artifact]
        if recorded != expected:
            raise ValueError(f"Artifact {artifact} SHA-256 differs from {self.node_id}")


def load_node(knowledge_root: Path, task: str, node_id: str) -> KnowledgeNode:
    """Read one explicitly named run and preserve its structured evidence."""
    for value in (task, node_id):
        if not value or not all(c.isalnum() or c in "-_" for c in value):
            raise ValueError(f"Invalid knowledge identifier: {value!r}")
    matches = sorted((knowledge_root / "nodes" / task).glob(f"*-{node_id}.md"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one knowledge node {task}/{node_id}, found {len(matches)}"
        )
    header, closing, _ = matches[0].read_text(encoding="utf-8").partition("\n---\n")
    opening, _, frontmatter = header.partition("\n")
    if opening != "---" or not closing:
        raise ValueError(f"Missing YAML frontmatter in {matches[0]}")
    metadata = yaml.safe_load(frontmatter)
    if (
        not isinstance(metadata, dict)
        or metadata.get("id") != node_id
        or metadata.get("task") != task
        or metadata.get("type") != "run"
    ):
        raise ValueError(f"Unexpected knowledge node identity in {matches[0]}")
    config = metadata.get("config", {})
    metrics = metadata.get("metrics", {})
    artifacts = metadata.get("artifacts", {})
    title = metadata.get("title")
    if not (
        isinstance(title, str)
        and isinstance(config, dict)
        and isinstance(metrics, dict)
        and isinstance(artifacts, dict)
    ):
        raise ValueError(f"Invalid knowledge fields in {matches[0]}")
    return KnowledgeNode(
        node_id, title, config, metrics, artifacts, "/?" + urlencode({"node": node_id})
    )


@dataclass(frozen=True)
class ProvenanceCard:
    model_id: str
    base: dict[str, Any]
    method: str
    data: dict[str, Any]
    checkpoint: dict[str, Any]
    training: KnowledgeNode | None
    validation: tuple[KnowledgeNode, ...]
    knowledge_status: Literal["knowledge", "knowledge未記録"]
    description: str


def build_card(
    model_id: str,
    *,
    base: dict[str, Any],
    method: str,
    data: dict[str, Any],
    checkpoint: dict[str, Any],
    training: KnowledgeNode | None = None,
    validation: tuple[KnowledgeNode, ...] = (),
    summary: str | None = None,
) -> ProvenanceCard:
    status: Literal["knowledge", "knowledge未記録"] = (
        "knowledge" if training or validation else "knowledge未記録"
    )
    pieces = [method]
    if summary:
        pieces.append(summary)
    if status == "knowledge未記録":
        pieces.append(status)
    return ProvenanceCard(
        model_id,
        base,
        method,
        data,
        checkpoint,
        training,
        validation,
        status,
        " / ".join(pieces),
    )
