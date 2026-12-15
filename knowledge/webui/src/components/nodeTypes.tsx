"use client";

import { Handle, Position, type NodeProps } from "reactflow";

import type { KnowledgeNode } from "@/lib/types";
import { formatMetric, issueNumbers } from "@/lib/format";
import { statusLabel } from "@/lib/filter-labels";
import { graphMetrics } from "@/lib/metrics";

const KNOWN_PROVIDERS = new Set(["claude", "codex", "gemini", "human"]);

/** Provider attribute for CSS colouring; unlisted providers share the "other" colour. */
function providerKey(provider?: string): string {
  return provider && KNOWN_PROVIDERS.has(provider) ? provider : "other";
}

function issueLabel(issue?: number | number[]): string | null {
  const issues = issueNumbers(issue);
  return issues.length ? issues.map((i) => `#${i}`).join(" ") : null;
}

export function RunNode({ data, selected }: NodeProps<KnowledgeNode>) {
  const issue = issueLabel(data.issue);
  const metrics = graphMetrics(data.metrics);
  return (
    <div className="run-node" data-provider={providerKey(data.provider)} data-selected={selected || undefined}>
      <Handle type="target" position={Position.Top} />
      <div className="run-node__head">
        <span className="run-node__provider">{data.provider ?? "?"}</span>
        {issue && <span className="run-node__issue">{issue}</span>}
        {data.status && (
          <span className={`run-node__status status-dot ${data.status}`} title={statusLabel(data.status)}>
            <span className="visually-hidden">{statusLabel(data.status)}</span>
          </span>
        )}
      </div>
      <div className="run-node__title">{data.title}</div>
      {metrics.length > 0 && (
        <div className="run-node__metrics">
          {metrics.map(([k, v]) => (
            <span key={k} className="metric-chip">
              <b>{k}</b> {formatMetric(v)}
            </span>
          ))}
        </div>
      )}
      <Handle type="source" position={Position.Bottom} />
    </div>
  );
}

export function GroupNode({ data, selected }: NodeProps<KnowledgeNode>) {
  const issue = issueLabel(data.issue);
  // A group encloses its member runs (placed inside by the layout). Its own
  // prerequisites and relations connect to the box like a run's.
  return (
    <div className={`group-node ${selected ? "group-node--selected" : ""}`}>
      <Handle type="target" position={Position.Top} />
      <div className="group-node__header">
        <span className="group-node__label">グループ {issue ?? ""}</span>
        <span className="group-node__title">{data.title}</span>
      </div>
      <Handle type="source" position={Position.Bottom} />
    </div>
  );
}

export const nodeTypes = { runNode: RunNode, groupNode: GroupNode };
