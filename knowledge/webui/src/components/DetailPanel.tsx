"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { JsonValue, KnowledgeGraph, KnowledgeNode, NodeDetail } from "@/lib/types";
import { formatValue, issueNumbers, sequenceLabel } from "@/lib/format";
import { readingStatusLabel, statusLabel, taskLabel } from "@/lib/filter-labels";
import { nodeConnections } from "@/lib/connections";
import { relationKindLabel } from "@/lib/relation-kinds";
import { commitUrl, issueUrl, knowledgeBlobUrl } from "@/lib/repo";
import { CopyButton } from "./CopyButton";
import { Icon } from "./Icon";
import { Html } from "./Html";
import { StatusPill } from "./TimelineView";

const DATE_SOURCE_LABELS: ReadonlyMap<string, string> = new Map([
  ["experiment_date", "実験日の記録"],
  ["git_added", "Git に追加された日"],
]);

type DetailState =
  | { id: string; status: "loading" }
  | { id: string; status: "ready"; detail: NodeDetail }
  | { id: string; status: "error"; message: string };

// Loaded details by node ID for this page; a reload fetches them again.
const detailCache = new Map<string, NodeDetail>();

/** The findings, artifacts and reproduction record of a node, loaded on demand. */
function useNodeDetail(id: string | undefined, attempt: number): DetailState | null {
  const [state, setState] = useState<DetailState | null>(null);
  useEffect(() => {
    if (!id) {
      setState(null);
      return;
    }
    const cached = detailCache.get(id);
    if (cached) {
      setState({ id, status: "ready", detail: cached });
      return;
    }
    setState({ id, status: "loading" });
    const controller = new AbortController();
    fetch(`/api/nodes/${encodeURIComponent(id)}`, { cache: "no-store", signal: controller.signal })
      .then(async (response) => {
        const body = (await response.json()) as { ok: true; detail: NodeDetail } | { ok: false; error: string };
        if (!body.ok) throw new Error(body.error);
        detailCache.set(id, body.detail);
        setState({ id, status: "ready", detail: body.detail });
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setState({
          id,
          status: "error",
          message: error instanceof Error ? error.message : "詳細を読み込めませんでした。",
        });
      });
    return () => controller.abort();
  }, [id, attempt]);
  return state && state.id === id ? state : id ? { id, status: "loading" } : null;
}

function KeyVals({ obj, label }: { obj?: Record<string, JsonValue>; label: string }) {
  if (!obj || Object.keys(obj).length === 0) return null;
  return (
    <table className="kv">
      <caption className="visually-hidden">{label}</caption>
      <tbody>
        {Object.entries(obj).map(([k, v]) => (
          <tr key={k}>
            <th scope="row">{k}</th>
            <td>{formatValue(v)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Scalars short enough for a tile; everything else goes to the table. */
function isTileValue(value: JsonValue): boolean {
  return (
    typeof value === "number" ||
    typeof value === "boolean" ||
    (typeof value === "string" && value.length <= 24)
  );
}

function Metrics({ metrics }: { metrics?: Record<string, JsonValue> }) {
  const entries = Object.entries(metrics ?? {});
  if (!entries.length) return null;
  const tiles = entries.filter(([, v]) => isTileValue(v)).slice(0, 6);
  const tileKeys = new Set(tiles.map(([k]) => k));
  const rest = Object.fromEntries(entries.filter(([k]) => !tileKeys.has(k)));
  return (
    <section className="panel-section" aria-labelledby="panel-metrics">
      <h3 id="panel-metrics">
        <Icon name="flask" />
        指標 <span className="count">{entries.length}</span>
      </h3>
      {tiles.length > 0 && (
        <dl className="metric-tiles">
          {tiles.map(([key, value]) => (
            <div className="metric-tile" key={key} data-wide={formatValue(value).length > 12 || undefined}>
              <dt title={key}>{key}</dt>
              <dd>{formatValue(value)}</dd>
            </div>
          ))}
        </dl>
      )}
      <KeyVals obj={rest} label="そのほかの指標" />
    </section>
  );
}

function Reproduction({ repro }: { repro?: Record<string, JsonValue> }) {
  if (!repro || !Object.keys(repro).length) return null;
  const { commit, branch, remote, command, ...rest } = repro;
  const commitLink = commitUrl(commit, remote);
  return (
    <section className="panel-section" aria-labelledby="panel-repro">
      <h3 id="panel-repro">
        <Icon name="git" />
        再現
      </h3>
      <dl className="repro">
        {commit !== undefined && (
          <div>
            <dt>コミット</dt>
            <dd>
              {commitLink ? (
                <a href={commitLink} target="_blank" rel="noreferrer" className="mono">
                  {String(commit).slice(0, 12)}
                  <Icon name="external" size={12} />
                </a>
              ) : (
                <span className="mono">{formatValue(commit)}</span>
              )}
              {typeof commit === "string" && <CopyButton text={commit} label="コミット" />}
            </dd>
          </div>
        )}
        {branch !== undefined && (
          <div>
            <dt>ブランチ</dt>
            <dd className="mono">{formatValue(branch)}</dd>
          </div>
        )}
        {remote !== undefined && (
          <div>
            <dt>リモート</dt>
            <dd className="mono">{formatValue(remote)}</dd>
          </div>
        )}
      </dl>
      {command !== undefined && (
        <div className="command">
          <div className="command-bar">
            <span>コマンド</span>
            <CopyButton text={formatValue(command)} label="コマンド" showLabel />
          </div>
          <pre>
            <code>{formatValue(command)}</code>
          </pre>
        </div>
      )}
      <KeyVals obj={rest} label="そのほかの再現情報" />
    </section>
  );
}

/** Marks a detail panel that has not shown anything yet. */
const NOT_YET = Symbol("not yet shown");

export function DetailPanel({
  node,
  graph,
  nodesById,
  position,
  onClose,
  onStep,
  onNavigate,
  onPaper,
  onTask,
}: {
  node: KnowledgeNode | null;
  graph: KnowledgeGraph;
  nodesById: ReadonlyMap<string, KnowledgeNode>;
  /** Place of the node in the current list, for previous/next. */
  position: { index: number; total: number } | null;
  onClose: () => void;
  onStep: (delta: number) => void;
  onNavigate: (id: string) => void;
  onPaper: (id: string) => void;
  onTask: (task: string) => void;
}) {
  const [attempt, setAttempt] = useState(0);
  const detail = useNodeDetail(node?.id, attempt);
  const heading = useRef<HTMLHeadingElement>(null);
  const body = useRef<HTMLDivElement>(null);
  const returnFocus = useRef<HTMLElement | null>(null);
  const shownId = useRef<string | undefined | typeof NOT_YET>(NOT_YET);
  const openId = node?.id;

  useEffect(() => {
    const listener = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented && !document.querySelector("dialog[open]")) onClose();
    };
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, [onClose]);

  // Opening moves focus to the title (announced by screen readers) and keeps
  // where it came from; closing returns there.
  useEffect(() => {
    // Runs again for the same node (React's development checks) change nothing.
    if (shownId.current === openId) return;
    // A detail opened by the address bar keeps the page's initial focus.
    const initial = shownId.current === NOT_YET;
    shownId.current = openId;
    if (!openId) {
      const back = returnFocus.current;
      returnFocus.current = null;
      if (back?.isConnected && !document.activeElement?.closest("input, textarea, select")) back.focus({ preventScroll: true });
      return;
    }
    if (!returnFocus.current) {
      const active = document.activeElement;
      returnFocus.current = active instanceof HTMLElement && !active.closest(".panel") ? active : null;
    }
    body.current?.scrollTo({ top: 0 });
    if (!initial) heading.current?.focus({ preventScroll: true });
  }, [openId]);

  const connections = useMemo(
    () => (node ? nodeConnections(node, [...graph.nodes, ...graph.linkedNodes]) : []),
    [node, graph],
  );
  const papersById = useMemo(() => new Map(graph.papers.map((p) => [p.id, p])), [graph.papers]);
  if (!node) return null;

  const issues = issueNumbers(node.issue);
  const ready = detail?.status === "ready" ? detail.detail : null;
  const listed = graph.nodes.some((n) => n.id === node.id);

  return (
    <aside className="panel" aria-label="実験の詳細" data-type={node.type}>
      <div className="panel-bar">
        <button type="button" className="panel-crumb" onClick={() => onTask(node.task)} title="このタスクの実験一覧へ">
          {taskLabel(node.task)}
          <span className="mono">#{sequenceLabel(node.sequence)}</span>
        </button>
        <div className="panel-nav">
          {position && (
            <>
              <button
                type="button"
                className="btn btn--ghost btn--icon"
                aria-label="前の記録 (k)"
                title="前の記録 (k)"
                disabled={position.index === 0}
                onClick={() => onStep(-1)}
              >
                <Icon name="chevronLeft" />
              </button>
              <span className="panel-position">
                {position.index + 1} / {position.total}
              </span>
              <button
                type="button"
                className="btn btn--ghost btn--icon"
                aria-label="次の記録 (j)"
                title="次の記録 (j)"
                disabled={position.index + 1 >= position.total}
                onClick={() => onStep(1)}
              >
                <Icon name="chevronRight" />
              </button>
            </>
          )}
          <button
            type="button"
            className="btn btn--ghost btn--icon panel__close"
            onClick={onClose}
            aria-label="閉じる (Esc)"
            title="閉じる (Esc)"
          >
            <Icon name="close" />
          </button>
        </div>
      </div>
      <div className="panel-body" ref={body}>
        <header className="panel-head">
          <div className="panel-badges">
            <StatusPill node={node} />
            {node.provider && (
              <span className="provider-chip" data-provider={node.provider}>
                {node.provider}
              </span>
            )}
            {issues.map((issue) => (
              <a className="badge" key={issue} href={issueUrl(issue)} target="_blank" rel="noreferrer">
                Issue #{issue}
                <Icon name="external" size={11} />
              </a>
            ))}
            <span className="badge badge--ghost" title={node.date ? "実験日" : "日付の記録がないため登録日"}>
              <Icon name="calendar" size={12} />
              {node.date ?? node.recordedAt}
              {!node.date && "（登録日）"}
            </span>
          </div>
          <h2 className="panel__title" tabIndex={-1} ref={heading}>
            {node.title}
          </h2>
          <p className="panel-id">
            <span className="mono">{node.id}</span>
            <CopyButton text={node.id} label="ノードID" />
          </p>
          {!listed && <p className="panel-note">この記録は現在の一覧の対象外です（論文から参照されています）。</p>}
          {node.tags.length > 0 && (
            <ul className="panel__tags" aria-label="タグ">
              {node.tags.map((t) => (
                <li key={t} className="tag">
                  {t}
                </li>
              ))}
            </ul>
          )}
        </header>

        <Metrics metrics={node.metrics} />

        <section className="panel-section" aria-labelledby="panel-findings">
          <h3 id="panel-findings">
            <Icon name="note" />
            本文
          </h3>
          {detail?.status === "loading" && (
            <div className="skeleton" aria-label="本文を読み込み中" role="status">
              <span />
              <span />
              <span />
            </div>
          )}
          {detail?.status === "error" && (
            <div className="inline-error" role="alert">
              <p>本文を読み込めませんでした: {detail.message}</p>
              <button type="button" className="btn btn--small" onClick={() => setAttempt((n) => n + 1)}>
                再読み込み
              </button>
            </div>
          )}
          {ready &&
            (ready.bodyHtml ? (
              <Html className="prose prose--panel" html={ready.bodyHtml} />
            ) : (
              <p className="muted">本文は記録されていません。</p>
            ))}
        </section>

        {node.curvesUrl && (
          <section className="panel-section" aria-labelledby="panel-curves">
            <h3 id="panel-curves">
              <Icon name="graph" />
              学習曲線
            </h3>
            <a href={node.curvesUrl} target="_blank" rel="noreferrer" className="curves-link">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img className="curves" src={node.curvesUrl} alt={`${node.id} の学習曲線（train / val）`} loading="lazy" />
            </a>
          </section>
        )}

        {connections.length > 0 && (
          <section className="panel-section" aria-labelledby="panel-related">
            <h3 id="panel-related">
              <Icon name="link" />
              関連する記録
            </h3>
            {connections.map((group) => (
              <div className="connection-group" key={group.label}>
                <h4>
                  {group.label} <span className="count">{group.items.length}</span>
                </h4>
                <ul>
                  {group.items.map(({ id, rel }) => {
                    const target = nodesById.get(id);
                    return (
                      <li key={`${id}-${rel ?? ""}`}>
                        {target ? (
                          <button type="button" className="related-link" onClick={() => onNavigate(id)}>
                            <span className="related-link__title">{target.title}</span>
                            <span className="related-link__meta">
                              {rel && (
                                <span className="badge" title={rel}>
                                  {relationKindLabel(rel)}
                                </span>
                              )}
                              {taskLabel(target.task)} #{sequenceLabel(target.sequence)}
                              {target.status && ` · ${statusLabel(target.status)}`}
                              {target.type === "group" && " · グループ"}
                            </span>
                          </button>
                        ) : (
                          <span className="related-missing">
                            {rel && `${relationKindLabel(rel)} · `}
                            {id}（見つかりません）
                          </span>
                        )}
                      </li>
                    );
                  })}
                </ul>
              </div>
            ))}
          </section>
        )}

        <section className="panel-section" aria-labelledby="panel-papers">
          <h3 id="panel-papers">
            <Icon name="paper" />
            関連論文
          </h3>
          {node.papers.length ? (
            <ul>
              {node.papers.map((id) => {
                const paper = papersById.get(id);
                return (
                  <li key={id}>
                    <button type="button" className="related-link" onClick={() => onPaper(id)}>
                      <span className="related-link__title">{paper?.title ?? id}</span>
                      <span className="related-link__meta">
                        {paper ? `${paper.year} · ${readingStatusLabel(paper.readingStatus)}` : "ライブラリ未登録"}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="muted">論文参照はまだ登録されていません。</p>
          )}
        </section>

        {node.config && Object.keys(node.config).length > 0 && (
          <section className="panel-section" aria-labelledby="panel-config">
            <h3 id="panel-config">
              <Icon name="filter" />
              設定 <span className="count">{Object.keys(node.config).length}</span>
            </h3>
            <KeyVals obj={node.config} label="設定" />
          </section>
        )}

        {ready?.artifacts && Object.keys(ready.artifacts).length > 0 && (
          <section className="panel-section" aria-labelledby="panel-artifacts">
            <h3 id="panel-artifacts">
              <Icon name="archive" />
              成果物
            </h3>
            <KeyVals obj={ready.artifacts} label="成果物" />
          </section>
        )}

        <Reproduction repro={ready?.repro} />

        <details className="panel-section panel-registration">
          <summary>登録情報</summary>
          <dl className="repro">
            <div>
              <dt>ファイル</dt>
              <dd>
                <a href={knowledgeBlobUrl(node.file)} target="_blank" rel="noreferrer" className="mono">
                  {node.file}
                  <Icon name="external" size={11} />
                </a>
              </dd>
            </div>
            <div>
              <dt>登録日</dt>
              <dd>{node.recordedAt}</dd>
            </div>
            <div>
              <dt>日付の根拠</dt>
              <dd>{node.dateSource ? DATE_SOURCE_LABELS.get(node.dateSource) ?? node.dateSource : "登録日"}</dd>
            </div>
          </dl>
        </details>
      </div>
    </aside>
  );
}
