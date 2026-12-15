"use client";

import { useEffect, useMemo, useRef } from "react";
import type { KnowledgeGraph, KnowledgeNode } from "@/lib/types";
import type { Filters } from "@/lib/explorer";
import { formatMetric, formatValue, issueNumbers, sequenceLabel, shortDay } from "@/lib/format";
import { statusLabel, taskLabel } from "@/lib/filter-labels";
import { headlineMetrics } from "@/lib/metrics";
import { highlightParts, listedDay, monthSections, queryWords } from "@/lib/timeline";
import { FilterRelaxations } from "./LibraryFilters";
import { Icon } from "./Icon";

export function Highlight({ text, words }: { text: string; words: readonly string[] }) {
  return (
    <>
      {highlightParts(text, words).map((part, i) =>
        part.match ? <mark key={i}>{part.text}</mark> : part.text,
      )}
    </>
  );
}

export function StatusPill({ node }: { node: Pick<KnowledgeNode, "type" | "status"> }) {
  if (node.type === "group")
    return (
      <span className="status-pill" data-status="group">
        グループ
      </span>
    );
  if (!node.status) return null;
  return (
    <span className="status-pill" data-status={node.status}>
      {statusLabel(node.status)}
    </span>
  );
}

function pageWindow(page: number, pages: number): (number | null)[] {
  const wanted = new Set([0, pages - 1, page - 1, page, page + 1]);
  const list = Array.from(wanted).filter((p) => p >= 0 && p < pages).sort((a, b) => a - b);
  const out: (number | null)[] = [];
  for (const p of list) {
    const last = out.at(-1);
    if (typeof last === "number" && p - last > 1) out.push(null);
    out.push(p);
  }
  return out;
}

export function TimelineView({
  graph,
  nodes,
  filters,
  page,
  pageSize,
  selected,
  compare,
  maxCompare,
  onPage,
  onOpen,
  onCompare,
  onFilters,
}: {
  graph: KnowledgeGraph;
  nodes: KnowledgeNode[];
  filters: Filters;
  page: number;
  pageSize: number;
  selected: string | null;
  compare: string[];
  maxCompare: number;
  onPage: (page: number) => void;
  onOpen: (id: string) => void;
  onCompare: (id: string, on: boolean) => void;
  onFilters: (filters: Filters) => void;
}) {
  const pages = Math.max(1, Math.ceil(nodes.length / pageSize));
  const current = Math.min(page, pages - 1);
  const shown = nodes.slice(current * pageSize, (current + 1) * pageSize);
  const words = useMemo(() => queryWords(filters.query), [filters.query]);
  const sections = monthSections(shown);
  const top = useRef<HTMLDivElement>(null);
  const firstRender = useRef(true);
  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    // The list scrolls inside its pane on wide screens and with the page on phones.
    const list = top.current;
    if (!list) return;
    list.scrollTop = 0;
    if (list.getBoundingClientRect().top < 0) list.scrollIntoView({ block: "start" });
  }, [current]);

  // Keep the opened row in view when the detail steps through the list.
  useEffect(() => {
    if (!selected) return;
    document
      .querySelector<HTMLElement>(`.experiment-row[data-id="${CSS.escape(selected)}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [selected]);

  const papersById = useMemo(() => new Map(graph.papers.map((p) => [p.id, p])), [graph.papers]);
  const order = filters.order === "oldest" ? "実験日の古い順" : "実験日の新しい順";

  return (
    <div className="timeline" ref={top}>
      <div className="section-caption">
        <span className="section-count">{nodes.length} 件のノード</span>
        <span>
          {order} · 日付がない記録は登録日 · 比較は最大{maxCompare}件
        </span>
      </div>
      {!nodes.length && (
        <div className="empty-state">
          <Icon name="search" size={28} />
          <h3>該当する実験がありません</h3>
          <p>検索語や絞り込み条件を変更してください。</p>
          <FilterRelaxations nodes={graph.nodes} papers={graph.papers} filters={filters} onChange={onFilters} />
        </div>
      )}
      {sections.map((section, s) => (
        <section className="month-section" key={`${section.key}-${s}`}>
          <h2 className="month-heading">
            <span>{section.label}</span>
            <small>{section.items.length} 件</small>
          </h2>
          {section.items.map((n) => {
            const day = listedDay(n);
            const issues = issueNumbers(n.issue);
            const metrics = headlineMetrics(n.metrics, 2);
            const checked = compare.includes(n.id);
            const titleId = `row-title-${n.id}`;
            const linkedPapers = n.papers.filter((id) => papersById.has(id)).length;
            return (
              <article
                className="experiment-row"
                key={n.id}
                data-id={n.id}
                data-type={n.type}
                data-selected={selected === n.id || undefined}
              >
                <div className="sequence">
                  <time dateTime={day}>{shortDay(day)}</time>
                  {!n.date && <small>登録日</small>}
                </div>
                <button
                  type="button"
                  className="experiment-main"
                  aria-labelledby={titleId}
                  aria-current={selected === n.id ? "true" : undefined}
                  onClick={() => onOpen(n.id)}
                >
                  <span className="row-meta">
                    <StatusPill node={n} />
                    {n.provider && (
                      <span className="provider-chip" data-provider={n.provider}>
                        {n.provider}
                      </span>
                    )}
                    <span className="row-task">
                      {taskLabel(n.task)}
                      <span className="row-seq">#{sequenceLabel(n.sequence)}</span>
                    </span>
                    {issues.length > 0 && <span className="row-issues">Issue {issues.map((i) => `#${i}`).join(" ")}</span>}
                  </span>
                  <h3 id={titleId}>
                    <Highlight text={n.title} words={words} />
                  </h3>
                  <span className="row-sub">
                    <span className="row-id">
                      <Highlight text={n.id} words={words} />
                    </span>
                    {n.tags.slice(0, 4).map((t) => (
                      <span className="row-tag" key={t}>
                        {t}
                      </span>
                    ))}
                    {n.tags.length > 4 && <span className="row-tag row-tag--more">+{n.tags.length - 4}</span>}
                    {linkedPapers > 0 && (
                      <span className="row-papers">
                        <Icon name="paper" size={12} />
                        論文 {linkedPapers}
                      </span>
                    )}
                    {n.curvesUrl && (
                      <span className="row-papers" title="学習曲線あり">
                        <Icon name="graph" size={12} />
                        曲線
                      </span>
                    )}
                  </span>
                </button>
                <div className="row-right">
                  {metrics.map(([key, value]) => (
                    <div className="row-metric" key={key} title={`${key}: ${formatValue(value)}`}>
                      <span>{key}</span>
                      <strong>{formatMetric(value)}</strong>
                    </div>
                  ))}
                  {n.type === "run" && (
                    <label className="compare-check" data-checked={checked || undefined}>
                      <input
                        type="checkbox"
                        aria-label={`${n.id} を比較`}
                        checked={checked}
                        disabled={!checked && compare.length >= maxCompare}
                        onChange={(e) => onCompare(n.id, e.target.checked)}
                      />
                      <span aria-hidden="true">比較</span>
                    </label>
                  )}
                </div>
              </article>
            );
          })}
        </section>
      ))}
      {nodes.length > 0 && (
        <nav className="pagination" aria-label="ページ">
          <button type="button" disabled={current === 0} onClick={() => onPage(current - 1)}>
            <Icon name="chevronLeft" />
            前へ
          </button>
          <span className="pagination-pages">
            {pageWindow(current, pages).map((p, i) =>
              p === null ? (
                <span key={`gap-${i}`} className="pagination-gap" aria-hidden="true">
                  …
                </span>
              ) : (
                <button
                  type="button"
                  key={p}
                  className="pagination-page"
                  aria-current={p === current ? "page" : undefined}
                  aria-label={`${p + 1} ページ`}
                  onClick={() => onPage(p)}
                >
                  {p + 1}
                </button>
              ),
            )}
          </span>
          <span className="pagination-status">
            {current + 1} / {pages}
          </span>
          <button type="button" disabled={(current + 1) * pageSize >= nodes.length} onClick={() => onPage(current + 1)}>
            次へ
            <Icon name="chevronRight" />
          </button>
        </nav>
      )}
    </div>
  );
}
