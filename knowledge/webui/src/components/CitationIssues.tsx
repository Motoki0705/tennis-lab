"use client";
import { forwardRef, useMemo, useState } from "react";
import { TEXT_LABELS } from "@/lib/citation-types";
import type { CitationLibrary, CitationSearch } from "@/lib/citation-types";
import {
  citationIssueRows,
  groupCitationIssues,
  type CitationIssueGroup,
  type CitationIssueRow,
  type IssueGrouping,
} from "@/lib/citation-view";
import { Evidence } from "./CitationEvidence";

/** Issues shown per group before "show more"; also the open-by-default limit. */
export const ISSUE_PAGE_SIZE = 10;

function IssueItem({
  row,
  onSelect,
}: {
  row: CitationIssueRow;
  onSelect: (id: string, from: HTMLElement) => void;
}) {
  return (
    <article className="citation-issue">
      <div className="citation-issue-head">
        <button
          className="related-link"
          onClick={(event) => onSelect(row.source.id, event.currentTarget)}
        >
          {row.source.title}
          {row.reference ? ` / ${row.reference.ref_id}` : ""}
        </button>
        <span className="citation-badges">
          {row.problems.map((p) => (
            <span key={p} className="state-warn">
              {p}
            </span>
          ))}
        </span>
      </div>
      {row.reference ? (
        <Evidence reference={row.reference} />
      ) : (
        <div className="citation-fetch-failure">
          <strong>{TEXT_LABELS[row.source.text_status]}</strong>
          <p>{row.source.text_reason}</p>
        </div>
      )}
    </article>
  );
}

function IssueGroup({
  group,
  open,
  onSelect,
}: {
  group: CitationIssueGroup;
  open: boolean;
  onSelect: (id: string, from: HTMLElement) => void;
}) {
  const [shown, setShown] = useState(ISSUE_PAGE_SIZE);
  const rest = group.rows.length - shown;
  return (
    <details className="citation-issue-group" open={open}>
      <summary>
        <span className="citation-issue-group-title">{group.label}</span>
        <b className="citation-issue-count">{group.rows.length}</b>
        <span className="citation-issue-breakdown">
          {group.breakdown.map(([label, count]) => (
            <span key={label} title={label}>
              {label} <b>{count}</b>
            </span>
          ))}
        </span>
      </summary>
      <ol>
        {group.rows.slice(0, shown).map((row) => (
          <li key={row.key}>
            <IssueItem row={row} onSelect={onSelect} />
          </li>
        ))}
      </ol>
      {rest > 0 && (
        <button
          className="citation-more"
          onClick={() => setShown((n) => n + ISSUE_PAGE_SIZE)}
        >
          さらに {Math.min(ISSUE_PAGE_SIZE, rest)} 件を表示（残り {rest} 件）
        </button>
      )}
    </details>
  );
}

/**
 * Every recorded issue of the search, independent of the role filter, grouped
 * by citing paper or by problem kind. Large lists start collapsed.
 */
export const CitationIssues = forwardRef<
  HTMLHeadingElement,
  {
    library: CitationLibrary;
    search: CitationSearch;
    onSelect: (id: string, from: HTMLElement) => void;
  }
>(function CitationIssues({ library, search, onSelect }, heading) {
  const rows = useMemo(
    () => citationIssueRows(library, search),
    [library, search],
  );
  const [by, setBy] = useState<IssueGrouping>("source");
  const groups = useMemo(
    () => groupCitationIssues(rows, search, by),
    [rows, search, by],
  );
  const open = rows.length <= ISSUE_PAGE_SIZE;
  return (
    <section
      className="citation-issues"
      aria-label="探索の問題箇所"
      id="citation-issues"
    >
      <div className="citation-issues-head">
        <h3 ref={heading} tabIndex={-1}>
          問題箇所 ({rows.length})
        </h3>
        {rows.length > 0 && (
          <div
            className="citation-segmented"
            role="group"
            aria-label="問題箇所のまとめ方"
          >
            <button
              aria-pressed={by === "source"}
              onClick={() => setBy("source")}
            >
              引用元ごと
            </button>
            <button aria-pressed={by === "kind"} onClick={() => setBy("kind")}>
              問題種別ごと
            </button>
          </div>
        )}
      </div>
      <p className="citation-note">
        役割の絞り込みにかかわらず、展開済み引用元の全問題箇所を表示します。
        {!open &&
          ` グループを開くと引用原文・判断理由・根拠・取得失敗理由を${ISSUE_PAGE_SIZE}件ずつ読めます。`}
      </p>
      {!rows.length && <p>記録された問題箇所なし。</p>}
      {groups.map((group) => (
        <IssueGroup
          key={`${by}:${group.id}`}
          group={group}
          open={open}
          onSelect={onSelect}
        />
      ))}
    </section>
  );
});
