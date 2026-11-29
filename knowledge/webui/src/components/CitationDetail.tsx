"use client";
import { useEffect, useRef } from "react";
import { ROLE_LABELS, TEXT_LABELS } from "@/lib/citation-types";
import type {
  CitationLibrary,
  CitationPaper,
  CitationRole,
  CitationSearch,
} from "@/lib/citation-types";
import { identificationPending, searchReferences } from "@/lib/citations";
import { Evidence } from "./CitationEvidence";

const FOCUSABLE =
  'a[href], button:not([disabled]), summary, select, input, [tabindex]:not([tabindex="-1"])';

/**
 * Paper detail beside the results on wide screens, or a drawer (fixed
 * position, decided by CSS) on narrow screens and over the expanded map.
 *
 * Each user open (`userOpens` increases) moves focus to the heading, and a
 * drawer keeps it inside; the caller returns focus to the opener on close.
 * Opened by a link (page load, `userOpens` 0), focus stays where the browser
 * left it, and a drawer traps focus only once the user is inside it. A Tab
 * with nothing focused enters the drawer, since the drawer covers the page
 * behind it.
 */
export function CitationDetail({
  paper,
  library,
  search,
  role,
  userOpens,
  onSelect,
  onClose,
  onPaper,
}: {
  paper: CitationPaper;
  library: CitationLibrary;
  search: CitationSearch;
  role: CitationRole | "";
  /** User opens of this detail so far; 0 when a link opened it. */
  userOpens: number;
  /** Move to another paper from inside the detail. */
  onSelect: (id: string) => void;
  onClose: () => void;
  onPaper: (id: string) => void;
}) {
  const panel = useRef<HTMLElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    panel.current?.scrollTo({ top: 0 });
  }, [paper.id, role]);
  useEffect(() => {
    if (userOpens) heading.current?.focus({ preventScroll: true });
  }, [userOpens]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
        return;
      }
      const box = panel.current;
      if (event.key !== "Tab" || !box) return;
      if (getComputedStyle(box).position !== "fixed") return;
      const active = document.activeElement;
      const nothingFocused = !active || active === document.body;
      if (!box.contains(active) && !userOpens && !nothingFocused) return;
      const items = [...box.querySelectorAll<HTMLElement>(FOCUSABLE)].filter(
        (el) => el.getClientRects().length > 0,
      );
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (!box.contains(active)) {
        event.preventDefault();
        first.focus();
      } else if (
        event.shiftKey &&
        (active === first || active === heading.current)
      ) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && active === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, userOpens]);
  const rows = searchReferences(library, search).filter(
    (r) => !role || r.reference.roles.includes(role),
  );
  const incoming = rows.filter((r) => r.target?.id === paper.id);
  const outgoing = rows.filter((r) => r.source.id === paper.id);
  const expanded = search.generations.some((g) =>
    g.expanded_ids.includes(paper.id),
  );
  const isRoot = paper.id === search.root_id;
  const citing = new Set(incoming.map((r) => r.source.id)).size;
  return (
    <aside ref={panel} className="citation-detail" aria-label="引用論文の詳細">
      <div className="citation-detail-bar">
        <p className="eyebrow">
          CITATION / {paper.year ?? "年不明"}
          {isRoot ? " · 起点" : ""}
        </p>
        <button className="citation-close" onClick={onClose}>
          閉じる (Esc)
        </button>
      </div>
      <h3 ref={heading} tabIndex={-1}>
        {paper.title}
      </h3>
      <p className="citation-detail-authors">
        {paper.authors.join(", ") || "著者不明"}
      </p>
      <div className="citation-badges">
        <span
          className={`state-${paper.text_status === "failed" ? "bad" : "ok"}`}
        >
          {TEXT_LABELS[paper.text_status]}
        </span>
        <span>{expanded ? "この探索で展開" : "この探索では未展開"}</span>
        {identificationPending(paper) && (
          <span className="state-warn">照会未完了</span>
        )}
      </div>
      <dl className="citation-detail-stats">
        <div>
          <dt>引用元</dt>
          <dd>{citing} 論文</dd>
        </div>
        <div>
          <dt>引用した文献</dt>
          <dd>{expanded ? `${outgoing.length} 件` : "未展開"}</dd>
        </div>
      </dl>
      {paper.text_reason && <p>{paper.text_reason}</p>}
      <p>{paper.summary || "研究要約の記録なし"}</p>
      <dl className="citation-ids">
        {Object.entries(paper.external_ids).map(([key, value]) => (
          <div key={key}>
            <dt>{key}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <div className="paper-actions">
        <a href={paper.source} target="_blank" rel="noreferrer">
          一次資料を開く ↗
        </a>
        {library.registeredIds[paper.id] && (
          <button onClick={() => onPaper(library.registeredIds[paper.id])}>
            Papersの詳細へ →
          </button>
        )}
      </div>
      <p className="citation-note">
        {role
          ? `${ROLE_LABELS[role]}の引用を表示中。`
          : "すべての役割を表示中。"}{" "}
        範囲はこの探索の展開済み引用元です。
      </p>
      <section aria-label="引用元と判定根拠">
        <h4>引用元 {citing} 論文</h4>
        {!incoming.length && <p>この条件での引用元なし。</p>}
        {incoming.map((r) => (
          <article
            className="citation-incoming"
            key={`${r.source.id}/${r.reference.ref_id}`}
          >
            <button
              className="related-link"
              onClick={() => onSelect(r.source.id)}
            >
              {r.source.title} → {paper.title}
            </button>
            <Evidence reference={r.reference} />
          </article>
        ))}
      </section>
      <section aria-label="この論文の参考文献">
        <h4>この論文が引用した文献</h4>
        {!expanded ? (
          <>
            <p>この探索では未展開です。</p>
            {identificationPending(paper) && (
              <>
                <p className="citation-note">
                  照会が完了していない参考文献です。展開・集計には含めず、役割の絞り込みにかかわらず表示します。
                </p>
                {paper.references
                  .filter((r) =>
                    ["pending", "unverified"].includes(r.identification_status),
                  )
                  .map((r) => (
                    <Evidence key={r.ref_id} reference={r} />
                  ))}
              </>
            )}
          </>
        ) : !outgoing.length ? (
          <p>この条件での参考文献なし。</p>
        ) : (
          outgoing.map((r) => (
            <article className="citation-incoming" key={r.reference.ref_id}>
              {r.target && (
                <button
                  className="related-link"
                  onClick={() => onSelect(r.target!.id)}
                >
                  {r.target.title} →
                </button>
              )}
              <Evidence reference={r.reference} />
            </article>
          ))
        )}
      </section>
    </aside>
  );
}
