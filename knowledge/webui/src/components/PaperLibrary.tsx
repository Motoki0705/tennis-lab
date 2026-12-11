"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { findNode, papersByReadingDate } from "@/lib/explorer";
import { NOTE_WRITER_LABELS, readingStatusLabel, taskLabel } from "@/lib/filter-labels";
import type { KnowledgeGraph, KnowledgeNode, NoteWriter, Paper, PaperSearchMatch, ReadingEndpoint } from "@/lib/types";
import { CitationSearchList } from "./CitationExplorer";

type SearchResponse = { ok: true; matches: PaperSearchMatch[] } | { ok: false; error: string };

export function usePaperSearch(papers: Paper[], params: string, attempt: number) {
  const [response, setResponse] = useState<{
    params: string;
    attempt: number;
    result: SearchResponse;
  } | null>(null);
  const timeline = useMemo(() => papersByReadingDate(papers), [papers]);
  const papersById = useMemo(() => new Map(papers.map((paper) => [paper.id, paper])), [papers]);

  useEffect(() => {
    if (!params) {
      setResponse(null);
      return;
    }
    const controller = new AbortController();
    async function search() {
      const result: SearchResponse = await fetch(`/api/papers/search?${params}`, {
        cache: "no-store",
        signal: controller.signal,
      }).then(async (http) => {
        const body: SearchResponse = await http.json();
        if (!http.ok && body.ok) throw new Error(`HTTP ${http.status}`);
        return body;
      }).catch(() => ({ ok: false, error: "検索サーバーの応答を読み取れません。" }));
      if (!controller.signal.aborted) setResponse({ params, attempt, result });
    }
    void search();
    return () => controller.abort();
  }, [params, attempt]);

  if (!params) return { matches: timeline, pending: false, error: null };
  if (response?.params !== params || response.attempt !== attempt)
    return { matches: [], pending: true, error: null };
  if (!response.result.ok) return { matches: [], pending: false, error: response.result.error };
  const matches: Paper[] = [];
  for (const match of response.result.matches) {
    const paper = papersById.get(match.id);
    if (!paper) return { matches: [], pending: false, error: "ライブラリが更新されました。ページを再読み込みしてください。" };
    matches.push({ ...paper, ...match });
  }
  return { matches, pending: false, error: null };
}

function WriterBadge({ writer }: { writer: NoteWriter }) {
  return <span className="paper-writer" data-writer={writer}>{NOTE_WRITER_LABELS.get(writer)}</span>;
}

function ReadDate({ paper }: { paper: Paper }) {
  return (
    <span className="paper-read-date">
      読んだ日 {paper.readDate ? <time dateTime={paper.readDate}>{paper.readDate}</time> : "不明"}
    </span>
  );
}

function ReadingBadge({ paper }: { paper: Paper }) {
  return (
    <span className={`reading-status-badge ${paper.readingStatus}`}>
      {readingStatusLabel(paper.readingStatus)}
    </span>
  );
}

const REPO_URL = "https://github.com/Motoki0705/tennis-lab";

function RelationTarget({
  endpoint,
  paper,
  graph,
  onPaper,
  onNode,
}: {
  endpoint: ReadingEndpoint;
  paper: Paper;
  graph: KnowledgeGraph;
  onPaper: (id: string) => void;
  onNode: (id: string) => void;
}) {
  const { type, id } = endpoint;
  if (type === "paper") {
    return <button className="related-link" onClick={() => onPaper(id)}>{graph.papers.find((p) => p.id === id)?.title ?? id} →</button>;
  }
  if (type === "node") {
    return <button className="related-link" onClick={() => onNode(id)}>{findNode(graph, id)?.title ?? id} →</button>;
  }
  if (type === "code") return <code>{id}</code>;
  if (type === "note") {
    if (paper.notes.some((note) => note.id === id))
      return <a href={`#${id}`}>メモ {id}</a>;
    return (
      <>
        <span>メモ {id}</span>
        {graph.papers.filter((p) => p.notes.some((note) => note.id === id)).map((p) => (
          <button className="related-link" key={p.id} onClick={() => onPaper(p.id)}>{p.title} →</button>
        ))}
      </>
    );
  }
  return (
    <a href={`${REPO_URL}/${type === "issue" ? "issues" : "pull"}/${id}`} target="_blank" rel="noreferrer">
      {type === "issue" ? "Issue" : "PR"} #{id} ↗
    </a>
  );
}

export function PaperLibrary({
  graph,
  papers,
  paper,
  searching,
  pending,
  failed,
  unverifiedSuggestion,
  onPaper,
  onNode,
  onCitationSearch,
}: {
  graph: KnowledgeGraph;
  papers: Paper[];
  paper?: Paper;
  searching: boolean;
  pending: boolean;
  failed: boolean;
  unverifiedSuggestion?: { count: number; onShow: () => void };
  onPaper: (id: string) => void;
  onNode: (id: string) => void;
  onCitationSearch: (id: string) => void;
}) {
  const paperId = paper?.id ?? "";
  const heading = useRef<HTMLHeadingElement>(null);
  const moveFocus = useRef(false);
  const referencesByPaper = useMemo(() => {
    const byPaper = new Map<string, KnowledgeNode[]>();
    for (const node of graph.nodes) {
      for (const id of new Set(node.papers)) {
        const references = byPaper.get(id);
        if (references) references.push(node);
        else byPaper.set(id, [node]);
      }
    }
    return byPaper;
  }, [graph.nodes]);
  const references = referencesByPaper.get(paperId) ?? [];
  function selectPaper(id: string) {
    moveFocus.current = id !== paperId;
    onPaper(id);
  }
  useEffect(() => {
    if (!moveFocus.current) return;
    moveFocus.current = false;
    heading.current?.focus({ preventScroll: true });
    heading.current?.scrollIntoView({ block: "nearest" });
  }, [paperId]);

  return (
    <div className="paper-library">
      <CitationSearchList result={graph.citations} onOpen={onCitationSearch} />
      <div className="paper-results" data-detail-open={Boolean(paper)}>
        <section className="paper-list" aria-label="論文一覧" aria-busy={pending}>
          {!pending && !failed && (
            <>
              <div className="section-caption">
                <span>{searching ? "検索結果" : "読んだ日が新しい順"}</span>
              </div>
              <div className="paper-grid">
                {papers.map((p) => (
                  <button
                    className={`paper-card ${paperId === p.id ? "selected" : ""}`}
                    key={p.id}
                    id={`card-${p.id}`}
                    data-paper-id={p.id}
                    aria-pressed={paperId === p.id}
                    onClick={() => selectPaper(p.id)}
                  >
                    <div className="paper-card-head">
                      <ReadDate paper={p} />
                      <ReadingBadge paper={p} />
                    </div>
                    <h3>{p.title}</h3>
                    <p>
                      {p.authors.slice(0, 2).join(", ")}
                      {p.authors.length > 2 ? " et al." : ""} · {p.year}
                    </p>
                    <span>
                      {[
                        p.notes.length ? `メモ ${p.notes.length}件` : "",
                        referencesByPaper.has(p.id) ? `関連ノード ${referencesByPaper.get(p.id)!.length}件` : "",
                      ].filter(Boolean).join(" · ")}
                    </span>
                  </button>
                ))}
              </div>
              {!papers.length && (
                <div className="empty-state">
                  {unverifiedSuggestion ? (
                    <>
                      <p>読了の論文はまだありません。未確認の論文が{unverifiedSuggestion.count}件あります。</p>
                      <button className="detail-toggle" type="button" onClick={unverifiedSuggestion.onShow}>
                        未確認の論文を表示
                      </button>
                    </>
                  ) : "該当する論文がありません。"}
                </div>
              )}
            </>
          )}
        </section>
        {paper && (
          <article className="paper-detail" aria-labelledby="paper-detail-title">
            <div className="paper-detail-meta">
              <ReadingBadge paper={paper} />
              <ReadDate paper={paper} />
              <button
                className="text-button"
                onClick={() => {
                  onPaper("");
                  document.getElementById(`card-${paper.id}`)?.focus();
                }}
              >
                閉じる
              </button>
            </div>
            <h2 id="paper-detail-title" tabIndex={-1} ref={heading}>{paper.title}</h2>
            <p>{paper.authors.join(", ")} · {paper.year}</p>
            <p className="paper-detail-path">{paper.file}</p>
            <div className="paper-actions">
              <a href={paper.source} target="_blank" rel="noreferrer">一次資料を開く ↗</a>
            </div>
            {paper.notes.length > 0 && (
              <section aria-labelledby="paper-notes-title">
                <h3 id="paper-notes-title">メモ</h3>
                <ol className="paper-notes">
                  {paper.notes.map((note) => (
                    <li id={note.id} key={note.id}>
                      <div className="paper-record-meta">
                        <WriterBadge writer={note.writer} />
                        <time dateTime={note.recordedAt}>{note.recordedAt.replace("T", " ").replace("Z", " UTC")}</time>
                      </div>
                      <div className="prose" dangerouslySetInnerHTML={{ __html: note.bodyHtml }} />
                    </li>
                  ))}
                </ol>
              </section>
            )}
            <section aria-labelledby="paper-summary-title">
              <div className="paper-record-meta">
                <h3 id="paper-summary-title">研究の要点</h3>
                <WriterBadge writer="ai" />
              </div>
              {paper.summaries.map((summary) => <p key={summary}>{summary}</p>)}
              <div className="prose" dangerouslySetInnerHTML={{ __html: paper.bodyHtml }} />
            </section>
            {Object.keys(paper.adoptions).length > 0 && (
              <section>
                <h3>採録理由</h3>
                {Object.entries(paper.adoptions).map(([task, reasons]) => (
                  <div key={task}>
                    <h4>{taskLabel(task)}</h4>
                    {reasons.map(({ author, reason }, index) => (
                      <div className="paper-adoption" key={index}>
                        <WriterBadge writer={author} />
                        <p>{reason}</p>
                      </div>
                    ))}
                  </div>
                ))}
              </section>
            )}
            {paper.relations.length > 0 && (
              <section aria-labelledby="paper-relations-title">
                <h3 id="paper-relations-title">関係</h3>
                <ul className="paper-relations">
                  {paper.relations.map((relation) => (
                    <li key={relation.id}>
                      <div className="paper-record-meta">
                        <span>{relation.direction === "incoming" ? "関連元" : "関連先"} · {relation.kind}</span>
                        <WriterBadge writer={relation.author} />
                        {relation.status === "proposed" && <span>提案</span>}
                        {relation.viaNote && <a href={`#${relation.viaNote}`}>紐づくメモ</a>}
                      </div>
                      <RelationTarget endpoint={relation.endpoint} paper={paper} graph={graph} onPaper={selectPaper} onNode={onNode} />
                      <p>{relation.evidence}</p>
                    </li>
                  ))}
                </ul>
              </section>
            )}
            {references.length > 0 && (
              <section>
                <h3>この研究を参照する実験</h3>
                {references.map((n) => (
                  <button className="related-link" key={n.id} onClick={() => onNode(n.id)}>
                    {n.task} / {String(n.sequence).padStart(6, "0")} · {n.title} →
                  </button>
                ))}
              </section>
            )}
          </article>
        )}
      </div>
    </div>
  );
}
