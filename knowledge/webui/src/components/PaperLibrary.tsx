"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { papersByReadingDate } from "@/lib/explorer";
import { NOTE_WRITER_LABELS, readingStatusLabel, taskLabel } from "@/lib/filter-labels";
import { externalIdLinks } from "@/lib/external-ids";
import { formatUtcTimestamp, sequenceLabel, sourceHost } from "@/lib/format";
import { relationKindLabel } from "@/lib/relation-kinds";
import { issueUrl, knowledgeBlobUrl, pullUrl } from "@/lib/repo";
import { queryWords } from "@/lib/timeline";
import type {
  KnowledgeGraph,
  KnowledgeNode,
  NoteWriter,
  Paper,
  PaperNote,
  PaperSearchMatch,
  ReadingEndpoint,
} from "@/lib/types";
import { CitationSearchList } from "./CitationExplorer";
import { CopyButton } from "./CopyButton";
import { Icon } from "./Icon";
import { Html } from "./Html";
import { Highlight } from "./TimelineView";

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

  const resolved = useMemo(() => {
    if (!response?.result.ok) return null;
    const matches: Paper[] = [];
    for (const match of response.result.matches) {
      const paper = papersById.get(match.id);
      if (!paper) return { error: "ライブラリが更新されました。ページを再読み込みしてください。" };
      matches.push({ ...paper, ...match });
    }
    return { matches };
  }, [response, papersById]);

  if (!params) return { matches: timeline, pending: false, error: null };
  if (response?.params !== params || response.attempt !== attempt)
    return { matches: NO_PAPERS, pending: true, error: null };
  if (!response.result.ok) return { matches: NO_PAPERS, pending: false, error: response.result.error };
  if (!resolved || "error" in resolved) return { matches: NO_PAPERS, pending: false, error: resolved?.error ?? null };
  return { matches: resolved.matches, pending: false, error: null };
}

const NO_PAPERS: Paper[] = [];

const AUTHOR_LABELS: ReadonlyMap<string, string> = new Map([
  ["user", "ユーザー"],
  ["ai", "AI"],
]);

function WriterBadge({ writer }: { writer: NoteWriter }) {
  return (
    <span className="paper-writer" data-writer={writer}>
      <Icon name={writer === "ai" ? "sparkle" : "user"} size={12} />
      {NOTE_WRITER_LABELS.get(writer)}
    </span>
  );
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

function authorLine(authors: string[], max: number): string {
  return authors.length > max ? `${authors.slice(0, max).join(", ")} ほか${authors.length - max}名` : authors.join(", ");
}

/** The note shown on a card: the reader's latest note, else the latest AI note. */
function previewNote(paper: Paper): PaperNote | undefined {
  const latest = (notes: PaperNote[]) =>
    notes.reduce<PaperNote | undefined>((best, n) => (!best || n.recordedAt > best.recordedAt ? n : best), undefined);
  return latest(paper.notes.filter((n) => n.writer !== "ai")) ?? latest(paper.notes);
}

function RelationTarget({
  endpoint,
  paper,
  graph,
  nodesById,
  onPaper,
  onNode,
}: {
  endpoint: ReadingEndpoint;
  paper: Paper;
  graph: KnowledgeGraph;
  nodesById: ReadonlyMap<string, KnowledgeNode>;
  onPaper: (id: string) => void;
  onNode: (id: string) => void;
}) {
  const { type, id } = endpoint;
  if (type === "paper") {
    return (
      <button type="button" className="related-link" onClick={() => onPaper(id)}>
        <span className="related-link__title">{graph.papers.find((p) => p.id === id)?.title ?? id}</span>
        <span className="related-link__meta">論文</span>
      </button>
    );
  }
  if (type === "node") {
    const node = nodesById.get(id);
    return (
      <button type="button" className="related-link" onClick={() => onNode(id)}>
        <span className="related-link__title">{node?.title ?? id}</span>
        <span className="related-link__meta">
          実験の記録{node ? ` · ${taskLabel(node.task)} #${sequenceLabel(node.sequence)}` : ""}
        </span>
      </button>
    );
  }
  if (type === "code") return <code className="relation-code">{id}</code>;
  if (type === "note") {
    if (paper.notes.some((note) => note.id === id)) return <a href={`#${id}`}>メモ {id}</a>;
    return (
      <>
        <span>メモ {id}</span>
        {graph.papers.filter((p) => p.notes.some((note) => note.id === id)).map((p) => (
          <button type="button" className="related-link" key={p.id} onClick={() => onPaper(p.id)}>
            <span className="related-link__title">{p.title}</span>
          </button>
        ))}
      </>
    );
  }
  return (
    <a className="relation-external" href={type === "issue" ? issueUrl(id) : pullUrl(id)} target="_blank" rel="noreferrer">
      {type === "issue" ? "Issue" : "PR"} #{id}
      <Icon name="external" size={12} />
    </a>
  );
}

function PaperOverview({
  graph,
  onPaper,
  onCitationSearch,
}: {
  graph: KnowledgeGraph;
  onPaper: (id: string) => void;
  onCitationSearch: (id: string) => void;
}) {
  const stats = useMemo(() => {
    const byId = new Map(graph.papers.map((p) => [p.id, p]));
    const read = graph.papers.filter((p) => p.readingStatus === "read").length;
    const notes = new Map<string, PaperNote>();
    for (const paper of graph.papers) for (const note of paper.notes) notes.set(note.id, note);
    const relations = new Set(graph.papers.flatMap((p) => p.relations.map((r) => r.id))).size;
    // Newest first; the loader guarantees every paper a note names exists.
    const recent = Array.from(notes.values())
      .sort((a, b) => b.recordedAt.localeCompare(a.recordedAt))
      .slice(0, 6)
      .map((note) => ({ note, papers: note.paperIds.map((id) => byId.get(id)!) }));
    return { read, unverified: graph.papers.length - read, notes: notes.size, relations, recent };
  }, [graph.papers]);
  return (
    <div className="papers-overview">
      <dl className="overview-stats">
        <div>
          <dt>論文</dt>
          <dd>{graph.papers.length}</dd>
        </div>
        <div>
          <dt>読了</dt>
          <dd>{stats.read}</dd>
        </div>
        <div>
          <dt>未確認</dt>
          <dd>{stats.unverified}</dd>
        </div>
        <div>
          <dt>メモ</dt>
          <dd>{stats.notes}</dd>
        </div>
        <div>
          <dt>関係</dt>
          <dd>{stats.relations}</dd>
        </div>
      </dl>
      <p className="overview-hint">
        <Icon name="info" />
        左の一覧から論文を選ぶと、メモ・研究の要点・関係がここに表示されます。
      </p>
      {stats.recent.length > 0 && (
        <section className="overview-section" aria-labelledby="recent-notes-title">
          <h3 id="recent-notes-title">
            <Icon name="note" />
            最近のメモ
          </h3>
          <ul className="recent-notes">
            {stats.recent.map(({ note, papers }) => (
              <li key={note.id} data-writer={note.writer}>
                <div className="paper-record-meta">
                  <WriterBadge writer={note.writer} />
                  <span className="muted">{formatUtcTimestamp(note.recordedAt)}</span>
                </div>
                <p className="recent-note__excerpt">{note.excerpt}</p>
                <div className="recent-note__papers">
                  {papers.map((p) => (
                    <button type="button" key={p.id} className="text-link" onClick={() => onPaper(p.id)}>
                      {p.title}
                    </button>
                  ))}
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}
      <CitationSearchList result={graph.citations} onOpen={onCitationSearch} />
    </div>
  );
}

export function PaperLibrary({
  graph,
  papers,
  paper,
  searching,
  query,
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
  query: string;
  pending: boolean;
  failed: boolean;
  unverifiedSuggestion?: { count: number; onShow: () => void };
  onPaper: (id: string) => void;
  onNode: (id: string) => void;
  onCitationSearch: (id: string) => void;
}) {
  const paperId = paper?.id ?? "";
  const heading = useRef<HTMLHeadingElement>(null);
  const detailRef = useRef<HTMLElement>(null);
  const moveFocus = useRef(false);
  const words = useMemo(() => queryWords(query), [query]);
  const nodesById = useMemo(
    () => new Map([...graph.linkedNodes, ...graph.nodes].map((n) => [n.id, n])),
    [graph.nodes, graph.linkedNodes],
  );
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
  const papersById = useMemo(() => new Map(graph.papers.map((p) => [p.id, p])), [graph.papers]);
  const references = referencesByPaper.get(paperId) ?? [];
  function selectPaper(id: string) {
    moveFocus.current = id !== paperId;
    onPaper(id);
  }
  useEffect(() => {
    detailRef.current?.scrollTo({ top: 0 });
    document
      .querySelector<HTMLElement>(`.paper-card[data-paper-id="${CSS.escape(paperId)}"]`)
      ?.scrollIntoView({ block: "nearest" });
    if (!moveFocus.current) return;
    moveFocus.current = false;
    heading.current?.focus({ preventScroll: true });
    heading.current?.scrollIntoView({ block: "nearest" });
  }, [paperId]);

  const ids = paper ? externalIdLinks(paper.externalIds) : [];
  const userNotes = paper?.notes.filter((n) => n.writer !== "ai").length ?? 0;

  return (
    <div className="paper-library" data-detail-open={Boolean(paper)}>
      <section className="paper-list" aria-label="論文一覧" aria-busy={pending}>
        {pending && (
          <div className="skeleton paper-list__pending" role="status" aria-label="検索中">
            <span />
            <span />
            <span />
          </div>
        )}
        {!pending && !failed && (
          <>
            <div className="section-caption">
              <span>{searching ? "検索結果（関連の強い順）" : "読んだ日が新しい順"}</span>
              <span className="section-count">{papers.length} 件</span>
            </div>
            <div className="paper-grid">
              {papers.map((p) => {
                const note = previewNote(p);
                const refs = referencesByPaper.get(p.id)?.length ?? 0;
                return (
                  <button
                    type="button"
                    className={`paper-card ${paperId === p.id ? "selected" : ""}`}
                    key={p.id}
                    id={`card-${p.id}`}
                    data-paper-id={p.id}
                    aria-pressed={paperId === p.id}
                    onClick={() => selectPaper(p.id)}
                  >
                    <span className="paper-card-head">
                      <ReadingBadge paper={p} />
                      <ReadDate paper={p} />
                    </span>
                    <h3>
                      <Highlight text={p.title} words={words} />
                    </h3>
                    <span className="paper-card-authors">
                      {authorLine(p.authors, 2)} · {p.year}
                    </span>
                    {note && (
                      <span className="paper-card-note" data-writer={note.writer}>
                        <span className="paper-card-note__text">
                          <Icon name={note.writer === "ai" ? "sparkle" : "note"} size={12} />
                          <Highlight text={note.excerpt} words={words} />
                        </span>
                      </span>
                    )}
                    <span className="paper-card-counts">
                      {p.notes.length > 0 && <span>メモ {p.notes.length}</span>}
                      {p.relations.length > 0 && <span>関係 {p.relations.length}</span>}
                      {refs > 0 && <span>関連実験 {refs}</span>}
                      {Object.keys(p.adoptions).map((task) => (
                        <span key={task} className="paper-card-task">
                          {taskLabel(task)}
                        </span>
                      ))}
                    </span>
                  </button>
                );
              })}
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
                ) : (
                  "該当する論文がありません。"
                )}
              </div>
            )}
          </>
        )}
      </section>
      {paper ? (
        <article className="paper-detail" aria-labelledby="paper-detail-title" ref={detailRef}>
          <div className="paper-detail-bar">
            <button
              type="button"
              className="text-button paper-detail-back"
              onClick={() => {
                onPaper("");
                document.getElementById(`card-${paper.id}`)?.focus();
              }}
            >
              <Icon name="chevronLeft" />
              閉じる
            </button>
            <div className="paper-detail-meta">
              <ReadingBadge paper={paper} />
              <ReadDate paper={paper} />
            </div>
          </div>
          <h2 id="paper-detail-title" tabIndex={-1} ref={heading}>
            {paper.title}
          </h2>
          <p className="paper-detail-authors">
            {paper.authors.join(", ")} · {paper.year}
          </p>
          <div className="paper-actions">
            <a href={paper.source} target="_blank" rel="noreferrer" className="btn btn--primary">
              一次資料を開く
              <Icon name="external" size={13} />
              <span className="paper-source-host">{sourceHost(paper.source)}</span>
            </a>
            {ids.map((id) =>
              id.href ? (
                <a key={id.namespace} className="badge" href={id.href} target="_blank" rel="noreferrer" title={`${id.label}: ${id.value}`}>
                  {id.label} <span className="mono">{id.value}</span>
                  <Icon name="external" size={11} />
                </a>
              ) : (
                <span key={id.namespace} className="badge" title={id.namespace}>
                  {id.label} <span className="mono">{id.value}</span>
                </span>
              ),
            )}
          </div>
          <p className="paper-detail-path">
            <a href={knowledgeBlobUrl(paper.file)} target="_blank" rel="noreferrer" className="mono">
              {paper.file}
            </a>
            <CopyButton text={paper.id} label="論文ID" />
          </p>
          {paper.notes.length > 0 && (
            <section className="paper-section" aria-labelledby="paper-notes-title">
              <h3 id="paper-notes-title">
                メモ
                <span className="count" aria-hidden="true">
                  {paper.notes.length}
                  {userNotes > 0 && userNotes < paper.notes.length ? `（ユーザー ${userNotes}）` : ""}
                </span>
              </h3>
              <ol className="paper-notes">
                {paper.notes.map((note) => {
                  const shared = note.paperIds.filter((id) => id !== paper.id);
                  return (
                    <li id={note.id} key={note.id} data-writer={note.writer}>
                      <div className="paper-record-meta">
                        <WriterBadge writer={note.writer} />
                        <time dateTime={note.recordedAt}>{formatUtcTimestamp(note.recordedAt)}</time>
                      </div>
                      <Html className="prose" html={note.bodyHtml} />
                      {shared.length > 0 && (
                        <p className="note-shared">
                          <Icon name="link" size={12} />
                          ほかの論文にも付いたメモ:
                          {shared.map((id) => (
                            <button type="button" key={id} className="text-link" onClick={() => selectPaper(id)}>
                              {papersById.get(id)?.title ?? id}
                            </button>
                          ))}
                        </p>
                      )}
                    </li>
                  );
                })}
              </ol>
            </section>
          )}
          <section className="paper-section" aria-labelledby="paper-summary-title">
            <div className="paper-section-head">
              <h3 id="paper-summary-title">研究の要点</h3>
              <WriterBadge writer="ai" />
            </div>
            {paper.summaries.map((summary) => (
              <p key={summary} className="paper-summary">
                {summary}
              </p>
            ))}
            <Html className="prose" html={paper.bodyHtml} />
          </section>
          {Object.keys(paper.adoptions).length > 0 && (
            <section className="paper-section">
              <h3>採録理由</h3>
              {Object.entries(paper.adoptions).map(([task, reasons]) => (
                <div key={task} className="paper-adoption-task">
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
            <section className="paper-section" aria-labelledby="paper-relations-title">
              <h3 id="paper-relations-title">
                関係
                <span className="count" aria-hidden="true">
                  {paper.relations.length}
                </span>
              </h3>
              <ul className="paper-relations">
                {paper.relations.map((relation) => (
                  <li key={relation.id} data-direction={relation.direction}>
                    <div className="paper-record-meta">
                      <span className="relation-kind" title={relation.kind}>
                        {relation.direction === "incoming" ? "関連元" : "関連先"} · {relationKindLabel(relation.kind)}
                      </span>
                      <WriterBadge writer={relation.author} />
                      {relation.status === "proposed" && <span className="badge badge--warn">提案</span>}
                      {relation.viaNote && <a href={`#${relation.viaNote}`}>紐づくメモ</a>}
                    </div>
                    <div className="relation-target">
                      {relation.direction === "incoming" ? (
                        <>
                          <RelationTarget
                            endpoint={relation.endpoint}
                            paper={paper}
                            graph={graph}
                            nodesById={nodesById}
                            onPaper={selectPaper}
                            onNode={onNode}
                          />
                          <span className="relation-arrow" aria-hidden="true">
                            → この論文
                          </span>
                        </>
                      ) : (
                        <>
                          <span className="relation-arrow" aria-hidden="true">
                            この論文 →
                          </span>
                          <RelationTarget
                            endpoint={relation.endpoint}
                            paper={paper}
                            graph={graph}
                            nodesById={nodesById}
                            onPaper={selectPaper}
                            onNode={onNode}
                          />
                        </>
                      )}
                    </div>
                    <p className="relation-evidence">{relation.evidence}</p>
                  </li>
                ))}
              </ul>
            </section>
          )}
          {references.length > 0 && (
            <section className="paper-section">
              <h3>
                この論文を参照する実験
                <span className="count" aria-hidden="true">
                  {references.length}
                </span>
              </h3>
              <ul>
                {references.map((n) => (
                  <li key={n.id}>
                    <button type="button" className="related-link" onClick={() => onNode(n.id)}>
                      <span className="related-link__title">{n.title}</span>
                      <span className="related-link__meta">
                        {taskLabel(n.task)} #{sequenceLabel(n.sequence)} · {n.date ?? n.recordedAt}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}
          {paper.reading.length > 0 && (
            <section className="paper-section">
              <h3>読書の記録</h3>
              <ol className="reading-history">
                {paper.reading.map((event, index) => (
                  <li key={index}>
                    <span className={`reading-status-dot ${event.status}`} aria-hidden="true" />
                    {readingStatusLabel(event.status)}
                    <span className="muted">
                      {AUTHOR_LABELS.get(event.author) ?? event.author}
                      {event.date ? ` · ${event.date}` : ""}
                    </span>
                  </li>
                ))}
              </ol>
            </section>
          )}
        </article>
      ) : (
        <PaperOverview graph={graph} onPaper={selectPaper} onCitationSearch={onCitationSearch} />
      )}
    </div>
  );
}
