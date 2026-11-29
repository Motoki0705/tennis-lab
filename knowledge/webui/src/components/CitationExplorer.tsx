"use client";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type RefObject,
} from "react";
import { flushSync } from "react-dom";
import {
  CITATION_ROLES,
  ROLE_LABELS,
  SEARCH_LABELS,
  TEXT_LABELS,
} from "@/lib/citation-types";
import type {
  CitationLoadResult,
  CitationReadLibrary,
  CitationRole,
} from "@/lib/citation-types";
import {
  citationRelations,
  identificationPending,
  rankCitations,
  searchReferences,
  type CitationRelation,
} from "@/lib/citations";
import {
  citationIssueRows,
  groupCitationIssues,
  roleRelationCounts,
} from "@/lib/citation-view";
import { CitationDetail } from "./CitationDetail";
import { inertOutside } from "./inertOutside";
import { Evidence } from "./CitationEvidence";
import { CitationIssues } from "./CitationIssues";
import { CitationMap } from "./CitationMap";
import { ROLE_COLORS, SHORT_ROLES } from "./citationStyle";

/** Relations listed per page in the full relation list. */
const RELATION_PAGE_SIZE = 50;

function CitationError({ children }: { children: React.ReactNode }) {
  return (
    <div className="citation-error" role="alert" aria-label="引用探索のエラー">
      <h3>引用探索を表示できません</h3>
      <div>{children}</div>
    </div>
  );
}
function CitationDiagnostics({
  library,
  onOpen,
}: {
  library: CitationReadLibrary;
  onOpen: (id: string) => void;
}) {
  if (!library.documentErrors.length) return null;
  return (
    <section
      className="citation-error"
      role="alert"
      aria-label="引用文書のエラー"
    >
      <h3>引用文書のエラー</h3>
      <p>
        影響を受けない探索は閲覧できます。エラーになった文書は表示・集計・Papers結合に使いません。
      </p>
      <ul>
        {library.documentErrors.map((error, i) => (
          <li key={i}>
            {error.files.map((file) => (
              <div key={file}>
                <code>{file}</code>
              </div>
            ))}
            <p>{error.reason}</p>
          </li>
        ))}
      </ul>
      {library.searchErrors.length > 0 && (
        <>
          <h4>閲覧できない探索 ({library.searchErrors.length})</h4>
          <ul>
            {library.searchErrors.map((search) => (
              <li key={search.id}>
                <button
                  className="related-link"
                  onClick={() => onOpen(search.id)}
                >
                  エラー: {search.id}
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
export function CitationSearchList({
  result,
  onOpen,
}: {
  result: CitationLoadResult;
  onOpen: (id: string) => void;
}) {
  if (!result.ok) return <CitationError>{result.error}</CitationError>;
  const { library } = result;
  return (
    <section className="citation-searches" aria-label="保存済み引用探索">
      <div className="section-caption">
        <h3>引用探索</h3>
        <span>
          閲覧可能 {library.searches.length} 件 · エラー{" "}
          {library.searchErrors.length} 件 · 閲覧専用
        </span>
      </div>
      <CitationDiagnostics library={library} onOpen={onOpen} />
      {!library.searches.length ? (
        <p className="empty-state">
          {library.documentErrors.length
            ? "閲覧可能な探索はありません。文書のエラーを確認してください。"
            : "探索なし — 保存された引用探索はありません。"}
        </p>
      ) : (
        <div className="citation-search-grid">
          {library.searches.map((s) => (
            <button
              key={s.id}
              className="citation-search-card"
              onClick={() => onOpen(s.id)}
            >
              <strong>
                起点: {library.papers.find((p) => p.id === s.root_id)!.title}
              </strong>
              <span>
                {s.roles.map((r) => ROLE_LABELS[r]).join(" / ")} · 深さ{" "}
                {s.max_depth}
              </span>
              <span className={`citation-search-state ${s.status}`}>
                {SEARCH_LABELS[s.status]}
              </span>
              {s.stop_reason && <span>中断理由: {s.stop_reason}</span>}
              <small>
                {s.id} · {s.created_at}
              </small>
              <span>引用マップを開く →</span>
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

function scrollBehavior(): ScrollBehavior {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ? "auto"
    : "smooth";
}

/** Every relation of the role filter, paged; the map may draw only a subset. */
function RelationList({
  relations,
  listRef,
  onSelect,
}: {
  relations: CitationRelation[];
  listRef: RefObject<HTMLDetailsElement>;
  onSelect: (id: string, from: HTMLElement) => void;
}) {
  const [shown, setShown] = useState(RELATION_PAGE_SIZE);
  const rest = relations.length - shown;
  return (
    <details
      className="citation-relations"
      ref={listRef}
      id="citation-relations"
    >
      <summary>
        引用関係の一覧 ({relations.length})
        <small>地図の表示範囲にかかわらず全件</small>
      </summary>
      {relations.slice(0, shown).map((rel) => (
        <article key={rel.id}>
          <button
            onClick={(event) => onSelect(rel.source.id, event.currentTarget)}
          >
            {rel.source.title}
          </button>
          <span> → </span>
          <button
            onClick={(event) =>
              onSelect(rel.target?.id ?? rel.source.id, event.currentTarget)
            }
          >
            {rel.target?.title ?? "未同定"}
          </button>
          <p>
            {rel.roles.length
              ? rel.roles.map((r) => ROLE_LABELS[r]).join(" / ")
              : "役割未確定"}{" "}
            · 参考文献 {rel.references.map((r) => r.ref_id).join(", ")}
          </p>
        </article>
      ))}
      {rest > 0 && (
        <button
          className="citation-more"
          onClick={() => setShown((n) => n + RELATION_PAGE_SIZE)}
        >
          さらに {Math.min(RELATION_PAGE_SIZE, rest)} 件を表示（残り {rest} 件）
        </button>
      )}
    </details>
  );
}

export function CitationExplorer({
  result,
  searchId,
  roleValue,
  selected,
  mode,
  onSearch,
  onRole,
  onSelect,
  onMode,
  onPaper,
}: {
  result: CitationLoadResult;
  searchId: string;
  roleValue: string;
  selected: string;
  mode: string;
  onSearch: (id: string) => void;
  onRole: (role: string) => void;
  onSelect: (id: string) => void;
  onMode: (mode: string) => void;
  onPaper: (id: string) => void;
}) {
  const explorer = useRef<HTMLDivElement>(null);
  const issuesHeading = useRef<HTMLHeadingElement>(null);
  const pendingHeading = useRef<HTMLHeadingElement>(null);
  const relationList = useRef<HTMLDetailsElement>(null);
  const opener = useRef<HTMLElement | null>(null);
  const anchor = useRef<{ el: HTMLElement; top: number } | null>(null);
  const [mapExpanded, setMapExpanded] = useState(false);
  const enlarged = mapExpanded && mode === "map";
  const remember = (el: HTMLElement | null) => {
    anchor.current =
      el && el.isConnected ? { el, top: el.getBoundingClientRect().top } : null;
  };
  // User opens of the current detail (click or Enter); 0 while a loaded link
  // opened it. Each one moves focus into the detail. Closing returns focus and
  // screen position to the last control in the results that opened a paper.
  const [userOpens, setUserOpens] = useState(0);
  // Open a paper from the results. Every open records the control that was
  // pressed (not the focused element: some browsers do not focus a pressed
  // button), and its position when the detail appears, since opening may
  // reflow the results.
  const select = useCallback(
    (id: string, from: HTMLElement) => {
      opener.current = from;
      if (!selected) remember(from);
      setUserOpens((n) => n + 1);
      onSelect(id);
    },
    [selected, onSelect],
  );
  // Move to another paper from inside the detail; the opener stays.
  const navigate = useCallback(
    (id: string) => {
      setUserOpens((n) => n + 1);
      onSelect(id);
    },
    [onSelect],
  );
  const close = useCallback(() => {
    const back = userOpens ? opener.current : null;
    opener.current = null;
    remember(back);
    setUserOpens(0);
    onSelect("");
    // An opener behind the enlarged map (opened before enlarging) cannot
    // take focus; the next Tab then starts inside the map.
    if (back?.isConnected && !back.closest("[inert]"))
      back.focus({ preventScroll: true });
  }, [userOpens, onSelect]);
  const detailOpen = Boolean(selected);
  // A selection cleared elsewhere (history navigation) forgets its opener.
  useEffect(() => {
    if (detailOpen) return;
    opener.current = null;
    setUserOpens(0);
  }, [detailOpen]);
  // The enlarged map is modal: everything behind it leaves the tab order and
  // the accessibility tree, except a paper detail drawn over it. Rerun when
  // the selection, search or role may have added or removed that detail.
  // A layout effect, so that leaving the enlarged map under flushSync makes
  // the page focusable again before the caller moves focus.
  useLayoutEffect(() => {
    if (!enlarged) return;
    const box = explorer.current;
    const frame = box?.querySelector(".citation-map-frame.expanded");
    // An invalid search or role renders an error instead of the map.
    if (!box || !frame) return;
    return inertOutside([
      frame,
      ...box.querySelectorAll(".citation-detail, .citation-detail-backdrop"),
    ]);
  }, [enlarged, selected, searchId, roleValue]);
  useLayoutEffect(() => {
    const mark = anchor.current;
    anchor.current = null;
    if (!mark || !mark.el.isConnected) return;
    const delta = mark.el.getBoundingClientRect().top - mark.top;
    if (Math.abs(delta) < 1) return;
    const box = explorer.current;
    if (
      box &&
      box.scrollHeight > box.clientHeight + 1 &&
      getComputedStyle(box).overflowY !== "visible"
    )
      box.scrollTop += delta;
    else window.scrollBy(0, delta);
  }, [detailOpen]);
  const library = result.ok ? result.library : null;
  const search = library?.searches.find((s) => s.id === searchId);
  const rows = useMemo(
    () => (library && search ? searchReferences(library, search) : []),
    [library, search],
  );
  const role = (
    CITATION_ROLES.includes(roleValue as CitationRole) ? roleValue : ""
  ) as CitationRole | "";
  const relations = useMemo(() => citationRelations(rows, role), [rows, role]);
  const roleCounts = useMemo(() => roleRelationCounts(rows), [rows]);
  const issueKinds = useMemo(
    () =>
      library && search
        ? groupCitationIssues(
            citationIssueRows(library, search),
            search,
            "kind",
          ).map((g) => [g.label, g.rows.length] as const)
        : [],
    [library, search],
  );

  if (!result.ok) return <CitationError>{result.error}</CitationError>;
  if (!library) throw new Error("citation library missing from an ok result");
  if (!searchId)
    return (
      <div className="citation-explorer">
        <CitationSearchList result={result} onOpen={onSearch} />
      </div>
    );
  if (!search) {
    const failed = library.searchErrors.find((s) => s.id === searchId);
    return (
      <div className="citation-explorer">
        <CitationSearchList result={result} onOpen={onSearch} />
        <CitationError>
          {failed
            ? `この探索はエラーのため閲覧できません: ${searchId}`
            : `指定された探索が見つかりません: ${searchId}`}
          {failed && (
            <>
              <p>
                <code>{failed.file}</code>
              </p>
              <ul>
                {failed.errors.map((error, i) => (
                  <li key={i}>
                    {error.files.join(", ")}: {error.reason}
                  </li>
                ))}
              </ul>
            </>
          )}
        </CitationError>
      </div>
    );
  }
  if (roleValue && !CITATION_ROLES.includes(roleValue as CitationRole))
    return <CitationError>不正な役割: {roleValue}</CitationError>;
  if (!["map", "ranking"].includes(mode))
    return <CitationError>不正な引用表示: {mode}</CitationError>;
  const root = library.papers.find((p) => p.id === search.root_id)!;
  const scopeIds = new Set([
    search.root_id,
    ...rows.flatMap((r) => [r.source.id, ...(r.target ? [r.target.id] : [])]),
  ]);
  const paper = library.papers.find(
    (p) => p.id === selected && scopeIds.has(p.id),
  );
  const expanded = new Set(search.generations.flatMap((g) => g.expanded_ids));
  const reached = new Set(search.generations.flatMap((g) => g.paper_ids));
  const waitingPapers = library.papers.filter(
    (p) => reached.has(p.id) && !expanded.has(p.id) && identificationPending(p),
  );
  const maxRoleCount = Math.max(1, ...roleCounts.map((c) => c.relations));
  // Leave the enlarged map now, so the page behind it is laid out and no
  // longer inert when focus moves there.
  const leaveEnlarged = () => flushSync(() => setMapExpanded(false));
  const jump = (heading: RefObject<HTMLHeadingElement>) => {
    leaveEnlarged();
    heading.current?.scrollIntoView({
      behavior: scrollBehavior(),
      block: "start",
    });
    heading.current?.focus({ preventScroll: true });
  };
  const showList = () => {
    leaveEnlarged();
    const list = relationList.current;
    if (!list) return;
    list.open = true;
    list.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
    list.querySelector("summary")?.focus({ preventScroll: true });
  };
  return (
    <div className="citation-explorer" ref={explorer}>
      <CitationDiagnostics library={library} onOpen={onSearch} />
      <div className="citation-controls">
        <label>
          保存済み探索
          <select
            aria-label="保存済み探索"
            value={search.id}
            onChange={(e) => onSearch(e.target.value)}
          >
            {library.searches.map((s) => (
              <option key={s.id} value={s.id}>
                {library.papers.find((p) => p.id === s.root_id)!.title} · {s.id}{" "}
                · {SEARCH_LABELS[s.status]}
              </option>
            ))}
          </select>
        </label>
        <label>
          引用の役割
          <select
            aria-label="引用の役割"
            value={role}
            onChange={(e) => onRole(e.target.value)}
          >
            <option value="">すべての役割</option>
            {CITATION_ROLES.map((r) => (
              <option key={r} value={r}>
                {ROLE_LABELS[r]}
              </option>
            ))}
          </select>
        </label>
        <nav className="citation-modes" aria-label="引用表示切替">
          <button
            aria-pressed={mode === "map"}
            onClick={() => {
              setMapExpanded(false);
              onMode("map");
            }}
          >
            引用マップ
          </button>
          <button
            aria-pressed={mode === "ranking"}
            onClick={() => {
              setMapExpanded(false);
              onMode("ranking");
            }}
          >
            役割別ランキング
          </button>
        </nav>
      </div>
      <header className="citation-header">
        <h2>起点: {root.title}</h2>
        <div className="citation-meta">
          <section
            className={`citation-search-state ${search.status}`}
            aria-label="探索の状態"
          >
            <strong>{SEARCH_LABELS[search.status]}</strong>
            {search.status === "interrupted" && (
              <>
                <p>中断理由: {search.stop_reason}</p>
                <p className="citation-note">
                  展開を完了した引用元の参考文献を表示・集計しています。未展開・照会未完了の文献は集計に含めません。
                </p>
              </>
            )}
          </section>
          <span>閲覧専用</span>
          <span>
            展開条件: {search.roles.map((r) => ROLE_LABELS[r]).join(" / ")}
          </span>
          <span>最大深さ {search.max_depth}</span>
          <span>展開 {expanded.size} 論文</span>
          <span>{search.created_at}</span>
        </div>
      </header>
      <section className="citation-overview" aria-label="探索の概要">
        <div
          className="citation-role-chips"
          role="group"
          aria-label="役割ごとの引用関係"
        >
          {roleCounts.map(({ role: r, relations: count }) => (
            <button
              key={r || "all"}
              aria-pressed={role === r}
              title={r ? ROLE_LABELS[r] : "すべての役割"}
              aria-label={`${r ? ROLE_LABELS[r] : "すべての役割"} ${count} 関係`}
              style={
                {
                  "--role-color": r ? ROLE_COLORS[r] : "#9fb7c2",
                  "--role-share": `${Math.round((count / maxRoleCount) * 100)}%`,
                } as CSSProperties
              }
              onClick={() => onRole(r)}
            >
              <i />
              {r ? SHORT_ROLES[r] : "すべて"}
              <b>{count}</b>
            </button>
          ))}
        </div>
        <div
          className="citation-health"
          role="group"
          aria-label="問題と照会の状態"
        >
          <button
            className={search.issues.length ? "warn" : "ok"}
            onClick={() => jump(issuesHeading)}
          >
            問題箇所 <b>{search.issues.length}</b>
          </button>
          {issueKinds.map(([kind, count]) => (
            <span key={kind} className="citation-kind">
              {kind} <b>{count}</b>
            </span>
          ))}
          <button
            className={waitingPapers.length ? "warn" : "ok"}
            onClick={() => jump(pendingHeading)}
            disabled={!waitingPapers.length}
          >
            照会未完了 <b>{waitingPapers.length}</b> 論文
          </button>
        </div>
        <p className="citation-note">
          表示・集計は展開済み論文の参考文献。件数は引用関係（引用元→引用先）の数で、複数の役割を持つ関係は各役割に数えます。役割の絞り込みは探索の範囲を変えず、問題箇所と照会状態は常に探索全体の件数です。
        </p>
      </section>
      <div
        className={`citation-layout ${paper ? "with-detail" : ""} ${enlarged ? "map-expanded" : ""}`}
      >
        <div className="citation-results">
          {mode === "map" ? (
            <>
              <CitationMap
                key={search.id}
                root={root}
                search={search}
                relations={relations}
                role={role}
                selected={selected}
                detailOpen={Boolean(paper)}
                onSelect={select}
                expanded={enlarged}
                onExpanded={setMapExpanded}
                onShowList={showList}
              />
              {!relations.length && (
                <p className="empty-state">
                  この条件での展開済み引用関係はありません。
                </p>
              )}
              <RelationList
                key={`${search.id}/${role}`}
                relations={relations}
                listRef={relationList}
                onSelect={select}
              />
            </>
          ) : (
            <div className="citation-rankings">
              <p className="citation-note">
                件数 =
                この探索で展開済みの論文のうち、その役割で引用した異なる論文数。同じ引用元の複数行は1件です。件数を選ぶと引用元・判断理由・根拠へ移れます。
              </p>
              {(role ? [role] : CITATION_ROLES).map((r) => {
                const ranks = rankCitations(rows, r);
                return (
                  <section key={r} aria-label={`${ROLE_LABELS[r]}ランキング`}>
                    <h3>
                      <i style={{ background: ROLE_COLORS[r] }} />
                      {ROLE_LABELS[r]}
                      <small>{ranks.length} 論文</small>
                    </h3>
                    <table>
                      <thead>
                        <tr>
                          <th>引用された論文</th>
                          <th>引用元の論文数</th>
                        </tr>
                      </thead>
                      <tbody>
                        {ranks.map((rank) => (
                          <tr key={rank.paper.id}>
                            <td>
                              <button
                                onClick={(event) =>
                                  select(rank.paper.id, event.currentTarget)
                                }
                              >
                                {rank.paper.title}
                              </button>
                            </td>
                            <td>
                              <button
                                className="citation-count"
                                aria-label={`${rank.paper.title} の${ROLE_LABELS[r]} ${rank.count}件の根拠`}
                                onClick={(event) => {
                                  onRole(r);
                                  select(rank.paper.id, event.currentTarget);
                                }}
                              >
                                {rank.count} 件 →
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    {!ranks.length && <p>該当する引用なし。</p>}
                  </section>
                );
              })}
            </div>
          )}
          {waitingPapers.length > 0 && (
            <section className="citation-pending" aria-label="照会未完了の論文">
              <h3 ref={pendingHeading} tabIndex={-1}>
                照会未完了の論文 ({waitingPapers.length})
              </h3>
              <p className="citation-note">
                本文や役割の記録を保持し、同定が完了するまで展開・集計に含めません。役割の絞り込みにかかわらず表示します。
              </p>
              {waitingPapers.map((p) => (
                <article key={p.id}>
                  <button
                    className="related-link"
                    onClick={(event) => select(p.id, event.currentTarget)}
                  >
                    {p.title}
                  </button>
                  <span className="citation-badges">
                    {TEXT_LABELS[p.text_status]} · この探索では未展開
                  </span>
                  {p.references
                    .filter((r) =>
                      ["pending", "unverified"].includes(
                        r.identification_status,
                      ),
                    )
                    .map((r) => (
                      <Evidence key={r.ref_id} reference={r} />
                    ))}
                </article>
              ))}
            </section>
          )}
          <CitationIssues
            key={search.id}
            ref={issuesHeading}
            library={library}
            search={search}
            onSelect={select}
          />
        </div>
        {selected && !paper && (
          <CitationError>
            この探索の範囲に選択論文がありません: {selected}
            <button onClick={() => onSelect("")}>選択を解除</button>
          </CitationError>
        )}
        {paper && (
          <>
            <div
              className="citation-detail-backdrop"
              aria-hidden="true"
              onClick={close}
            />
            <CitationDetail
              paper={paper}
              library={library}
              search={search}
              role={role}
              userOpens={userOpens}
              onSelect={navigate}
              onClose={close}
              onPaper={onPaper}
            />
          </>
        )}
      </div>
    </div>
  );
}
