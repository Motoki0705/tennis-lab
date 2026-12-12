"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { KnowledgeGraph, KnowledgeNode, Paper } from "@/lib/types";
import {
  filterNodes,
  filterPapers,
  PAPER_FILTER_KEYS,
  paperSearchParams,
  readingStatusCounts,
  type Filters,
} from "@/lib/explorer";
import { taskLabel } from "@/lib/filter-labels";
import { taskInfo } from "@/lib/tasks";
import {
  inAppLink,
  parseLocation,
  serializeLocation,
  VIEWS,
  type LibraryLocation,
  type View,
} from "@/lib/url-state";
import dynamic from "next/dynamic";
import { DetailPanel } from "./DetailPanel";
import { CitationExplorer } from "./CitationExplorer";
import { PaperLibrary, usePaperSearch } from "./PaperLibrary";
import { FilterRelaxations, LibraryFilters } from "./LibraryFilters";
import { Icon, type IconName } from "./Icon";
import { Sidebar } from "./Sidebar";
import { TimelineView } from "./TimelineView";
import { SummaryView } from "./SummaryView";
import { CompareView } from "./CompareView";
import { ShortcutHelp } from "./ShortcutHelp";
import { ThemeToggle } from "./ThemeToggle";

// The graph is laid out in the browser only: React Flow measures its nodes
// there anyway, and a server-side layout would be computed twice.
const GraphView = dynamic(() => import("./GraphView").then((m) => m.GraphView), {
  ssr: false,
  loading: () => (
    <div className="graph-container graph-container--message" role="status">
      グラフを読み込んでいます…
    </div>
  ),
});

const VIEW_META: Record<View, { label: string; icon: IconName; description: string }> = {
  timeline: {
    label: "実験一覧",
    icon: "list",
    description: "実験とグループを実験日の新しい順に並べます。行を開くと結果・考察・再現方法を確認できます。",
  },
  graph: {
    label: "知識グラフ",
    icon: "graph",
    description: "前提・グループ・関連のつながりで実験を辿ります。ノードを選ぶと詳細が開きます。",
  },
  papers: {
    label: "Papers",
    icon: "paper",
    description: "読んだ論文を、メモ・研究の要点・論文同士の関係とともに読み返します。",
  },
  citations: {
    label: "引用探索",
    icon: "citation",
    description: "保存した引用探索の地図・役割別ランキング・根拠を確かめます。",
  },
  summary: {
    label: "研究サマリー",
    icon: "summary",
    description: "現在の研究判断と、その根拠になった実験をまとめた文書です。",
  },
  compare: {
    label: "実験比較",
    icon: "compare",
    description: "選んだ実験の条件と指標を並べます。評価条件の異なる値に順位は付けません。",
  },
};

const MAX_COMPARE = 4;
const PAGE_SIZE = 30;

/** Keys typed into a field never act as shortcuts. */
function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return Boolean(target.closest("input, textarea, select, [contenteditable='true']"));
}

export function ResearchExplorer({
  graph,
  initialLocation,
}: {
  graph: KnowledgeGraph;
  /** The location the server rendered, so the first paint already shows the requested view. */
  initialLocation: LibraryLocation;
}) {
  const [location, setLocation] = useState<LibraryLocation>(initialLocation);
  const [searchAttempt, setSearchAttempt] = useState(0);
  const [compare, setCompare] = useState<string[]>([]);
  const [helpOpen, setHelpOpen] = useState(false);
  const historyMode = useRef<"push" | "replace">("replace");
  const { filters, view, page } = location;
  const selected = location.node;
  const paperId = location.paper;

  /**
   * Change what is shown. `push` adds a browser history entry (opening a
   * view, node or paper), so Back returns to the previous screen; `replace`
   * keeps one entry for refinements such as typing a search.
   */
  const navigate = useCallback((patch: Partial<LibraryLocation>, mode: "push" | "replace" = "push") => {
    setLocation((current) => {
      const keys = Object.keys(patch) as (keyof LibraryLocation)[];
      if (keys.every((key) => Object.is(current[key], patch[key]))) return current;
      if (mode === "push") historyMode.current = "push";
      return { ...current, ...patch };
    });
  }, []);

  useEffect(() => {
    const restore = () => {
      historyMode.current = "replace";
      setLocation(parseLocation(window.location.search));
    };
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, []);
  useEffect(() => {
    const next = serializeLocation(location);
    if (next !== window.location.search) {
      if (historyMode.current === "push") history.pushState(null, "", next);
      else history.replaceState(null, "", next);
    }
    historyMode.current = "replace";
  }, [location]);

  const nodesById = useMemo(
    () => new Map([...graph.linkedNodes, ...graph.nodes].map((n) => [n.id, n])),
    [graph],
  );
  const tasks = useMemo(
    () =>
      Array.from(
        new Set([
          ...graph.nodes.map((n) => n.task),
          ...graph.papers.flatMap((p) => Object.keys(p.adoptions)),
        ]),
      ).sort(),
    [graph],
  );
  const visible = useMemo(() => filterNodes(graph.nodes, filters), [graph, filters]);
  const node: KnowledgeNode | null = selected ? nodesById.get(selected) ?? null : null;
  const compared = useMemo(
    () => compare.map((id) => nodesById.get(id)).filter((n): n is KnowledgeNode => Boolean(n)),
    [compare, nodesById],
  );

  const searchParams = view === "papers" ? paperSearchParams(filters) : "";
  const search = usePaperSearch(graph.papers, searchParams, searchAttempt);
  const paper: Paper | undefined =
    search.matches.find((p) => p.id === paperId) ?? graph.papers.find((p) => p.id === paperId);
  const readingStatus = filters.readingStatus || (searchParams ? "all" : "read");
  const paperMatches = useMemo(() => filterPapers(search.matches, filters), [search.matches, filters]);
  const papers = useMemo(
    () => (readingStatus === "all" ? paperMatches : paperMatches.filter((p) => p.readingStatus === readingStatus)),
    [paperMatches, readingStatus],
  );
  const unverifiedCount =
    !papers.length && PAPER_FILTER_KEYS.every((key) => !filters[key])
      ? readingStatusCounts(paperMatches).unverified
      : 0;

  function applyFilters(next: Filters) {
    navigate({ filters: next, page: 0 }, "replace");
  }
  function update(key: keyof Filters, value: string) {
    applyFilters({ ...filters, [key]: value });
  }
  function submitPaperSearch(next: Filters) {
    applyFilters(next);
    setSearchAttempt((attempt) => attempt + 1);
  }
  const openNode = useCallback((id: string) => navigate({ node: id }), [navigate]);
  const closeNode = useCallback(() => navigate({ node: null }, "replace"), [navigate]);
  const openPaper = useCallback(
    (id: string) => navigate({ paper: id, view: "papers", node: null }, id ? "push" : "replace"),
    [navigate],
  );
  function openCitationSearch(id: string) {
    navigate({
      citationSearch: id,
      citationRole: "",
      citationPaper: "",
      citationView: "map",
      node: null,
      view: "citations",
    });
  }
  const switchView = useCallback(
    (next: View) => navigate({ view: next, node: null }),
    [navigate],
  );
  function selectTask(task: string) {
    navigate({
      filters: { ...filters, task },
      page: 0,
      // Summary, citations and comparison are not narrowed by task.
      view: ["summary", "citations", "compare"].includes(view) ? "timeline" : view,
    });
  }
  function toggleCompare(id: string, on: boolean) {
    setCompare((ids) => (on ? (ids.includes(id) || ids.length >= MAX_COMPARE ? ids : [...ids, id]) : ids.filter((x) => x !== id)));
  }

  // Neighbours for previous/next in the detail panel follow the current list order.
  const order = useMemo(
    () => (view === "timeline" || view === "graph" ? visible : view === "compare" ? compared : []),
    [view, visible, compared],
  );
  const position = node ? order.findIndex((n) => n.id === node.id) : -1;
  const stepNode = useCallback(
    (delta: number) => {
      if (position < 0) return;
      const next = order[position + delta];
      if (!next) return;
      // Stepping past the page edge turns the experiment list's page with it.
      navigate(
        view === "timeline" ? { node: next.id, page: Math.floor((position + delta) / PAGE_SIZE) } : { node: next.id },
        "replace",
      );
    },
    [order, position, navigate, view],
  );
  const listOrder = useMemo(() => (view === "papers" ? papers : []), [view, papers]);
  const paperPosition = paper ? listOrder.findIndex((p) => p.id === paper.id) : -1;

  // Keyboard shortcuts (see ShortcutHelp).
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
      if (isTyping(event.target)) return;
      if (document.querySelector("dialog[open], .citation-detail")) {
        if (event.key !== "?") return;
      }
      if (event.key === "?") {
        event.preventDefault();
        setHelpOpen((open) => !open);
        return;
      }
      if (event.key === "/") {
        const input = document.querySelector<HTMLInputElement>(".library-filters input.search-input");
        if (input) {
          event.preventDefault();
          input.focus();
          input.select();
        }
        return;
      }
      const index = Number(event.key) - 1;
      if (Number.isInteger(index) && index >= 0 && index < VIEWS.length) {
        event.preventDefault();
        switchView(VIEWS[index]);
        return;
      }
      if (event.key === "j" || event.key === "k") {
        const delta = event.key === "j" ? 1 : -1;
        if (node) {
          event.preventDefault();
          stepNode(delta);
        } else if (view === "papers" && listOrder.length) {
          event.preventDefault();
          const next = listOrder[paperPosition < 0 ? 0 : paperPosition + delta];
          if (next) navigate({ paper: next.id }, "replace");
        } else if ((view === "timeline" || view === "graph") && visible.length) {
          event.preventDefault();
          openNode(visible[Math.min(page * PAGE_SIZE, visible.length - 1)].id);
        }
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [node, view, visible, page, listOrder, paperPosition, stepNode, switchView, openNode, navigate]);

  // Links inside rendered Markdown (summary, findings, notes) open in place.
  function onDocumentClick(event: React.MouseEvent) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
      return;
    const anchor = (event.target as HTMLElement).closest("a");
    if (!anchor || anchor.target === "_blank" || !anchor.closest(".prose")) return;
    const target = inAppLink(anchor.getAttribute("href") ?? "", window.location.origin);
    if (!target) return;
    event.preventDefault();
    if (target.node) openNode(target.node);
    else if (target.paper) openPaper(target.paper);
  }

  useEffect(() => {
    const where = filters.task ? ` · ${taskLabel(filters.task)}` : "";
    const subject =
      node?.title ?? (view === "papers" && paper ? paper.title : VIEW_META[view].label);
    document.title = `${subject}${node || paper ? "" : where} — 研究ライブラリ`;
  }, [view, node, paper, filters.task]);

  const runs = graph.nodes.filter((n) => n.type === "run").length;
  const groups = graph.nodes.length - runs;
  const read = graph.papers.filter((p) => p.readingStatus === "read").length;
  const activeTask = filters.task ? taskInfo(graph.tasks, filters.task) : undefined;
  const scoped = filters.task ? graph.nodes.filter((n) => n.task === filters.task) : graph.nodes;
  const scopedRuns = scoped.filter((n) => n.type === "run").length;
  const scopedPapers = filters.task
    ? graph.papers.filter((p) => Object.hasOwn(p.adoptions, filters.task)).length
    : graph.papers.length;
  const meta = VIEW_META[view];
  const filtered = !["summary", "compare", "citations"].includes(view);

  return (
    <div className="research-shell" onClick={onDocumentClick}>
      <a className="skip-link" href="#main-content">
        本文へ移動
      </a>
      <Sidebar
        graph={graph}
        tasks={tasks}
        activeTask={filters.task}
        countPapers={view === "papers"}
        onTask={selectTask}
        onHelp={() => setHelpOpen(true)}
      />
      <main className="workspace" id="main-content">
        <header className="workspace-header">
          <div className="workspace-title">
            <p className="crumbs">
              <span>研究ライブラリ</span>
              <Icon name="chevronRight" size={12} />
              <span>{filters.task ? taskLabel(filters.task) : "すべてのタスク"}</span>
            </p>
            <h1>
              {filters.task ? taskLabel(filters.task) : meta.label}
              {activeTask?.status === "retired" && (
                <span className="badge badge--retired" title={activeTask.note}>
                  廃止{activeTask.since ? `（${activeTask.since}〜）` : ""}
                </span>
              )}
            </h1>
            {activeTask?.status === "retired" && activeTask.successor && (
              <p className="task-successor">
                後継:{" "}
                <button type="button" className="text-link" onClick={() => selectTask(activeTask.successor!)}>
                  {taskLabel(activeTask.successor)}
                </button>
              </p>
            )}
          </div>
          <dl className="header-stats">
            <div>
              <dt>記録</dt>
              <dd>
                <strong>{scoped.length.toLocaleString("ja-JP")}</strong>
                <span>
                  実験 {scopedRuns.toLocaleString("ja-JP")}・グループ {(scoped.length - scopedRuns).toLocaleString("ja-JP")}
                </span>
              </dd>
            </div>
            <div>
              <dt>{filters.task ? "採録論文" : "論文"}</dt>
              <dd>
                <strong>{scopedPapers.toLocaleString("ja-JP")}</strong>
                {!filters.task && <span>読了 {read.toLocaleString("ja-JP")}</span>}
              </dd>
            </div>
          </dl>
          <div className="header-tools">
            <ThemeToggle />
            <button
              type="button"
              className="btn btn--ghost btn--icon"
              aria-label="キーボードショートカット"
              title="キーボードショートカット (?)"
              onClick={() => setHelpOpen(true)}
            >
              <Icon name="keyboard" />
            </button>
          </div>
        </header>
        <nav className="view-tabs" aria-label="表示切替">
          {VIEWS.map((key, index) => {
            const tab = VIEW_META[key];
            const count =
              key === "timeline"
                ? visible.length
                : key === "papers"
                  ? graph.papers.length
                  : key === "citations" && graph.citations.ok
                    ? graph.citations.library.searches.length
                    : null;
            return (
              <button
                key={key}
                type="button"
                className={view === key ? "active" : ""}
                aria-current={view === key ? "page" : undefined}
                title={`${tab.label} (${index + 1})`}
                onClick={() => switchView(key)}
              >
                <Icon name={tab.icon} />
                {tab.label}
                {key === "compare" && compare.length > 0 && (
                  <>
                    {/* One text run, so the name reads "実験比較 (2)". */}
                    <span className="visually-hidden">{` (${compare.length})`}</span>
                    <span className="tab-count tab-count--strong" aria-hidden="true">
                      {compare.length}
                    </span>
                  </>
                )}
                {count !== null && (
                  <span className="tab-count" aria-hidden="true">
                    {count.toLocaleString("ja-JP")}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
        <p className="view-description">{meta.description}</p>
        {filtered && (
          <LibraryFilters
            nodes={graph.nodes}
            papers={graph.papers}
            tasks={tasks}
            filters={filters}
            paperSearch={
              view === "papers"
                ? {
                    matches: paperMatches,
                    readingStatus,
                    pending: search.pending,
                    error: search.error,
                    onSubmit: submitPaperSearch,
                  }
                : undefined
            }
            result={
              view === "papers"
                ? { count: papers.length, total: graph.papers.length, unit: "論文" }
                : { count: visible.length, total: graph.nodes.length, unit: "件" }
            }
            onChange={applyFilters}
          />
        )}
        <div className={`content-area content-area--${view}`}>
          {view === "timeline" && (
            <TimelineView
              graph={graph}
              nodes={visible}
              filters={filters}
              page={page}
              pageSize={PAGE_SIZE}
              selected={selected}
              compare={compare}
              maxCompare={MAX_COMPARE}
              onPage={(next) => navigate({ page: next })}
              onOpen={openNode}
              onCompare={toggleCompare}
              onFilters={applyFilters}
            />
          )}
          {view === "graph" &&
            (visible.length ? (
              <GraphView nodes={visible} selected={selected} onSelect={openNode} />
            ) : (
              <div className="empty-state">
                該当するノードがありません。
                <FilterRelaxations nodes={graph.nodes} papers={graph.papers} filters={filters} onChange={applyFilters} />
              </div>
            ))}
          {view === "summary" && <SummaryView html={graph.summaryHtml} toc={graph.summaryToc} />}
          {view === "papers" && (
            <PaperLibrary
              graph={graph}
              papers={papers}
              paper={paper}
              searching={Boolean(filters.paperQuery.trim())}
              query={filters.paperQuery}
              pending={search.pending}
              failed={search.error !== null}
              unverifiedSuggestion={
                unverifiedCount
                  ? { count: unverifiedCount, onShow: () => update("readingStatus", "unverified") }
                  : undefined
              }
              onPaper={openPaper}
              onNode={openNode}
              onCitationSearch={openCitationSearch}
            />
          )}
          {view === "citations" && (
            <CitationExplorer
              result={graph.citations}
              searchId={location.citationSearch}
              roleValue={location.citationRole}
              selected={location.citationPaper}
              mode={location.citationView}
              onSearch={openCitationSearch}
              onRole={(citationRole) => navigate({ citationRole }, "replace")}
              onSelect={(citationPaper) => navigate({ citationPaper }, "replace")}
              onMode={(citationView) => navigate({ citationView }, "replace")}
              onPaper={openPaper}
            />
          )}
          {view === "compare" && (
            <CompareView
              nodes={compared}
              onOpen={openNode}
              onRemove={(id) => toggleCompare(id, false)}
              onClear={() => setCompare([])}
              onBrowse={() => switchView("timeline")}
            />
          )}
          {selected && !node && (
            <div className="empty-state empty-state--floating" role="status">
              <p>参照されたノード「{selected}」が見つかりません。</p>
              <button type="button" className="btn" onClick={closeNode}>
                閉じる
              </button>
            </div>
          )}
          <DetailPanel
            node={node}
            graph={graph}
            nodesById={nodesById}
            position={position >= 0 ? { index: position, total: order.length } : null}
            onClose={closeNode}
            onStep={stepNode}
            onNavigate={openNode}
            onPaper={openPaper}
            onTask={selectTask}
          />
        </div>
      </main>
      <ShortcutHelp open={helpOpen} onClose={() => setHelpOpen(false)} />
    </div>
  );
}
