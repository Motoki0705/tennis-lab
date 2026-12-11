"use client";
import {
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
} from "react";
import {
  facetCounts,
  FILTER_KEYS,
  filterNodes,
  PAPER_FILTER_KEYS,
  READING_STATUS_ORDER,
  readingStatusCounts,
  relaxedCounts,
  type AnyFilterKey,
  type FacetKey,
  type FilterKey,
  type Filters,
} from "@/lib/explorer";
import {
  compareIssueNumbers,
  FILTER_LABELS,
  NOTE_WRITER_LABELS,
  orderStatuses,
  readingStatusLabel,
  statusLabel,
  taskLabel,
} from "@/lib/filter-labels";
import {
  linkedCondition,
  selectedTagState,
  tagCandidates,
  type TagCandidate,
} from "@/lib/tag-facets";
import type { KnowledgeNode, Paper } from "@/lib/types";
import { TagPicker, type LinkedRoute, type TagMode } from "./TagPicker";

const DETAIL_KEYS: readonly FilterKey[] = ["provider", "issue", "paper", "tag"];

function valueLabel(key: AnyFilterKey, value: string, papers: Paper[]): string {
  switch (key) {
    case "task":
      return taskLabel(value);
    case "status":
      return statusLabel(value);
    case "readingStatus":
      return readingStatusLabel(value);
    case "paperWriter":
      return NOTE_WRITER_LABELS.get(value) ?? value;
    case "issue":
      return `#${value}`;
    case "paper":
      return papers.find((p) => p.id === value)?.title ?? value;
    case "query":
    case "paperQuery":
      return `“${value}”`;
    default:
      return value;
  }
}

function SearchIcon() {
  return (
    <svg viewBox="0 0 16 16" aria-hidden className="filter-icon">
      <circle cx="7" cy="7" r="4.5" />
      <path d="m10.5 10.5 3 3" />
    </svg>
  );
}

function ActiveFilters({
  keys,
  filters,
  papers,
  tagState,
  result,
  searchRef,
  emptyLabel,
  onChange,
}: {
  keys: AnyFilterKey[];
  filters: Filters;
  papers: Paper[];
  tagState: ReturnType<typeof selectedTagState>;
  result: { count: number; total: number; unit: string };
  searchRef: RefObject<HTMLInputElement>;
  emptyLabel: string;
  onChange: (next: Filters) => void;
}) {
  const chipRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const pendingFocus = useRef<number | null>(null);
  const signature = keys.join(",");
  const remaining = keys.length;
  useEffect(() => {
    // Keep keyboard focus in the bar after a removed chip disappears.
    const index = pendingFocus.current;
    if (index === null) return;
    pendingFocus.current = null;
    const target = remaining
      ? chipRefs.current[Math.min(index, remaining - 1)]
      : searchRef.current;
    target?.focus();
  }, [signature, remaining, searchRef]);
  const warning = (key: AnyFilterKey) =>
    key !== "tag"
      ? null
      : tagState === "unknown"
        ? { badge: "未登録", text: "ライブラリのどのノードにもないタグです" }
        : tagState === "empty"
          ? { badge: "0件", text: "ほかの条件と組み合わせると0件です" }
          : null;
  const share = result.total ? (result.count / result.total) * 100 : 0;
  return (
    <div className="active-filters" role="group" aria-label="適用中の条件">
      <span className="active-filters__label">適用中の条件</span>
      <ul className="active-filters__chips">
        {keys.length === 0 && (
          <li className="active-filters__none">{emptyLabel}</li>
        )}
        {keys.map((key, index) => {
          const label = FILTER_LABELS[key];
          const value = valueLabel(key, filters[key], papers);
          const warn = warning(key);
          return (
            <li key={key}>
              <button
                type="button"
                ref={(el) => {
                  chipRefs.current[index] = el;
                }}
                className="condition-chip"
                data-state={warn ? "warn" : "ok"}
                title={warn ? `${value}: ${warn.text}` : value}
                aria-label={`${label}「${value}」の条件を解除${warn ? `（${warn.text}）` : ""}`}
                onClick={() => {
                  pendingFocus.current = index;
                  onChange({ ...filters, [key]: "" });
                }}
              >
                <span className="condition-chip__key">{label}</span>
                <span className="condition-chip__value">{value}</span>
                {warn && (
                  <span className="condition-chip__warn">{warn.badge}</span>
                )}
                <span className="condition-chip__x" aria-hidden>
                  ×
                </span>
              </button>
            </li>
          );
        })}
      </ul>
      <div className="active-filters__result" aria-live="polite">
        <span className="result-meter" aria-hidden>
          <span style={{ width: `${share}%` }} />
        </span>
        <span>
          <strong>{result.count}</strong> / {result.total} {result.unit}
        </span>
      </div>
      <button
        type="button"
        className="clear-all"
        disabled={!keys.length}
        onClick={() => {
          onChange({
            ...filters,
            ...Object.fromEntries(keys.map((key) => [key, ""])),
          });
          searchRef.current?.focus();
        }}
      >
        条件をすべて解除
      </button>
      <TagWarning state={tagState} tag={filters.tag} />
    </div>
  );
}

function TagWarning({
  state,
  tag,
}: {
  state: ReturnType<typeof selectedTagState>;
  tag: string;
}) {
  if (state !== "empty" && state !== "unknown") return null;
  return (
    <p className="active-filters__warning" role="status">
      {state === "unknown"
        ? `タグ「${tag}」はライブラリのどのノードにも付いていません。`
        : `タグ「${tag}」は、ほかの条件と組み合わせると0件です。`}
      チップを押すとタグの条件だけを解除できます。
    </p>
  );
}

function FacetSelect({
  name,
  hint,
  value,
  baseCount,
  options,
  onChange,
}: {
  name: string;
  hint: string;
  value: string;
  baseCount: number;
  options: { value: string; label: string; count: number }[];
  onChange: (value: string) => void;
}) {
  const id = useId();
  return (
    <div className="facet-field">
      <label htmlFor={id}>
        {name}
        <small>{hint}</small>
      </label>
      <select
        id={id}
        aria-label={name}
        value={value}
        data-active={value !== ""}
        onChange={(e) => onChange(e.target.value)}
      >
        <option value="">すべて（{baseCount}件）</option>
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}（{o.count}件）
          </option>
        ))}
      </select>
    </div>
  );
}

/** Facet options with counts; the selected value stays listed even at 0. */
function facetOptions(
  nodes: KnowledgeNode[],
  filters: Filters,
  key: FacetKey,
  label: (value: string) => string,
  compare?: (a: string, b: string) => number,
) {
  const counts = facetCounts(nodes, filters, key);
  if (filters[key] && !counts.some((c) => c.value === filters[key]))
    counts.push({ value: filters[key], count: 0 });
  if (compare) counts.sort((a, b) => compare(a.value, b.value));
  return {
    baseCount: filterNodes(nodes, { ...filters, [key]: "" }).length,
    options: counts.map((c) => ({ ...c, label: label(c.value) })),
  };
}

function FilterDetail({
  nodes,
  papers,
  tasks,
  filters,
  tagMode,
  onTagMode,
  onChange,
}: {
  nodes: KnowledgeNode[];
  papers: Paper[];
  tasks: string[];
  filters: Filters;
  tagMode: TagMode;
  onTagMode: (mode: TagMode) => void;
  onChange: (next: Filters) => void;
}) {
  const taskNames = useMemo(() => new Set(tasks), [tasks]);
  const libraryTags = useMemo(
    () => Array.from(new Set(nodes.flatMap((n) => n.tags))),
    [nodes],
  );
  const linkedTargets = useMemo(
    () => ({
      tasks: new Set(nodes.map((n) => n.task)),
      issues: new Set(
        nodes.flatMap((n) =>
          [n.issue]
            .flat()
            .filter((x) => x != null)
            .map(String),
        ),
      ),
    }),
    [nodes],
  );
  const candidates = useMemo(
    () => tagCandidates(nodes, filters, taskNames),
    [nodes, filters, taskNames],
  );
  const tagBase = useMemo(
    () => filterNodes(nodes, { ...filters, tag: "" }).length,
    [nodes, filters],
  );
  const provider = facetOptions(nodes, filters, "provider", (v) => v);
  const issue = facetOptions(
    nodes,
    filters,
    "issue",
    (v) => `#${v}`,
    compareIssueNumbers,
  );
  const paper = facetOptions(
    nodes,
    filters,
    "paper",
    (v) => papers.find((p) => p.id === v)?.title ?? `${v}（Papers未登録）`,
  );
  function routeFor(candidate: TagCandidate): LinkedRoute | null {
    const next = linkedCondition(filters, candidate, linkedTargets);
    if (!next) return null;
    return {
      label:
        candidate.kind.kind === "task"
          ? `タスク ${taskLabel(candidate.kind.task)}`
          : `Issue #${next.issue}`,
      count: filterNodes(nodes, next).length,
      active: FILTER_KEYS.every((key) => next[key] === filters[key]),
      apply: () => onChange(next),
    };
  }
  return (
    <>
      <div className="filter-detail__fields">
        <FacetSelect
          name={FILTER_LABELS.provider}
          hint="ノードを記録したエージェント"
          value={filters.provider}
          {...provider}
          onChange={(value) => onChange({ ...filters, provider: value })}
        />
        <FacetSelect
          name={FILTER_LABELS.issue}
          hint="記録に紐づくGitHub Issue（新しい順）"
          value={filters.issue}
          {...issue}
          onChange={(value) => onChange({ ...filters, issue: value })}
        />
        <FacetSelect
          name={FILTER_LABELS.paper}
          hint="Papersの論文を参照する記録"
          value={filters.paper}
          {...paper}
          onChange={(value) => onChange({ ...filters, paper: value })}
        />
      </div>
      <TagPicker
        candidates={candidates}
        libraryTags={libraryTags}
        baseCount={tagBase}
        selected={filters.tag}
        mode={tagMode}
        onMode={onTagMode}
        onSelect={(tag) => onChange({ ...filters, tag })}
        routeFor={routeFor}
      />
    </>
  );
}

function PaperSearchForm({
  filters,
  searchRef,
  onSubmit,
}: {
  filters: Filters;
  searchRef: RefObject<HTMLInputElement>;
  onSubmit: (next: Filters) => void;
}) {
  const { paperQuery, readFrom, readTo, paperRelated } = filters;
  const [draft, setDraft] = useState({ paperQuery, readFrom, readTo, paperRelated });
  useEffect(() => {
    setDraft({ paperQuery, readFrom, readTo, paperRelated });
  }, [paperQuery, readFrom, readTo, paperRelated]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onSubmit({
      ...filters,
      ...draft,
      paperQuery: draft.paperQuery.trim(),
      paperRelated: draft.paperRelated.trim(),
    });
  }

  return (
    <form className="paper-search-form" aria-label="論文検索" onSubmit={submit}>
      <div className="filter-primary">
        <label className="filter-search">
          <SearchIcon />
          <input
            ref={searchRef}
            className="search-input"
            aria-label="検索"
            placeholder="論文の内容・題名・著者名・メモで検索…"
            value={draft.paperQuery}
            onChange={(e) => setDraft({ ...draft, paperQuery: e.target.value })}
          />
        </label>
        <button className="detail-toggle" type="submit">検索</button>
      </div>
      <details>
        <summary>読書日・関係で探す</summary>
        <div className="paper-search-extra">
          <label>
            {FILTER_LABELS.readFrom}
            <input type="date" value={draft.readFrom} onChange={(e) => setDraft({ ...draft, readFrom: e.target.value })} />
          </label>
          <label>
            {FILTER_LABELS.readTo}
            <input type="date" value={draft.readTo} onChange={(e) => setDraft({ ...draft, readTo: e.target.value })} />
          </label>
          <label>
            {FILTER_LABELS.paperRelated}
            <input
              placeholder="code:パス、node:ID、issue:番号、pr:番号"
              value={draft.paperRelated}
              onChange={(e) => setDraft({ ...draft, paperRelated: e.target.value })}
            />
          </label>
          <button className="detail-toggle" type="submit">条件で検索</button>
        </div>
      </details>
    </form>
  );
}

function PaperFilterControls({
  matches,
  papers,
  filters,
  readingStatus,
  onChange,
}: {
  matches: readonly Paper[];
  papers: Paper[];
  filters: Filters;
  readingStatus: string;
  onChange: (next: Filters) => void;
}) {
  const counts = readingStatusCounts(matches);
  const tasks = Array.from(new Set(papers.flatMap((p) => Object.keys(p.adoptions)))).sort();
  if (filters.task && !tasks.includes(filters.task)) tasks.push(filters.task);
  return (
    <div className="filter-primary paper-filter-controls">
      <div className="status-segment" role="group" aria-label={FILTER_LABELS.readingStatus}>
        {(["all", ...READING_STATUS_ORDER] as const).map((state) => {
          const count = state === "all" ? matches.length : counts[state];
          const label = readingStatusLabel(state);
          return (
            <button
              key={state}
              type="button"
              aria-pressed={readingStatus === state}
              aria-label={state === "all" ? `すべての読書状態（${count}件）` : `読書状態 ${label}（${count}件）`}
              onClick={() => onChange({ ...filters, readingStatus: state })}
            >
              {state !== "all" && <i aria-hidden className={`reading-status-dot ${state}`} />}
              {label}<span>{count}</span>
            </button>
          );
        })}
      </div>
      <label>
        採録タスク
        <select value={filters.task} onChange={(e) => onChange({ ...filters, task: e.target.value })}>
          <option value="">すべて</option>
          {tasks.map((task) => <option key={task} value={task}>{taskLabel(task)}</option>)}
        </select>
      </label>
      <label>
        {FILTER_LABELS.paperWriter}
        <select value={filters.paperWriter} onChange={(e) => onChange({ ...filters, paperWriter: e.target.value })}>
          <option value="">すべて</option>
          {Array.from(NOTE_WRITER_LABELS, ([writer, label]) => <option key={writer} value={writer}>{label}</option>)}
        </select>
      </label>
    </div>
  );
}

export function LibraryFilters({
  nodes,
  papers,
  tasks,
  filters,
  paperSearch,
  result,
  onChange,
}: {
  nodes: KnowledgeNode[];
  papers: Paper[];
  tasks: string[];
  filters: Filters;
  paperSearch?: {
    matches: readonly Paper[];
    readingStatus: string;
    pending: boolean;
    error: string | null;
    onSubmit: (next: Filters) => void;
  };
  result: { count: number; total: number; unit: string };
  onChange: (next: Filters) => void;
}) {
  const panelId = useId();
  const [open, setOpen] = useState(false);
  const [tagMode, setTagMode] = useState<TagMode>("group");
  const searchRef = useRef<HTMLInputElement>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const experiments = !paperSearch;
  const keys = (experiments ? FILTER_KEYS : PAPER_FILTER_KEYS).filter((key) => filters[key] !== "");
  const detailCount = keys.filter((key) =>
    (DETAIL_KEYS as readonly AnyFilterKey[]).includes(key),
  ).length;
  const tagState = experiments
    ? selectedTagState(nodes, filters.tag, result.count)
    : "none";
  const statuses = useMemo(
    () => orderStatuses(nodes.flatMap((n) => (n.status ? [n.status] : []))),
    [nodes],
  );
  const statusCounts = experiments
    ? new Map(
        facetCounts(nodes, filters, "status").map((c) => [c.value, c.count]),
      )
    : new Map<string, number>();
  const statusBase = experiments
    ? filterNodes(nodes, { ...filters, status: "" }).length
    : 0;
  const statusOptions =
    filters.status && !statuses.includes(filters.status)
      ? [...statuses, filters.status]
      : statuses;

  function closePanel(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key !== "Escape") return;
    // Keep Escape from also closing an open experiment detail panel.
    e.stopPropagation();
    setOpen(false);
    toggleRef.current?.focus();
  }

  return (
    <section className="search-toolbar library-filters" aria-label="絞り込み">
      {paperSearch ? (
        <>
          <PaperSearchForm filters={filters} searchRef={searchRef} onSubmit={paperSearch.onSubmit} />
          <PaperFilterControls
            matches={paperSearch.matches}
            papers={papers}
            filters={filters}
            readingStatus={paperSearch.readingStatus}
            onChange={onChange}
          />
        </>
      ) : (
        <div className="filter-primary">
          <label className="filter-search">
            <SearchIcon />
            <input
              ref={searchRef}
              className="search-input"
              aria-label="検索"
              placeholder="実験名・ID・考察・設定を検索…"
              value={filters.query}
              onChange={(e) => onChange({ ...filters, query: e.target.value })}
            />
          </label>
          <div
            className="status-segment"
            role="group"
            aria-label={FILTER_LABELS.status}
          >
            <button
              type="button"
              aria-pressed={!filters.status}
              aria-label={`すべての状態（${statusBase}件）`}
              onClick={() => onChange({ ...filters, status: "" })}
            >
              すべて<span>{statusBase}</span>
            </button>
            {statusOptions.map((status) => {
              const count = statusCounts.get(status) ?? 0;
              const pressed = filters.status === status;
              return (
                <button
                  type="button"
                  key={status}
                  data-status={status}
                  aria-pressed={pressed}
                  aria-label={`状態 ${statusLabel(status)}（${count}件）`}
                  title={status}
                  disabled={!count && !pressed}
                  onClick={() => onChange({ ...filters, status })}
                >
                  <i aria-hidden className={`status-dot ${status}`} />
                  {statusLabel(status)}
                  <span>{count}</span>
                </button>
              );
            })}
          </div>
          <select
            className="order-select"
            aria-label="並び順"
            value={filters.order}
            onChange={(e) => onChange({ ...filters, order: e.target.value })}
          >
            <option value="newest">新しい順</option>
            <option value="oldest">古い順</option>
          </select>
          <button
            ref={toggleRef}
            type="button"
            className="detail-toggle"
            aria-expanded={open}
            aria-controls={panelId}
            onClick={() => setOpen((value) => !value)}
          >
            <svg viewBox="0 0 16 16" aria-hidden className="filter-icon">
              <path d="M2 4h7M12 4h2M2 12h3M8 12h6" />
              <circle cx="10.5" cy="4" r="1.6" />
              <circle cx="6.5" cy="12" r="1.6" />
            </svg>
            詳細条件
            {detailCount > 0 && (
              <span className="detail-toggle__count">{detailCount}</span>
            )}
            <span className="detail-toggle__chevron" aria-hidden />
          </button>
        </div>
      )}
      <ActiveFilters
        keys={keys}
        filters={filters}
        papers={papers}
        tagState={tagState}
        result={result}
        searchRef={searchRef}
        emptyLabel={experiments ? "なし（すべてを表示）" : "なし"}
        onChange={onChange}
      />
      {paperSearch?.pending && <p className="paper-search-message" role="status">検索中…</p>}
      {paperSearch?.error && (
        <p className="paper-search-message paper-search-error" role="alert">
          論文検索に失敗しました。{paperSearch.error}
        </p>
      )}
      {experiments && open && (
        <div
          id={panelId}
          className="filter-detail"
          role="region"
          aria-label="詳細条件"
          onKeyDown={closePanel}
        >
          <FilterDetail
            nodes={nodes}
            papers={papers}
            tasks={tasks}
            filters={filters}
            tagMode={tagMode}
            onTagMode={setTagMode}
            onChange={onChange}
          />
        </div>
      )}
    </section>
  );
}

/** Zero-result guidance: how many nodes return when one condition is dropped. */
export function FilterRelaxations({
  nodes,
  papers,
  filters,
  onChange,
}: {
  nodes: KnowledgeNode[];
  papers: Paper[];
  filters: Filters;
  onChange: (next: Filters) => void;
}) {
  const options = relaxedCounts(nodes, filters).filter((o) => o.count > 0);
  if (!options.length) return null;
  return (
    <div className="relaxations">
      <p>条件を1つ外すと見つかります</p>
      <ul>
        {options.map(({ key, count }) => (
          <li key={key}>
            <button
              type="button"
              onClick={() => onChange({ ...filters, [key]: "" })}
            >
              {FILTER_LABELS[key]}「{valueLabel(key, filters[key], papers)}
              」を外す
              <b>{count}件</b>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
