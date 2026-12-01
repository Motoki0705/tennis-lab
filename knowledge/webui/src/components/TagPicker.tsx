"use client";
import { useId, useState, type CSSProperties, type KeyboardEvent } from "react";
import {
  groupTagCandidates,
  isLinkedTag,
  TAG_INITIAL_LIMIT,
  tagMatches,
  visibleTagCandidates,
  type TagCandidate,
} from "@/lib/tag-facets";
import { TAG_GROUPS } from "@/lib/tag-groups";

export type TagMode = "group" | "count";

/** The dedicated task/Issue condition offered next to a linked tag. */
export interface LinkedRoute {
  label: string;
  count: number;
  /** The route is already the applied condition. */
  active: boolean;
  apply: () => void;
}

const kindOf = (c: TagCandidate) =>
  c.kind.kind === "group" ? c.kind.group : c.kind.kind;

const CHIP_KEYS = [
  "ArrowRight",
  "ArrowDown",
  "ArrowLeft",
  "ArrowUp",
  "Home",
  "End",
];
/** Arrow keys move between chips; Tab still visits each chip in order. */
function moveBetweenChips(e: KeyboardEvent<HTMLElement>) {
  const target = e.target as HTMLElement;
  if (!CHIP_KEYS.includes(e.key) || !target.matches(".tag-chip")) return;
  const chips = Array.from(
    e.currentTarget.querySelectorAll<HTMLButtonElement>(".tag-chip"),
  );
  const index = chips.indexOf(target as HTMLButtonElement);
  const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
  const next =
    e.key === "Home" ? 0 : e.key === "End" ? chips.length - 1 : index + step;
  chips[Math.max(0, Math.min(chips.length - 1, next))]?.focus();
  e.preventDefault();
}

function TagChip({
  candidate,
  selected,
  baseCount,
  dot,
  onSelect,
}: {
  candidate: TagCandidate;
  selected: string;
  baseCount: number;
  dot: boolean;
  onSelect: (tag: string) => void;
}) {
  const pressed = candidate.tag === selected;
  const share = baseCount ? (candidate.count / baseCount) * 100 : 0;
  return (
    <button
      type="button"
      className="tag-chip"
      data-kind={kindOf(candidate)}
      aria-pressed={pressed}
      aria-label={`タグ ${candidate.tag}（${candidate.count}件）`}
      title={`${candidate.tag}: 現在の条件で${candidate.count}件のノードに付いています`}
      style={
        { "--share": `${Math.max(share, 3).toFixed(1)}%` } as CSSProperties
      }
      onClick={() => onSelect(pressed ? "" : candidate.tag)}
    >
      {dot && <span className="tag-chip__dot" aria-hidden />}
      <span className="tag-chip__name">{candidate.tag}</span>
      <span className="tag-chip__count" aria-hidden>
        {candidate.count}
      </span>
    </button>
  );
}

function MoreButton({
  hidden,
  expanded,
  total,
  onToggle,
}: {
  hidden: number;
  expanded: boolean;
  total: number;
  onToggle: () => void;
}) {
  if (!expanded && !hidden) return null;
  return (
    <button
      type="button"
      className="tag-more"
      aria-expanded={expanded}
      onClick={onToggle}
    >
      {expanded
        ? `上位${TAG_INITIAL_LIMIT}件に戻す`
        : `すべて表示（残り${hidden}種類 / 全${total}種類）`}
    </button>
  );
}

export function TagPicker({
  candidates,
  libraryTags,
  baseCount,
  selected,
  mode,
  onMode,
  onSelect,
  routeFor,
}: {
  /** Candidates for the current conditions, already in count order. */
  candidates: TagCandidate[];
  /** Every distinct tag in the library, for "outside the conditions" hints. */
  libraryTags: string[];
  /** Nodes matching every condition except the tag. */
  baseCount: number;
  selected: string;
  mode: TagMode;
  onMode: (mode: TagMode) => void;
  onSelect: (tag: string) => void;
  routeFor: (candidate: TagCandidate) => LinkedRoute | null;
}) {
  const id = useId();
  const [query, setQuery] = useState("");
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set());
  const searching = query.trim() !== "";
  const matched = candidates.filter((c) => tagMatches(c.tag, query));
  const primary = matched.filter((c) => !isLinkedTag(c));
  const linked = matched.filter(isLinkedTag);
  const libraryMatches = searching
    ? libraryTags.filter((t) => tagMatches(t, query)).length
    : 0;
  const isOpen = (key: string) => searching || expanded.has(key);
  const toggle = (key: string) =>
    setExpanded((current) => {
      const next = new Set(current);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  const slice = (items: TagCandidate[], key: string) =>
    visibleTagCandidates(items, {
      limit: TAG_INITIAL_LIMIT,
      expanded: isOpen(key),
      selected,
    });
  const chips = (items: TagCandidate[], dot: boolean) => (
    <ul className="tag-chip-list">
      {items.map((c) => (
        <li key={c.tag}>
          <TagChip
            candidate={c}
            selected={selected}
            baseCount={baseCount}
            dot={dot}
            onSelect={onSelect}
          />
        </li>
      ))}
    </ul>
  );
  const selectedMissing =
    selected !== "" && !candidates.some((c) => c.tag === selected);

  function onSearchKeys(e: KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Escape" && query) {
      // Clear the name search first; a second Escape closes the panel.
      e.stopPropagation();
      setQuery("");
    } else if (e.key === "ArrowDown") {
      const first = e.currentTarget
        .closest(".tag-picker")
        ?.querySelector<HTMLButtonElement>(".tag-chip");
      if (first) {
        e.preventDefault();
        first.focus();
      }
    }
  }

  return (
    <section className="tag-picker" aria-labelledby={`${id}-title`}>
      <div className="tag-picker__head">
        <div>
          <h3 id={`${id}-title`}>タグ</h3>
          <p className="tag-picker__summary">
            現在の条件に当てはまる <b>{baseCount}</b> 件のノードにある{" "}
            <b>{candidates.length}</b> 種類。数字はそのタグを持つノード数です。
          </p>
        </div>
        <div className="tag-picker__tools">
          <label className="tag-search">
            <svg viewBox="0 0 16 16" aria-hidden>
              <circle cx="7" cy="7" r="4.5" />
              <path d="m10.5 10.5 3 3" />
            </svg>
            <input
              aria-label="タグ名で絞り込む"
              aria-describedby={`${id}-search-hint`}
              placeholder="タグ名で絞り込む…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={onSearchKeys}
            />
          </label>
          <div className="segmented" role="group" aria-label="タグの並べ方">
            <button
              type="button"
              aria-pressed={mode === "group"}
              onClick={() => onMode("group")}
            >
              種類別
            </button>
            <button
              type="button"
              aria-pressed={mode === "count"}
              onClick={() => onMode("count")}
            >
              件数順
            </button>
          </div>
        </div>
        <p id={`${id}-search-hint`} className="tag-picker__hint">
          {searching
            ? `「${query.trim()}」に一致: ${matched.length}種類（すべて表示）`
            : `初期表示は${mode === "group" ? "種類ごとの" : ""}件数上位${TAG_INITIAL_LIMIT}件。↓キーで候補へ、矢印キーで候補間を移動します。`}
        </p>
      </div>

      {selectedMissing && (
        <p className="tag-picker__notice" role="status">
          選択中のタグ「{selected}」は、ほかの条件と組み合わせると0件です。
          <button type="button" onClick={() => onSelect("")}>
            タグの選択を解除
          </button>
        </p>
      )}

      {candidates.length === 0 ? (
        <p className="tag-picker__empty">
          現在の条件に当てはまるノードにはタグがありません。
        </p>
      ) : matched.length === 0 ? (
        <p className="tag-picker__empty">
          「{query.trim()}」に一致するタグは現在の条件の中にありません。
          {libraryMatches > 0 &&
            ` ライブラリ全体では${libraryMatches}種類が一致します。タスクなどの条件を外すと選べます。`}
        </p>
      ) : (
        <div className="tag-picker__body" onKeyDown={moveBetweenChips}>
          {mode === "group"
            ? groupTagCandidates(primary).map((section) => {
                const { shown, hidden } = slice(section.items, section.id);
                return (
                  <div
                    className="tag-section"
                    data-kind={section.id}
                    key={section.id}
                    role="group"
                    aria-labelledby={`${id}-${section.id}`}
                  >
                    <div className="tag-section__head">
                      <span className="tag-section__dot" aria-hidden />
                      <h4 id={`${id}-${section.id}`}>{section.label}</h4>
                      <span className="tag-section__meta">
                        {section.items.length}種類
                      </span>
                      <span className="tag-section__desc">
                        {section.description}
                      </span>
                    </div>
                    <div className="tag-section__chips">
                      {chips(shown, false)}
                      {!searching && (
                        <MoreButton
                          hidden={hidden}
                          expanded={expanded.has(section.id)}
                          total={section.items.length}
                          onToggle={() => toggle(section.id)}
                        />
                      )}
                    </div>
                  </div>
                );
              })
            : primary.length > 0
              ? (() => {
                  const { shown, hidden } = slice(primary, "all");
                  return (
                    <div className="tag-section tag-section--flat">
                      <ul className="tag-legend" aria-label="色の凡例">
                        {[...TAG_GROUPS, { id: "other", label: "その他" }].map(
                          (g) => (
                            <li key={g.id} data-kind={g.id}>
                              {g.label}
                            </li>
                          ),
                        )}
                      </ul>
                      {chips(shown, true)}
                      {!searching && (
                        <MoreButton
                          hidden={hidden}
                          expanded={expanded.has("all")}
                          total={primary.length}
                          onToggle={() => toggle("all")}
                        />
                      )}
                    </div>
                  );
                })()
              : null}

          {linked.length > 0 &&
            (() => {
              const { shown, hidden } = slice(linked, "linked");
              return (
                <div
                  className="tag-section tag-section--linked"
                  role="group"
                  aria-labelledby={`${id}-linked`}
                >
                  <div className="tag-section__head">
                    <h4 id={`${id}-linked`}>タスク名・Issue番号のタグ</h4>
                    <span className="tag-section__meta">
                      {linked.length}種類
                    </span>
                    <span className="tag-section__desc">
                      タスクやIssueで絞るなら専用の条件を使えます（タグとしても選べます）
                    </span>
                  </div>
                  <ul className="tag-chip-list tag-chip-list--linked">
                    {shown.map((c) => {
                      const route = routeFor(c);
                      return (
                        <li key={c.tag} className="tag-linked">
                          <TagChip
                            candidate={c}
                            selected={selected}
                            baseCount={baseCount}
                            dot={false}
                            onSelect={onSelect}
                          />
                          {route &&
                            (route.active ? (
                              <span className="tag-route tag-route--active">
                                {route.label}: 適用中
                              </span>
                            ) : (
                              <button
                                type="button"
                                className="tag-route"
                                onClick={route.apply}
                                aria-label={`${route.label}で絞る（${route.count}件）`}
                              >
                                → {route.label}
                                <b>{route.count}</b>
                              </button>
                            ))}
                        </li>
                      );
                    })}
                  </ul>
                  {!searching && (
                    <MoreButton
                      hidden={hidden}
                      expanded={expanded.has("linked")}
                      total={linked.length}
                      onToggle={() => toggle("linked")}
                    />
                  )}
                </div>
              );
            })()}
        </div>
      )}
    </section>
  );
}
