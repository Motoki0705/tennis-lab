"use client";

import { ArrowRight, ChevronLeft, ChevronRight, Play, X } from "lucide-react";
import type { ReactNode } from "react";

import { cn } from "@/lib/utils";
import { type MissingCount, totalMissing } from "@/lib/viz3d/missing";
import type { PointLink } from "@/lib/viz3d/point-link";

/** A row of mutually exclusive options. */
export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: readonly { id: T; label: string }[];
  onChange: (value: T) => void;
}) {
  return (
    <div role="group" aria-label={label} className="inline-flex flex-wrap items-center gap-1 rounded-lg bg-muted p-1">
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          aria-pressed={value === o.id}
          onClick={() => onChange(o.id)}
          className={cn(
            "min-h-8 rounded-md px-2.5 text-xs font-medium transition-colors motion-reduce:transition-none",
            value === o.id ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** A legend entry: swatch, label and count. Toggleable when `onToggle` is given. */
export function LegendChip({
  color,
  label,
  count,
  unit,
  dashed = false,
  shape = "line",
  hidden = false,
  onToggle,
}: {
  color: string;
  label: string;
  count: number;
  unit: string;
  dashed?: boolean;
  shape?: "line" | "dot" | "ring";
  hidden?: boolean;
  onToggle?: () => void;
}) {
  const swatch =
    shape === "line" ? (
      <svg width="22" height="8" aria-hidden className="shrink-0">
        <line x1="1" y1="4" x2="21" y2="4" stroke={color} strokeWidth="3" strokeLinecap="round" strokeDasharray={dashed ? "4 3" : undefined} />
      </svg>
    ) : (
      <svg width="12" height="12" aria-hidden className="shrink-0">
        {shape === "dot" ? <circle cx="6" cy="6" r="5" fill={color} /> : <circle cx="6" cy="6" r="4" fill="none" stroke={color} strokeWidth="2" />}
      </svg>
    );
  const body = (
    <>
      {swatch}
      <span>{label}</span>
      <span className="tabular-nums text-muted-foreground">
        {count}
        {unit}
      </span>
    </>
  );
  if (!onToggle) return <span className="inline-flex items-center gap-1.5 text-xs">{body}</span>;
  return (
    <button
      type="button"
      aria-pressed={!hidden}
      onClick={onToggle}
      className={cn(
        "inline-flex min-h-8 items-center gap-1.5 rounded-full border px-2.5 text-xs transition-opacity motion-reduce:transition-none",
        hidden && "opacity-45 line-through",
      )}
    >
      {body}
    </button>
  );
}

/** Counts that explain every item left out of the drawing. */
export function CoverageNote({
  drawn,
  unit,
  missing = [],
  invalid = 0,
  overLimit = 0,
  hiddenByFilter = 0,
  extra,
}: {
  drawn: number;
  unit: string;
  missing?: readonly MissingCount[];
  invalid?: number;
  overLimit?: number;
  hiddenByFilter?: number;
  extra?: ReactNode;
}) {
  const lost = totalMissing(missing);
  return (
    <p className="text-xs leading-relaxed text-muted-foreground" data-testid="coverage-note">
      <span className="font-medium text-foreground tabular-nums">
        表示 {drawn}
        {unit}
      </span>
      {hiddenByFilter > 0 && (
        <span className="tabular-nums">
          {" "}
          ・絞り込みで非表示 {hiddenByFilter}
          {unit}
        </span>
      )}
      {lost > 0 && (
        <span className="tabular-nums">
          {" "}
          ・描けない {lost}
          {unit}（{missing.map((m) => `${m.reason} ${m.count}`).join("・")}）
        </span>
      )}
      {invalid > 0 && (
        <span className="tabular-nums">
          {" "}
          ・点列に誤りがあり描かない {invalid}
          {unit}
        </span>
      )}
      {overLimit > 0 && (
        <span className="tabular-nums">
          {" "}
          ・表示の上限を超えた {overLimit}
          {unit}
        </span>
      )}
      {extra}
    </p>
  );
}

/** Details of the selected item and the way to its point (and the point's video, when there is one). */
export function SelectionCard({
  title,
  details = [],
  point,
  onOpenPoint,
  onClear,
  onStep,
  position,
}: {
  title: string;
  details?: readonly { label: string; value: string }[];
  point: PointLink | null;
  onOpenPoint?: (pointId: string) => void;
  onClear: () => void;
  onStep?: (delta: -1 | 1) => void;
  /** e.g. "12 / 85" */
  position?: string;
}) {
  return (
    <div className="flex flex-col gap-2 rounded-xl border bg-card p-3 text-sm" data-testid="selection-card" aria-live="polite">
      <div className="flex items-start justify-between gap-2">
        <p className="font-medium">{title}</p>
        <button type="button" onClick={onClear} className="-m-1 rounded-md p-1 text-muted-foreground hover:bg-accent" aria-label="選択を外す">
          <X className="size-4" aria-hidden />
        </button>
      </div>
      {details.length > 0 && (
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
          {details.map((d) => (
            <div key={d.label} className="contents">
              <dt className="text-muted-foreground">{d.label}</dt>
              <dd className="tabular-nums">{d.value}</dd>
            </div>
          ))}
        </dl>
      )}
      <div className="flex flex-wrap items-center gap-2">
        {onOpenPoint &&
          (point ? (
            <>
              <button
                type="button"
                onClick={() => onOpenPoint(point.pointId)}
                className="inline-flex min-h-9 items-center gap-1.5 rounded-lg bg-primary px-3 text-xs font-medium text-primary-foreground hover:bg-primary/90"
              >
                {point.hasVideo ? <Play className="size-3.5" aria-hidden /> : <ArrowRight className="size-3.5" aria-hidden />}
                {point.hasVideo ? "このポイントの映像を見る" : "このポイントを開く"}
              </button>
              {!point.hasVideo && <span className="text-xs text-muted-foreground">このポイントの映像はありません</span>}
            </>
          ) : (
            <span className="text-xs text-muted-foreground">どのポイントか分からないため開けません</span>
          ))}
        {onStep && (
          <span className="ml-auto inline-flex items-center gap-1">
            <button type="button" onClick={() => onStep(-1)} className="rounded-md border p-1.5 hover:bg-accent" aria-label="前へ">
              <ChevronLeft className="size-4" aria-hidden />
            </button>
            {position && <span className="min-w-14 text-center text-xs tabular-nums text-muted-foreground">{position}</span>}
            <button type="button" onClick={() => onStep(1)} className="rounded-md border p-1.5 hover:bg-accent" aria-label="次へ">
              <ChevronRight className="size-4" aria-hidden />
            </button>
          </span>
        )}
      </div>
    </div>
  );
}
