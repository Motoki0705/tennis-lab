"use client";

import dynamic from "next/dynamic";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import {
  FORM_FEATURE_LABEL,
  FORM_MISS_KINDS,
  type FormAnalysis,
  type FormFeature,
  type FormMarks,
  type FormMissKind,
  type FormRow,
  type FormScale,
  type FormShot,
  type FormStroke,
} from "@/lib/analysis/form";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { OWN_ERROR_FILL, OWN_ERROR_LABEL } from "@/lib/analysis/point-finish";
import { SHOT_POSE_FEATURES, type ShotPoseFeature } from "@/lib/contract/shot-pose";
import { STROKE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";
import type { OpenDrawer } from "./drawer-state";
import { AnalysisSection } from "./section";

/** The 3D comparison and its scene load only when the player opens it, so the page stays light on phones. */
const FormCompare = dynamic(() => import("./form-compare").then((module) => module.FormCompare), {
  ssr: false,
  loading: () => <Skeleton className="h-72 w-full rounded-2xl" data-testid="form-compare-loading" />,
});

/** Success is the neutral reference; misses use the page's miss violet, and a single miss its error kind's colour. */
const SUCCESS_STROKE = "var(--muted-foreground)";
const MISS_STROKE = "var(--miss-high)";

export interface FormSelection {
  stroke: FormStroke;
  /** The miss shot compared with the representative success; null when the stroke has no measured miss. */
  miss: FormShot | null;
}

/** Hitter posture at contact, success against miss, for each stroke the player hit. */
export function FormSection({ page, player, open }: { page: AnalysisPage; player: PlayerCard; open: OpenDrawer }) {
  const form = page.byPlayer[player.id].form;
  return (
    <AnalysisSection id="form" title="フォームの違い">
      {!page.form.available || form === null ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">この試合には打点の姿勢の記録がありません。</p>
      ) : form.rows.length === 0 ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">
          {player.name}のフォア・バック・ボレー・スマッシュに、結果がわかる打球はありません。
        </p>
      ) : (
        <FormBody page={page} form={form} player={player} open={open} />
      )}
    </AnalysisSection>
  );
}

function FormBody({ page, form, player, open }: { page: AnalysisPage; form: FormAnalysis; player: PlayerCard; open: OpenDrawer }) {
  const first = form.rows.find((row) => row.stroke === form.defaultStroke) ?? form.rows[0];
  const [selection, setSelection] = useState<FormSelection>({ stroke: first.stroke, miss: first.compare.miss });
  const [comparing, setComparing] = useState(false);
  const selectedRow = form.rows.find((row) => row.stroke === selection.stroke) ?? first;
  const choose = (next: FormSelection) => {
    setSelection(next);
    setComparing(true);
  };
  const kinds = FORM_MISS_KINDS.filter((kind) => form.rows.some((row) => Object.values(row.features).some((feature) =>
    feature?.miss.kind === "dots" && feature.miss.dots.some((dot) => dot.kind === kind))));
  const comparable = selectedRow.compare.success !== null || selection.miss !== null;
  return (
    <div className="flex flex-col gap-3">
      <p className="text-xs leading-relaxed text-muted-foreground">
        打った瞬間の体幹の傾き（まっすぐで0°）と膝の曲がり（伸ばして0°）。帯は真ん中の半分の打球、縦線は中央値です。本数が少ない組は1本ずつ点で示します。
      </p>
      <ul className="flex flex-col gap-2">
        {form.rows.map((row) => (
          <li key={row.stroke}>
            <FormRowView row={row} scales={form.scales} selected={comparing && row.stroke === selection.stroke} onChoose={choose} />
          </li>
        ))}
      </ul>
      <Legend kinds={kinds} />
      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant="outline"
          className="min-h-11 w-fit"
          aria-expanded={comparing}
          disabled={!comparable}
          onClick={() => setComparing(!comparing)}
          data-testid="form-compare-toggle"
        >
          {comparing ? "3Dを閉じる" : `${STROKE_LABEL[selectedRow.stroke]}の成功とミスを3Dで比べる`}
        </Button>
      </div>
      {comparing && comparable && (
        <FormCompare
          key={`${selection.stroke}:${selection.miss?.shotId ?? "none"}`}
          matchId={page.match.id}
          generation={page.match.generation}
          stroke={selectedRow.stroke}
          success={selectedRow.compare.success}
          miss={selection.miss}
          player={player}
          open={open}
        />
      )}
    </div>
  );
}

function FormRowView({ row, scales, selected, onChoose }: {
  row: FormRow;
  scales: FormAnalysis["scales"];
  selected: boolean;
  onChoose: (selection: FormSelection) => void;
}) {
  const drawn = SHOT_POSE_FEATURES.some((name) => row.features[name] !== null);
  return (
    <div
      data-form-row={row.stroke}
      className={cn("flex flex-col gap-2 rounded-2xl border bg-card p-3", selected && "ring-2 ring-[color:var(--miss-high)]/40")}
    >
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
        <span className="text-sm font-semibold">{STROKE_LABEL[row.stroke]}</span>
        <span className="text-xs text-muted-foreground" data-form-counts>成功{row.successCount}本・ミス{row.missCount}本</span>
      </div>
      {drawn && (
        <div className="grid gap-x-6 gap-y-2 sm:grid-cols-2">
          {SHOT_POSE_FEATURES.map((name) => (
            <FeatureScale key={name} name={name} row={row} feature={row.features[name]} scale={scales[name]} onChoose={onChoose} />
          ))}
        </div>
      )}
      {row.reading && <p className="text-sm" data-form-reading>{row.reading}</p>}
    </div>
  );
}

const along = (scale: FormScale, value: number) => ((value - scale.min) / (scale.max - scale.min)) * 100;

function FeatureScale({ name, row, feature, scale, onChoose }: {
  name: ShotPoseFeature;
  row: FormRow;
  feature: FormFeature | null;
  scale: FormScale | null;
  onChoose: (selection: FormSelection) => void;
}) {
  const label = FORM_FEATURE_LABEL[name];
  if (feature === null || scale === null) {
    return (
      <div className="flex flex-col gap-1">
        <span className="text-[11px] text-muted-foreground">{label}</span>
        <span className="text-xs text-muted-foreground">本数が少ないため比べていません</span>
      </div>
    );
  }
  const stroke = STROKE_LABEL[row.stroke];
  return (
    <div className="flex flex-col gap-1" data-form-feature={name}>
      <span className="text-[11px] text-muted-foreground">{label}</span>
      <div className="grid grid-cols-[2.25rem_1fr] items-center gap-x-1.5">
        <span className="text-[11px] text-muted-foreground">成功</span>
        <Lane>
          <Marks marks={feature.success} scale={scale} color={SUCCESS_STROKE}
            label={`${stroke}の成功・${label}`} onChoose={() => onChoose({ stroke: row.stroke, miss: row.compare.miss })} />
        </Lane>
        <span className="text-[11px] text-muted-foreground">ミス</span>
        <Lane>
          <Marks marks={feature.miss} scale={scale} color={MISS_STROKE}
            label={`${stroke}のミス・${label}`}
            onChoose={(shot) => onChoose({ stroke: row.stroke, miss: shot ?? row.compare.miss })} />
        </Lane>
        <span />
        <div className="relative h-3.5 text-[10px] leading-3.5 text-muted-foreground" aria-hidden>
          {scale.ticks.map((tick) => (
            // A label at either end of the scale stays inside it.
            <span key={tick} className={cn("absolute tabular-nums", tick === scale.min ? "" : tick === scale.max ? "-translate-x-full" : "-translate-x-1/2")}
              style={{ left: `${along(scale, tick)}%` }}>{tick}°</span>
          ))}
        </div>
      </div>
    </div>
  );
}

function Lane({ children }: { children: React.ReactNode }) {
  return (
    <div className="relative h-6">
      <span aria-hidden className="absolute inset-x-0 top-1/2 h-px bg-border" />
      {children}
    </div>
  );
}

const degrees = (value: number) => `${Math.round(value)}°`;

/** A spread as a band with its median, or each measured shot as a dot (a miss coloured by its kind). */
function Marks({ marks, scale, color, label, onChoose }: {
  marks: FormMarks;
  scale: FormScale;
  color: string;
  label: string;
  /** Called with the tapped miss shot, or null for a band. */
  onChoose: (shot: FormShot | null) => void;
}) {
  if (marks.kind === "band") {
    const { q1, median, q3 } = marks.band;
    const left = along(scale, q1);
    const width = Math.max(along(scale, q3) - left, 0);
    const at = width === 0 ? 0 : ((along(scale, median) - left) / width) * 100;
    return (
      <button
        type="button"
        data-form-band
        className="absolute top-0.5 h-5 min-w-2 rounded-md border-2 outline-none focus-visible:ring-3 focus-visible:ring-ring/60"
        style={{ left: `${left}%`, width: `${width}%`, borderColor: color, background: `color-mix(in oklab, ${color} 18%, transparent)` }}
        aria-label={`${label}: 中央値${degrees(median)}（真ん中の半分は${degrees(q1)}〜${degrees(q3)}）。3Dで比べる`}
        title={`中央値 ${degrees(median)}（${degrees(q1)}〜${degrees(q3)}）`}
        onClick={() => onChoose(null)}
      >
        <span aria-hidden className="absolute inset-y-0 w-0.5 -translate-x-1/2" style={{ left: `${at}%`, background: color }} />
      </button>
    );
  }
  return (
    <>
      {marks.dots.map((dot) => {
        const left = `${along(scale, dot.valueDeg)}%`;
        if (dot.kind === null) {
          // Success shots below the rule are shown, not offered: the comparison starts from a miss.
          return (
            <span key={dot.shotId} data-form-dot="success" aria-hidden title={degrees(dot.valueDeg)}
              className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 bg-card" style={{ left, borderColor: color }} />
          );
        }
        return (
          <button
            key={dot.shotId}
            type="button"
            data-form-dot={dot.kind}
            className="absolute top-0 flex size-6 -translate-x-1/2 items-center justify-center rounded-full outline-none focus-visible:ring-3 focus-visible:ring-ring/60"
            style={{ left }}
            aria-label={`${label}: ${OWN_ERROR_LABEL[dot.kind]}のミス ${degrees(dot.valueDeg)}。3Dで比べる`}
            title={`${OWN_ERROR_LABEL[dot.kind]} ${degrees(dot.valueDeg)}`}
            onClick={() => onChoose(dot)}
          >
            <span aria-hidden className="size-3 rounded-full ring-2 ring-card" style={{ background: OWN_ERROR_FILL[dot.kind] }} />
          </button>
        );
      })}
    </>
  );
}

function Legend({ kinds }: { kinds: readonly FormMissKind[] }) {
  return (
    <ul className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
      <li className="flex items-center gap-1.5">
        <span aria-hidden className="h-3 w-5 rounded-sm border-2" style={{ borderColor: SUCCESS_STROKE, background: `color-mix(in oklab, ${SUCCESS_STROKE} 18%, transparent)` }} />
        成功
      </li>
      <li className="flex items-center gap-1.5">
        <span aria-hidden className="h-3 w-5 rounded-sm border-2" style={{ borderColor: MISS_STROKE, background: `color-mix(in oklab, ${MISS_STROKE} 18%, transparent)` }} />
        ミス
      </li>
      {kinds.map((kind) => (
        <li key={kind} className="flex items-center gap-1.5">
          <span aria-hidden className="size-3 rounded-full" style={{ background: OWN_ERROR_FILL[kind] }} />
          {OWN_ERROR_LABEL[kind]}
        </li>
      ))}
    </ul>
  );
}
