"use client";

import { ListVideo, RotateCcw } from "lucide-react";
import { useMemo } from "react";

import { RADIO_FOCUS, useRovingRadios } from "@/components/controls/roving-radios";
import { SetMark } from "@/components/stage/stage-parts";
import { FORM_MEASURES, FORM_MIN_SHOTS, formScale, type FormStroke, formValue } from "@/lib/analysis/form";
import { changeFormChoice, type FormSet, type FormStudy, formStudy, type FormTarget } from "@/lib/analysis/form-study";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import { STROKE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";

import type { OpenDrawer } from "./drawer-state";
import { Lane } from "./form-lane";
import type { SectionProps } from "./match-analysis";
import { AnalysisSection, CHOSEN, EmptyNote, PART, SURFACE } from "./section";

const SCROLL_ROW = "-mx-1 flex gap-1.5 overflow-x-auto px-1 py-0.5 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden";
const CHIP = "flex h-10 shrink-0 items-center gap-1.5 rounded-full px-3.5 text-[13px] whitespace-nowrap transition-colors motion-reduce:transition-none";

function Strokes({ study, onChange }: { study: FormStudy; onChange: (stroke: FormStroke) => void }) {
  const radio = useRovingRadios(study.strokes.map(({ stroke }) => stroke), study.stroke, onChange);
  return (
    <div role="radiogroup" aria-label="球種" className={SCROLL_ROW}>
      {study.strokes.map(({ stroke, count }) => (
        <button key={stroke} type="button" {...radio(stroke)} data-form-stroke={stroke}
          className={cn(CHIP, RADIO_FOCUS, stroke === study.stroke ? "bg-foreground font-semibold text-background" : "bg-white/7 text-foreground/85 hover:bg-white/12")}>
          {STROKE_LABEL[stroke]}<span className={cn("font-numeric text-xs", stroke === study.stroke ? "opacity-70" : "text-muted-foreground")}>{count}</span>
        </button>
      ))}
    </div>
  );
}

function Targets({ study, onChange }: { study: FormStudy; onChange: (target: FormTarget["id"]) => void }) {
  const radio = useRovingRadios(study.targets.map(({ id }) => id), study.target?.id ?? null, onChange);
  if (study.targets.length === 0) return null;
  return (
    <div className="flex flex-col gap-1.5">
      <p className="text-xs text-muted-foreground" id="form-target">比べる相手</p>
      <div role="radiogroup" aria-labelledby="form-target" className={SCROLL_ROW}>
        {study.targets.map((target) => (
          <button key={target.id} type="button" {...radio(target.id)} data-form-target={target.id}
            className={cn(CHIP, RADIO_FOCUS, target.id === study.target?.id ? "bg-white/14 font-semibold ring-2 ring-other ring-inset" : "bg-white/7 text-foreground/85 hover:bg-white/12")}>
            {target.label}
          </button>
        ))}
      </div>
    </div>
  );
}

/** One shot of the 3D stage in words, with the way to its point. */
function ShownShot({ of, set, page, open, onReset }: { of: "a" | "b"; set: FormSet; page: AnalysisPage; open: OpenDrawer; onReset: () => void }) {
  const { shotId, pointId } = set.shown;
  const point = page.points.find(({ id }) => id === pointId)!;
  const shot = point.shots.find(({ id }) => id === shotId)!;
  return (
    <li className="flex min-w-0 flex-col gap-2 rounded-2xl bg-white/5 p-3" data-form-shown={of}>
      <p className="flex items-center gap-1.5 text-[13px] font-semibold"><SetMark of={of} /><span className="truncate">{set.label}</span></p>
      <p className="text-xs leading-relaxed text-muted-foreground">
        <span className={cn(!set.picked && "text-foreground")}>{set.picked ? "選んだ1本" : set.example}</span><br />
        {point.context} · {shot.index}球目 · {shot.result}
      </p>
      <div className="mt-auto flex flex-wrap gap-1.5">
        <button type="button" onClick={() => open({ kind: "point", pointId, shotId })}
          className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-white/9 px-3 text-[13px] font-medium outline-none hover:bg-white/15 focus-visible:ring-3 focus-visible:ring-ring/60">
          <ListVideo className="size-4" aria-hidden />ポイントで見る
        </button>
        {set.picked && (
          <button type="button" onClick={onReset} aria-label={`${set.label}を${set.example}に戻す`} title={`${set.example}に戻す`}
            className="grid size-10 place-items-center rounded-xl text-muted-foreground outline-none hover:bg-white/9 hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/60">
            <RotateCcw className="size-4" aria-hidden />
          </button>
        )}
      </div>
    </li>
  );
}

function tooFew({ a, b, target }: FormStudy): string | null {
  if (b === null) return "ほかに同じ球種を打った選手がいないため、比べる相手がありません。";
  const few = [a, b].filter(({ shots }) => shots.length < FORM_MIN_SHOTS);
  if (target?.kind === "own" || few.length === 0) return null;
  return `${few.map(({ label, shots }) => `${label}は${shots.length}本`).join("、")}だけなので、傾向は言えません。1本ずつ見比べてください。`;
}

/** The measured shots of a stroke beside those of another player, or of the player's own misses; the chosen ones stand on the 3D stage. */
export function FormSection({ page, player, open, focus, setFocus }: SectionProps) {
  const study = useMemo(() => formStudy(page, player, focus), [page, player, focus]);
  if (!page.form.available) {
    return <AnalysisSection id="form" title="フォームの比較"><EmptyNote>この試合には、打つ瞬間の姿勢の記録がありません。</EmptyNote></AnalysisSection>;
  }
  if (study === null) {
    return <AnalysisSection id="form" title="フォームの比較"><EmptyNote>{player.name}には、打つ瞬間を測れた打球がありません。</EmptyNote></AnalysisSection>;
  }
  const change = (next: Parameters<typeof changeFormChoice>[1]) => setFocus(changeFormChoice(focus, next));
  const { a, b, comparison, target } = study;
  const single = target?.kind === "own";
  const note = tooFew(study);
  const told = comparison.some(({ reading }) => reading !== null);
  return (
    <AnalysisSection id="form" title="フォームの比較" estimated>
      <Strokes study={study} onChange={(next) => change({ stroke: next })} />
      <Targets study={study} onChange={(next) => change({ target: next })} />
      {note && <p className="text-[13px] leading-relaxed text-muted-foreground" data-testid="form-note">{note}</p>}
      {b !== null && study.enough && !told && (
        <p className="text-[13px] leading-relaxed" data-testid="form-note">はっきりした違いはありません。どの差も、測定のぶれの範囲です。</p>
      )}
      <ul className="flex flex-col gap-2">
        {comparison.map(({ id, a: first, b: second, reading }) => {
          const { label, what } = FORM_MEASURES[id];
          const scale = formScale(id, [...a.shots, ...(b?.shots ?? [])].flatMap(({ values }) => values[id] ?? []));
          if (scale === null) return null;
          const chosen = id === study.measure;
          return (
            <li key={id} className={cn(SURFACE, "flex flex-col p-1.5", chosen && CHOSEN)} data-form-measure={id}>
              <button type="button" aria-pressed={chosen} onClick={() => change({ measure: id })} className={cn(PART, "flex flex-col gap-0.5 rounded-xl px-2.5 py-2 text-left")}>
                <span className="flex flex-wrap items-baseline gap-x-2">
                  <span className="text-[15px] font-semibold">{label}</span>
                  <span className="text-[11px] text-muted-foreground">{what}</span>
                </span>
                {reading && <span className="text-[13px] font-medium text-primary" data-form-reading>{reading}</span>}
              </button>
              <div className="grid grid-cols-[1rem_minmax(0,1fr)_4.25rem] items-center gap-x-2 px-2.5 pb-1.5">
                <SetMark of="a" />
                <Lane of="a" set={a} id={id} scale={scale} middle={single ? null : first.median} onPick={(shotId) => change({ a: shotId, measure: id })} />
                <Value id={id} value={first.median} />
                {b && second && (
                  <>
                    <SetMark of="b" />
                    <Lane of="b" set={b} id={id} scale={scale} middle={single ? null : second.median} onPick={(shotId) => change({ b: shotId, measure: id })} />
                    <Value id={id} value={second.median} />
                  </>
                )}
                <div aria-hidden className="relative col-start-2 h-4 text-[11px] tabular-nums leading-4 text-muted-foreground">
                  {scale.ticks.map(({ value, text }) => (
                    <span key={value} className="absolute -translate-x-1/2" style={{ left: `${((value - scale.min) / (scale.max - scale.min)) * 100}%` }}>{text}</span>
                  ))}
                </div>
              </div>
            </li>
          );
        })}
      </ul>
      <ul className="grid grid-cols-2 gap-2">
        <ShownShot of="a" set={a} page={page} open={open} onReset={() => change({ a: null })} />
        {b && <ShownShot of="b" set={b} page={page} open={open} onReset={() => change({ b: null })} />}
      </ul>
      <p className="text-xs leading-relaxed text-muted-foreground">
        点は1本ずつの打球で、大きい点が3Dに出ています。{single ? "" : "縦線は中央値です。"}
        3Dは、腰の位置と打つ瞬間をそろえて重ねています。差は、測定のぶれより大きいときだけ言葉にしています。ラケットは復元していません。
      </p>
    </AnalysisSection>
  );
}

function Value({ id, value }: { id: keyof typeof FORM_MEASURES; value: number | null }) {
  return <span className="font-numeric text-right text-[13px] font-semibold">{value === null ? "—" : formValue(id, value)}</span>;
}
