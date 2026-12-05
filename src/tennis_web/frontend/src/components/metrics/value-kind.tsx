import { CircleCheck, CircleDashed, MoveHorizontal, CircleSlash } from "lucide-react";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { MetricValue } from "@/lib/contract/types";
import { cn } from "@/lib/utils";

export const KIND_META: Record<
  MetricValue["kind"],
  { label: string; help: string; icon: typeof CircleCheck; className: string }
> = {
  confirmed: {
    label: "確定",
    help: "対象のプレーがすべて読み取れた値です。",
    icon: CircleCheck,
    className: "border-transparent bg-foreground/[0.07] text-foreground",
  },
  reference: {
    label: "参考",
    help: "読み取れたプレーだけで計算した値です。読み取れなかった分を含めると変わる可能性があります。",
    icon: CircleDashed,
    className: "border-dashed border-foreground/30 text-muted-foreground",
  },
  interval: {
    label: "範囲",
    help: "勝敗がわからないポイントがあるため、本当の値はこの範囲のどこかにあります。",
    icon: MoveHorizontal,
    className: "border-foreground/25 text-muted-foreground",
  },
  unavailable: {
    label: "出せません",
    help: "今のデータでは計算できません。",
    icon: CircleSlash,
    className: "border-transparent bg-muted text-muted-foreground",
  },
};

/** Explanations of the kinds for one screen; a screen whose values count other things than points passes its own. */
export type KindHelp = Record<MetricValue["kind"], string>;

/**
 * The kind of a value. `compact` shows only the icon, for rows where the
 * kind sits beside each value; its label stays in the accessible name.
 * `focusable={false}` drops the tooltip and the tab stop, for a badge inside a
 * control (a radio, a button); the screen then explains the kinds outside it.
 */
export function ValueKindBadge({
  kind,
  className,
  help,
  compact = false,
  focusable = true,
}: {
  kind: MetricValue["kind"];
  className?: string;
  help?: KindHelp;
  compact?: boolean;
  focusable?: boolean;
}) {
  const meta = KIND_META[kind];
  const Icon = meta.icon;
  const badge = (
    <span
      tabIndex={focusable ? 0 : undefined}
      role={compact ? "img" : undefined}
      aria-label={compact ? meta.label : undefined}
      className={cn(
        "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] leading-none font-medium whitespace-nowrap",
        compact && "px-1",
        meta.className,
        className,
      )}
    >
      <Icon className="size-3" aria-hidden />
      {!compact && meta.label}
    </span>
  );
  if (!focusable) return badge;
  return (
    <Tooltip>
      <TooltipTrigger asChild>{badge}</TooltipTrigger>
      <TooltipContent className="max-w-60">
        {compact && `${meta.label}: `}
        {(help ?? KIND_HELP)[kind]}
      </TooltipContent>
    </Tooltip>
  );
}

const KIND_HELP = Object.fromEntries(Object.entries(KIND_META).map(([kind, meta]) => [kind, meta.help])) as KindHelp;

export function ValueKindLegend({ help }: { help?: KindHelp }) {
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
      <span>数字の見方:</span>
      {(Object.keys(KIND_META) as MetricValue["kind"][]).map((k) => (
        <ValueKindBadge key={k} kind={k} help={help} />
      ))}
    </div>
  );
}
