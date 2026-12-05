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

export function ValueKindBadge({ kind, className }: { kind: MetricValue["kind"]; className?: string }) {
  const meta = KIND_META[kind];
  const Icon = meta.icon;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          tabIndex={0}
          className={cn(
            "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] leading-none font-medium whitespace-nowrap",
            meta.className,
            className,
          )}
        >
          <Icon className="size-3" aria-hidden />
          {meta.label}
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-60">{meta.help}</TooltipContent>
    </Tooltip>
  );
}

export function ValueKindLegend() {
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
      <span>数字の見方:</span>
      {(Object.keys(KIND_META) as MetricValue["kind"][]).map((k) => (
        <ValueKindBadge key={k} kind={k} />
      ))}
    </div>
  );
}
