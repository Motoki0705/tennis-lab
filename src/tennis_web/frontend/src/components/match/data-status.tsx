import { Info } from "lucide-react";

import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import type { MatchSummary } from "@/lib/contract/types";

const POLICY_LABEL = { auto: "映像からの自動推定", hybrid: "自動推定＋人の確認", gt: "人の確認済み", annotated_sequence: "注釈から試合の流れを推定", reviewed_sequence: "勝敗は採点台帳で人手確定" } as const;

export function DataStatusPopover({ match }: { match: MatchSummary }) {
  const c = match.coverage;
  const rows: [string, string][] = [
    ["データのもと", POLICY_LABEL[match.source.inputPolicy]],
    ["勝敗がわかったポイント", `${c.pointsWithWinner} / ${c.pointsTotal}（うち確定 ${c.pointsWithConfirmedWinner}）`],
    ["着地点がわかった打球", `${c.shotsWithLanding} / ${c.shotsTotal}`],
    ["集計の定義", match.source.definitionVersion ?? "指標ごとに記録"],
  ];
  return (
    <Popover>
      <PopoverTrigger className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 hover:bg-muted hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:outline-none">
        <Info className="size-3.5" aria-hidden />
        データについて
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 text-sm">
        <p className="font-medium">この試合のデータ</p>
        <p className="mt-1 text-xs text-muted-foreground">
          指標には推定した結果も使います。採用したデータの件数や根拠は「集計の詳細」で確認できます。
        </p>
        <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-xs">
          {rows.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-muted-foreground">{k}</dt>
              <dd className="font-numeric text-right">{v}</dd>
            </div>
          ))}
        </dl>
      </PopoverContent>
    </Popover>
  );
}
