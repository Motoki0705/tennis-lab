import { FlaskConical } from "lucide-react";

export function DemoBanner() {
  return (
    <div className="flex items-start gap-2 rounded-lg border border-dashed border-border bg-card/80 px-3 py-2 text-xs text-muted-foreground backdrop-blur-md">
      <FlaskConical className="mt-0.5 size-3.5 shrink-0" aria-hidden />
      <p>
        これは<strong className="font-medium text-foreground">デモ用の架空データ</strong>
        です。実在の選手・試合とは関係ありません。
      </p>
    </div>
  );
}
