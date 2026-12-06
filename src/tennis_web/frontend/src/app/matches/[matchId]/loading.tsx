import { Skeleton } from "@/components/ui/skeleton";

export default function AnalysisLoading() {
  return (
    <div role="status" className="flex flex-col gap-4">
      <span className="sr-only">分析を読み込み中…</span>
      <Skeleton className="h-8 w-48 rounded-lg" />
      <Skeleton className="h-96 w-full rounded-2xl" />
    </div>
  );
}
