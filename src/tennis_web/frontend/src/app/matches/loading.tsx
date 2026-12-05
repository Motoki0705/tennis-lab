import { Skeleton } from "@/components/ui/skeleton";

/** Shown on the right while another match loads; the sidebar stays in place. */
export default function MatchLoading() {
  return (
    <div aria-busy className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      <p className="sr-only">読み込み中…</p>
      <Skeleton className="h-40 w-full rounded-2xl" />
      <Skeleton className="h-10 w-80 max-w-full rounded-xl" />
      <Skeleton className="h-96 w-full rounded-2xl" />
    </div>
  );
}
