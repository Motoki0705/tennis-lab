import { MatchHeader } from "@/components/match/match-header";
import { MatchTabs } from "@/components/match/match-tabs";
import { listMatchIds } from "@/lib/data";
import { loadMatch } from "@/lib/data/load-match";

export async function generateStaticParams() {
  return (await listMatchIds()).map((matchId) => ({ matchId }));
}

export default async function MatchLayout({ children, params }: LayoutProps<"/matches/[matchId]">) {
  const match = await loadMatch(params);
  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      <MatchHeader match={match} />
      <MatchTabs matchId={match.id} />
      {children}
    </div>
  );
}
