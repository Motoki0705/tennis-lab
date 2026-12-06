import { MatchHeader } from "@/components/match/match-header";
import { MatchTabs } from "@/components/match/match-tabs";
import { renderMatch } from "@/components/match/render-match";
import { buildMatchIds } from "@/lib/data";

export async function generateStaticParams() {
  return buildMatchIds().map((matchId) => ({ matchId }));
}

export default function MatchLayout({ children, params }: LayoutProps<"/matches/[matchId]">) {
  return renderMatch(params, (match) => (
    <div className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
      <MatchHeader match={match} />
      <MatchTabs matchId={match.id} />
      {children}
    </div>
  ));
}
