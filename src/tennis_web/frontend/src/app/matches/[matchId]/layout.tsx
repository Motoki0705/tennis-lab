import { StageWarmUp } from "@/components/stage/stage-warm-up";
import { buildMatchIds } from "@/lib/data";

export async function generateStaticParams() {
  return buildMatchIds().map((matchId) => ({ matchId }));
}

export default function MatchLayout({ children }: LayoutProps<"/matches/[matchId]">) {
  return (
    <>
      <StageWarmUp />
      {children}
    </>
  );
}
