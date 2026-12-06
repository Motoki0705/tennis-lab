import { buildMatchIds } from "@/lib/data";

export async function generateStaticParams() {
  return buildMatchIds().map((matchId) => ({ matchId }));
}

export default function MatchLayout({ children }: LayoutProps<"/matches/[matchId]">) {
  return <div className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">{children}</div>;
}
