import { SearchX } from "lucide-react";
import Link from "next/link";

import { EmptyScreen } from "@/components/app/empty-screen";
import { Button } from "@/components/ui/button";

export default function MatchNotFound() {
  return (
    <EmptyScreen icon={SearchX} title="試合が見つかりません">
      <p className="text-sm text-muted-foreground">この試合は存在しないか、閲覧できる範囲に含まれていません。</p>
      <Button asChild size="lg"><Link href="/matches">試合一覧へ</Link></Button>
    </EmptyScreen>
  );
}
