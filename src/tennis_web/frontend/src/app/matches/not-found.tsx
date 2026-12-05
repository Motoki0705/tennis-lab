import { SearchX } from "lucide-react";

import { EmptyScreen } from "@/components/app/empty-screen";
import { OpenSidebarButton } from "@/components/app/app-shell";

export default function MatchNotFound() {
  return (
    <EmptyScreen icon={SearchX} title="試合が見つかりません">
      <p className="text-sm text-muted-foreground">この試合は存在しないか、閲覧できる範囲に含まれていません。試合一覧から選んでください。</p>
      <OpenSidebarButton>試合一覧を開く</OpenSidebarButton>
    </EmptyScreen>
  );
}
