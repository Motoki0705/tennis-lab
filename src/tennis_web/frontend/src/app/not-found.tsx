import Link from "next/link";

import { SiteHeader } from "@/components/app/site-header";
import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <>
      <SiteHeader />
      <main className="mx-auto flex max-w-md flex-1 flex-col items-center justify-center gap-4 px-6 py-16 text-center">
        <h1 className="text-xl font-bold tracking-tight">ページが見つかりません</h1>
        <Button asChild variant="outline">
          <Link href="/matches">試合一覧へ</Link>
        </Button>
      </main>
    </>
  );
}
