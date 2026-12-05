import Link from "next/link";

import { authRequired } from "@/lib/data/settings";
import { BrandMark } from "./brand";

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b border-border/70 bg-background/85 backdrop-blur supports-[backdrop-filter]:bg-background/70">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4 sm:px-6">
        <Link href="/matches" className="flex items-center gap-2 font-semibold tracking-tight">
          <BrandMark />
        </Link>
        <nav className="flex items-center gap-1 text-sm">
          <Link href="/matches" className="rounded-md px-3 py-1.5 text-muted-foreground hover:bg-muted hover:text-foreground">
            試合
          </Link>
          {authRequired() && (
            <Link href="/access" className="rounded-md px-3 py-1.5 text-muted-foreground hover:bg-muted hover:text-foreground">
              アクセス状況
            </Link>
          )}
        </nav>
      </div>
    </header>
  );
}
