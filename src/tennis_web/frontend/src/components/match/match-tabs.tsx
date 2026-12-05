"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "motion/react";

import { cn } from "@/lib/utils";

const TABS = [
  { href: "", label: "まとめ" },
  { href: "/court", label: "コート分析" },
  { href: "/points", label: "ポイントと映像" },
] as const;

export function MatchTabs({ matchId }: { matchId: string }) {
  const pathname = usePathname();
  const base = `/matches/${matchId}`;
  return (
    <nav aria-label="試合の表示切り替え" className="-mx-4 overflow-x-auto px-4 sm:mx-0 sm:px-0">
      <ul className="flex w-fit gap-1 rounded-xl bg-muted p-1">
        {TABS.map((tab) => {
          const href = `${base}${tab.href}`;
          const active = pathname === href;
          return (
            <li key={tab.href} className="relative">
              {active && (
                <motion.span
                  layoutId="match-tab"
                  className="absolute inset-0 rounded-lg bg-card shadow-sm"
                  transition={{ type: "spring", bounce: 0.15, duration: 0.4 }}
                />
              )}
              <Link
                href={href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "relative block rounded-lg px-4 py-2 text-sm whitespace-nowrap transition-colors",
                  active ? "font-medium text-foreground" : "text-muted-foreground hover:text-foreground",
                )}
              >
                {tab.label}
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
