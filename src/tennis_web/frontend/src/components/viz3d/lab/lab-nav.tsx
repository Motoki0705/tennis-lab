"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { cn } from "@/lib/utils";

const LINKS = [
  { href: "/dev/viz", label: "コートと視点" },
  { href: "/dev/viz/trajectories", label: "軌道" },
  { href: "/dev/viz/serve", label: "サーブ" },
  { href: "/dev/viz/positions", label: "位置" },
  { href: "/dev/viz/pose", label: "体の姿勢" },
] as const;

export function LabNav() {
  const pathname = usePathname();
  return (
    <nav aria-label="部品" className="-mx-1 flex gap-1 overflow-x-auto border-b px-1">
      {LINKS.map((link) => {
        const active = pathname === link.href;
        return (
          <Link
            key={link.href}
            href={link.href}
            aria-current={active ? "page" : undefined}
            className={cn(
              "shrink-0 border-b-2 px-3 py-2 text-sm font-medium transition-colors motion-reduce:transition-none",
              active ? "border-primary text-foreground" : "border-transparent text-muted-foreground hover:text-foreground",
            )}
          >
            {link.label}
          </Link>
        );
      })}
    </nav>
  );
}
