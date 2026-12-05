"use client";

import { Menu, X } from "lucide-react";
import Link from "next/link";
import { createContext, use, useEffect, useMemo, useState, type MouseEvent, type ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { Sheet, SheetClose, SheetContent, SheetDescription, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { BrandMark } from "./brand";

type AppShellControls = { openSidebar: () => void };

const AppShellContext = createContext<AppShellControls | null>(null);

export function useAppShell(): AppShellControls {
  const shell = use(AppShellContext);
  if (!shell) throw new Error("useAppShell must be used inside AppShell.");
  return shell;
}

/** Tailwind `lg`: the sidebar is always shown from this width. */
const DESKTOP = "(min-width: 64rem)";

/**
 * Sidebar on the left and the selected screen on the right. Below `lg` the
 * same sidebar opens as a sheet from the menu button and closes once a link in
 * it is chosen.
 */
export function AppShell({ sidebar, protectedContent, children }: {
  sidebar: ReactNode;
  /** Hide the sheet with the rest of the protected screen until access is confirmed. */
  protectedContent: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const controls = useMemo(() => ({ openSidebar: () => setOpen(true) }), []);

  useEffect(() => {
    const desktop = window.matchMedia(DESKTOP);
    const closeOnDesktop = (event: MediaQueryListEvent) => {
      if (event.matches) setOpen(false);
    };
    desktop.addEventListener("change", closeOnDesktop);
    return () => desktop.removeEventListener("change", closeOnDesktop);
  }, []);

  const closeOnLink = (event: MouseEvent<HTMLElement>) => {
    if (event.target instanceof Element && event.target.closest("a[href]")) setOpen(false);
  };

  return (
    <AppShellContext value={controls}>
      <Sheet open={open} onOpenChange={setOpen}>
        <div className="flex min-h-svh w-full">
          <div className="hidden w-72 shrink-0 border-r border-sidebar-border bg-sidebar text-sidebar-foreground lg:block">
            <aside className="sticky top-0 flex h-svh flex-col">{sidebar}</aside>
          </div>
          <div className="flex min-w-0 flex-1 flex-col">
            <header className="sticky top-0 z-30 flex h-14 items-center gap-1 border-b border-border/70 bg-background/85 px-2 backdrop-blur supports-[backdrop-filter]:bg-background/70 lg:hidden">
              <SheetTrigger asChild>
                <Button variant="ghost" size="icon-lg" aria-label="メニューを開く">
                  <Menu className="size-5" aria-hidden />
                </Button>
              </SheetTrigger>
              <Link href="/matches" className="flex items-center gap-2 rounded-md px-1 font-semibold tracking-tight">
                <BrandMark />
              </Link>
            </header>
            <main className="flex-1">{children}</main>
          </div>
        </div>
        <SheetContent
          side="left"
          showCloseButton={false}
          data-protected-match={protectedContent ? "" : undefined}
          onClick={closeOnLink}
          className="w-72 gap-0 border-sidebar-border bg-sidebar p-0 text-sidebar-foreground lg:hidden"
        >
          <SheetTitle className="sr-only">メニュー</SheetTitle>
          <SheetDescription className="sr-only">見る試合や機能を選びます。</SheetDescription>
          {sidebar}
          <SheetClose asChild>
            <Button variant="ghost" size="icon" className="absolute top-3 right-3" aria-label="メニューを閉じる">
              <X aria-hidden />
            </Button>
          </SheetClose>
        </SheetContent>
      </Sheet>
    </AppShellContext>
  );
}

/** Opens the sidebar sheet; only shown below `lg`, where the sidebar is hidden. */
export function OpenSidebarButton({ children }: { children: ReactNode }) {
  const { openSidebar } = useAppShell();
  return (
    <Button variant="outline" size="lg" className="lg:hidden" onClick={openSidebar}>
      <Menu aria-hidden />
      {children}
    </Button>
  );
}
