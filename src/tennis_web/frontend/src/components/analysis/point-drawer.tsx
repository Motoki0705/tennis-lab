"use client";

import { ChevronLeft, ChevronRight, List, X } from "lucide-react";
import { useRef, useSyncExternalStore } from "react";

import { Button } from "@/components/ui/button";
import { Sheet, SheetClose, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import type { AnalysisPage, PointView } from "@/lib/analysis/page-model";
import { cn } from "@/lib/utils";
import type { DrawerItem, DrawerList, DrawerTarget } from "./drawer-state";
import { PointDetail } from "./point-detail";

/** Tailwind `lg`: the drawer comes from the right; below it, from the bottom. */
const DESKTOP = "(min-width: 64rem)";

function subscribeDesktop(callback: () => void) {
  const query = window.matchMedia(DESKTOP);
  query.addEventListener("change", callback);
  return () => query.removeEventListener("change", callback);
}

function useDesktop(): boolean {
  return useSyncExternalStore(subscribeDesktop, () => window.matchMedia(DESKTOP).matches, () => false);
}

export interface DrawerView {
  /** The point in the URL, or null for the list (or a closed drawer). */
  point: { id: string; shotId: string | null } | null;
  list: DrawerList | null;
  /** The list is shown on its own (no point selected). */
  listOpen: boolean;
}

function itemLabel(item: DrawerItem, point: PointView | undefined): { title: string; detail: string } {
  if (!point) return { title: "見つからないポイント", detail: item.pointId };
  const shot = item.shotId === null ? undefined : point.shots.find(({ id }) => id === item.shotId);
  return {
    title: `ポイント ${point.index}`,
    detail: [point.context, shot ? `${shot.index}球目 ${shot.label}・${shot.result.text}` : point.causeLabel].join(" · "),
  };
}

/**
 * The one video drawer of the page. It shows a point (with a shot
 * highlighted) or a list of points and shots to open; from a point opened in
 * a list, the previous and next items of that list are one press away.
 */
export function PointDrawer({ page, view, protectedContent, onOpen, onClose }: {
  page: AnalysisPage;
  view: DrawerView;
  protectedContent: boolean;
  onOpen: (target: DrawerTarget) => void;
  onClose: () => void;
}) {
  const desktop = useDesktop();
  const returnFocus = useRef<HTMLElement | null>(null);
  const points = new Map(page.points.map((point) => [point.id, point]));
  const open = view.point !== null || (view.list !== null && view.listOpen);
  const point = view.point ? points.get(view.point.id) : undefined;
  const items = view.list?.items ?? [];
  const at = view.point ? items.findIndex(({ pointId, shotId }) => pointId === view.point!.id && (shotId ?? null) === view.point!.shotId) : -1;
  const step = (offset: number) => {
    const item = items[at + offset];
    if (item) onOpen({ kind: "point", pointId: item.pointId, shotId: item.shotId, list: view.list! });
  };

  return (
    <Sheet open={open} onOpenChange={(next) => { if (!next) onClose(); }}>
      <SheetContent
        side={desktop ? "right" : "bottom"}
        showCloseButton={false}
        data-protected-match={protectedContent ? "" : undefined}
        onOpenAutoFocus={() => {
          // Focus is still on the control that opened the drawer; it gets the focus back on close.
          returnFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
        }}
        onCloseAutoFocus={(event) => {
          const target = returnFocus.current;
          returnFocus.current = null;
          if (target?.isConnected) {
            event.preventDefault();
            target.focus();
          }
        }}
        className={cn("gap-0 p-0", desktop ? "w-full sm:max-w-xl" : "h-[88svh] rounded-t-2xl")}
        data-testid="point-drawer"
      >
        <div className="flex items-start gap-2 border-b px-4 py-3">
          <div className="min-w-0 flex-1">
            <SheetTitle className="text-lg font-semibold">
              {view.point ? (point ? `ポイント ${point.index}` : "ポイントが見つかりません") : view.list?.title}
            </SheetTitle>
            <SheetDescription className="truncate text-xs">
              {view.point ? (point ? point.context : "指定されたポイントはこの試合にありません。") : `${items.length}件。選ぶと映像を開きます。`}
            </SheetDescription>
          </div>
          <SheetClose asChild>
            <Button variant="ghost" size="icon-lg" aria-label="閉じる"><X aria-hidden /></Button>
          </SheetClose>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
          {view.point ? (
            point && <PointDetail key={`${point.id}:${view.point.shotId}`} matchId={page.match.id} point={point} shotId={view.point.shotId} />
          ) : (
            <ol className="flex flex-col gap-1.5" aria-label={view.list?.title}>
              {items.map((item) => {
                const label = itemLabel(item, points.get(item.pointId));
                return (
                  <li key={`${item.pointId}:${item.shotId}`}>
                    <button
                      type="button"
                      onClick={() => onOpen({ kind: "point", pointId: item.pointId, shotId: item.shotId, list: view.list! })}
                      className="flex min-h-11 w-full flex-col rounded-xl border bg-card px-3 py-2 text-left outline-none hover:border-primary/30 focus-visible:ring-3 focus-visible:ring-ring/50"
                    >
                      <span className="text-sm font-medium">{label.title}</span>
                      <span className="truncate text-xs text-muted-foreground">{label.detail}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
          )}
        </div>
        {view.point && view.list && (
          <nav aria-label="前後のポイント" className="grid grid-cols-[1fr_auto_1fr] gap-2 border-t px-4 py-3">
            <Button variant="outline" className="min-h-11" disabled={at <= 0} onClick={() => step(-1)}>
              <ChevronLeft aria-hidden /> 前へ
            </Button>
            <Button variant="ghost" className="min-h-11" onClick={() => onOpen({ kind: "list", list: view.list! })}>
              <List aria-hidden /> 一覧{at >= 0 && <span className="font-numeric text-xs text-muted-foreground">{at + 1}/{items.length}</span>}
            </Button>
            <Button variant="outline" className="min-h-11" disabled={at < 0 || at >= items.length - 1} onClick={() => step(1)}>
              次へ <ChevronRight aria-hidden />
            </Button>
          </nav>
        )}
      </SheetContent>
    </Sheet>
  );
}
