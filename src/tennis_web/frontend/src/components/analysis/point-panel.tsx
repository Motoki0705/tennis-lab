"use client";

import { ChevronLeft, ChevronRight, List, X } from "lucide-react";
import { Dialog } from "radix-ui";
import { useEffect, useRef } from "react";

import { Button } from "@/components/ui/button";
import type { AnalysisPage, PointView } from "@/lib/analysis/page-model";

import type { DrawerItem, DrawerList, DrawerTarget } from "./drawer-state";
import { PointDetail } from "./point-detail";

export interface PanelView {
  /** The point in the URL, or null for the list (or a closed panel). */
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
    detail: [point.context, shot ? `${shot.index}球目 ${shot.label}・${shot.result}` : point.causeLabel].join(" · "),
  };
}

/**
 * The panel over the page's text. It shows a point (its shots and its video)
 * while the stage plays it back, or a list of points and shots to open; from a
 * point opened in a list, the previous and next items are one press away. The
 * page behind it stays usable, so the stage can be turned and played.
 */
export function PointPanel({ page, view, container, covered, nowShotId, onOpen, onClose }: {
  page: AnalysisPage;
  view: PanelView;
  /**
   * The page frame: it holds the sizes the panel is placed with, and keeps the
   * panel inside `data-protected-match`, which hides it while access is checked.
   */
  container: HTMLElement | null;
  /** The stage lies over the whole page: the panel is out of sight until that ends, as under a stage that fills the screen. */
  covered: boolean;
  /** The shot the stage is playing: null before the first contact, undefined while it plays nothing. */
  nowShotId: string | null | undefined;
  onOpen: (target: DrawerTarget) => void;
  onClose: () => void;
}) {
  const returnFocus = useRef<HTMLElement | null>(null);
  const points = new Map(page.points.map((point) => [point.id, point]));
  const open = view.point !== null || (view.list !== null && view.listOpen);
  const point = view.point ? points.get(view.point.id) : undefined;
  const items = view.list?.items ?? [];
  const at = view.point ? items.findIndex(({ pointId, shotId }) => pointId === view.point!.id && (shotId ?? null) === view.point!.shotId) : -1;
  // A shot chosen inside the point is not an item of the list; the point still is.
  const place = at >= 0 ? at : view.point ? items.findIndex(({ pointId }) => pointId === view.point!.id) : -1;
  const step = (offset: number) => {
    const item = items[place + offset];
    if (item) onOpen({ kind: "point", pointId: item.pointId, shotId: item.shotId, list: view.list! });
  };
  const title = useRef<HTMLHeadingElement>(null);
  const pointId = view.point?.id ?? null;
  useEffect(() => {
    // The pressed control may have gone with its list, or be the last step and disabled now: reading goes on from the title.
    const on = document.activeElement;
    if (!covered && document.fullscreenElement === null && (on === null || on === document.body || on.matches(":disabled"))) title.current?.focus({ preventScroll: true });
  }, [open, pointId, place, covered]);

  return (
    <Dialog.Root open={open} onOpenChange={(next) => { if (!next) onClose(); }} modal={false}>
      <Dialog.Portal container={container}>
        <Dialog.Content
          inert={covered}
          onInteractOutside={(event) => event.preventDefault()}
          onOpenAutoFocus={(event) => {
            // Focus is still on the control that opened the panel; it gets the focus back on close.
            returnFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
            if (covered || document.fullscreenElement !== null) event.preventDefault();
          }}
          onCloseAutoFocus={(event) => {
            const target = returnFocus.current;
            returnFocus.current = null;
            if (target?.isConnected) {
              event.preventDefault();
              target.focus({ preventScroll: true });
            }
          }}
          className="fixed inset-x-0 top-[calc(var(--bar-h)+var(--stage-h))] bottom-0 z-40 flex flex-col border-t bg-popover text-popover-foreground outline-none data-open:animate-in data-open:duration-200 data-open:fade-in-0 data-open:slide-in-from-bottom-6 data-closed:animate-out data-closed:duration-150 data-closed:fade-out-0 motion-reduce:animate-none wide:right-0 wide:left-auto wide:w-(--panel-w) wide:border-t-0 wide:border-l wide:data-open:slide-in-from-bottom-0 wide:data-open:slide-in-from-right-6"
          data-testid="point-drawer"
        >
          <div className="flex items-start gap-2 border-b px-4 py-2.5">
            <div className="min-w-0 flex-1">
              <Dialog.Title ref={title} tabIndex={-1} className="text-lg leading-tight font-semibold outline-none">
                {view.point ? (point ? `ポイント ${point.index}` : "ポイントが見つかりません") : view.list?.title}
              </Dialog.Title>
              <Dialog.Description className="truncate text-xs text-muted-foreground">
                {view.point ? (point ? point.context : "指定されたポイントはこの試合にありません。") : `${items.length}件。選ぶと3Dと映像で見られます。`}
              </Dialog.Description>
            </div>
            <Dialog.Close asChild>
              <Button variant="ghost" size="icon-lg" aria-label="閉じる"><X aria-hidden /></Button>
            </Dialog.Close>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 py-3">
            {view.point ? (
              point && (
                <PointDetail key={point.id} matchId={page.match.id} point={point} shotId={nowShotId === undefined ? view.point.shotId : nowShotId}
                  onShot={(shotId) => onOpen({ kind: "point", pointId: point.id, shotId, list: view.list ?? undefined })} />
              )
            ) : (
              <ol className="flex flex-col gap-1.5" aria-label={view.list?.title}>
                {items.map((item) => {
                  const label = itemLabel(item, points.get(item.pointId));
                  return (
                    <li key={`${item.pointId}:${item.shotId}`}>
                      <button
                        type="button"
                        onClick={() => onOpen({ kind: "point", pointId: item.pointId, shotId: item.shotId, list: view.list! })}
                        className="flex min-h-11 w-full flex-col rounded-xl bg-white/4 px-3 py-2 text-left outline-none hover:bg-white/8 focus-visible:ring-3 focus-visible:ring-ring/50"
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
            <nav aria-label="前後のポイント" className="grid grid-cols-[1fr_auto_1fr] gap-2 border-t px-4 py-2.5">
              <Button variant="outline" className="min-h-11" disabled={place <= 0} onClick={() => step(-1)}>
                <ChevronLeft aria-hidden /> 前へ
              </Button>
              <Button variant="ghost" className="min-h-11" onClick={() => onOpen({ kind: "list", list: view.list! })}>
                <List aria-hidden /> 一覧{place >= 0 && <span className="font-numeric text-xs text-muted-foreground">{place + 1}/{items.length}</span>}
              </Button>
              <Button variant="outline" className="min-h-11" disabled={place < 0 || place >= items.length - 1} onClick={() => step(1)}>
                次へ <ChevronRight aria-hidden />
              </Button>
            </nav>
          )}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
