"use client";

import { usePathname } from "next/navigation";
import { useCallback, useLayoutEffect, useRef } from "react";

const visible = "data-match-access-verified";
const restoring = "data-match-history-check";

export function MatchHistoryGuard() {
  const pathname = usePathname();
  const check = useRef<{ path: string; history: boolean; controller: AbortController } | null>(null);

  const verify = useCallback((history: boolean) => {
    const path = window.location.pathname;
    const root = document.documentElement;
    root.removeAttribute(visible);
    if (!history && check.current?.history && check.current.path === path) return;

    check.current?.controller.abort();
    const protectedPath = path === "/matches" || path.startsWith("/matches/");
    root.toggleAttribute(restoring, history && protectedPath);
    if (!protectedPath) {
      check.current = null;
      return;
    }

    const controller = new AbortController();
    check.current = { path, history, controller };
    const isCurrent = () => !controller.signal.aborted && window.location.pathname === path;
    void fetch("/api/access/check", { cache: "no-store", redirect: "error", signal: controller.signal })
      .then((response) => {
        if (!isCurrent()) return;
        if (response.status !== 204) {
          window.location.replace(!history && response.status === 401 ? "/login" : "/access");
        } else if (history) {
          // Re-read the page under the current session and match scope.
          window.location.reload();
        } else {
          check.current = null;
          root.setAttribute(visible, "");
        }
      })
      .catch(() => {
        if (isCurrent()) window.location.replace("/access");
      });
  }, []);

  useLayoutEffect(() => {
    const onPopState = () => verify(true);
    const onPageShow = (event: PageTransitionEvent) => {
      if (event.persisted) verify(true);
    };
    const onPageHide = () => {
      check.current?.controller.abort();
      check.current = null;
      // Hide the snapshot before the browser freezes it, including portal content.
      document.documentElement.removeAttribute(visible);
      document.documentElement.setAttribute(restoring, "");
    };
    window.addEventListener("popstate", onPopState, true);
    window.addEventListener("pageshow", onPageShow);
    window.addEventListener("pagehide", onPageHide);
    return () => {
      check.current?.controller.abort();
      check.current = null;
      window.removeEventListener("popstate", onPopState, true);
      window.removeEventListener("pageshow", onPageShow);
      window.removeEventListener("pagehide", onPageHide);
    };
  }, [verify]);

  useLayoutEffect(() => {
    verify(false);
  }, [pathname, verify]);

  return null;
}
