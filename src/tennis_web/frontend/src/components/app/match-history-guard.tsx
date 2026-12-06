"use client";

import { usePathname } from "next/navigation";
import { useCallback, useLayoutEffect, useRef, useState } from "react";

import { BackendFeedback } from "./backend-feedback";

const visible = "data-match-access-verified";
const restoring = "data-match-history-check";

export function MatchHistoryGuard() {
  const pathname = usePathname();
  const check = useRef<{ path: string; history: boolean; controller: AbortController } | null>(null);
  const [failure, setFailure] = useState<{ path: string; issue: "unavailable" | "failed" } | null>(null);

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
    const showFailure = (issue: "unavailable" | "failed") => {
      root.removeAttribute(restoring);
      setFailure({ path, issue });
    };
    void fetch("/api/access/check", { cache: "no-store", redirect: "error", signal: controller.signal })
      .then((response) => {
        if (!isCurrent()) return;
        if (response.status === 401 || response.status === 403) {
          window.location.replace(!history && response.status === 401 ? "/login" : "/access");
        } else if (response.status !== 204) {
          showFailure(response.status === 503 ? "unavailable" : "failed");
        } else if (history) {
          // Re-read the page under the current session and match scope.
          window.location.reload();
        } else {
          check.current = null;
          setFailure(null);
          root.setAttribute(visible, "");
        }
      })
      .catch(() => {
        if (isCurrent()) showFailure("unavailable");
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

  return failure?.path === pathname ? <BackendFeedback issue={failure.issue} /> : null;
}
