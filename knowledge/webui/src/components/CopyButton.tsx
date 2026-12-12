"use client";
import { useEffect, useRef, useState } from "react";
import { Icon } from "./Icon";

/**
 * Copies `text` to the clipboard. The result is announced: a browser that
 * refuses clipboard access shows the failure instead of pretending success.
 */
export function CopyButton({
  text,
  label,
  className = "",
  showLabel = false,
}: {
  text: string;
  /** What is copied, e.g. "ノードID"; used in the accessible name. */
  label: string;
  className?: string;
  showLabel?: boolean;
}) {
  const [state, setState] = useState<"idle" | "done" | "failed">("idle");
  const timer = useRef<ReturnType<typeof setTimeout>>();
  useEffect(() => () => clearTimeout(timer.current), []);
  async function copy() {
    clearTimeout(timer.current);
    try {
      await navigator.clipboard.writeText(text);
      setState("done");
    } catch {
      setState("failed");
    }
    timer.current = setTimeout(() => setState("idle"), 1800);
  }
  const status = state === "done" ? "コピーしました" : state === "failed" ? "コピーできません" : "";
  return (
    <span className="copy">
      <button
        type="button"
        className={`copy-button ${className}`}
        data-state={state}
        onClick={copy}
        aria-label={`${label}をコピー`}
        title={status || `${label}をコピー`}
      >
        <Icon name={state === "done" ? "check" : "copy"} size={14} />
        {showLabel && <span aria-hidden="true">{status || "コピー"}</span>}
      </button>
      <span className="visually-hidden" role="status">{status}</span>
    </span>
  );
}
