"use client";

import { memo, useMemo } from "react";

/**
 * Markup the server rendered and sanitized. React replaces the content
 * whenever it receives a new `{ __html }` object, which would drop focus,
 * text selection and element references (the summary contents track its
 * headings), so the same string keeps the same DOM.
 */
export const Html = memo(function Html({
  html,
  className,
  as: Tag = "div",
}: {
  html: string;
  className?: string;
  as?: "div" | "article";
}) {
  const inner = useMemo(() => ({ __html: html }), [html]);
  return <Tag className={className} dangerouslySetInnerHTML={inner} />;
});
