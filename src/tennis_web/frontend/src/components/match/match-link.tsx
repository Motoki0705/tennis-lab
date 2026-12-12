"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import type { ComponentProps } from "react";

/** Retain an explicit strict selection only on links within the open match. */
export function useMatchHref() {
  const strict = useSearchParams()?.get("estimationMode") === "strict";
  return (href: string) => strict ? `${href}${href.includes("?") ? "&" : "?"}estimationMode=strict` : href;
}

export function MatchLink({ href, ...props }: Omit<ComponentProps<typeof Link>, "href"> & { href: string }) {
  const matchHref = useMatchHref();
  return <Link href={matchHref(href)} {...props} />;
}
