import { readFileSync } from "node:fs";
import { join } from "node:path";

import type { Metadata } from "next";
import Link from "next/link";

import { parseAttribution } from "@/lib/attribution";

export const metadata: Metadata = {
  title: "Credits · Tennis Lab",
};

// Read at build time from the notice that ships next to the rally asset.
const NOTICE_PATH = "scene/ATTRIBUTION.txt";
const attribution = parseAttribution(readFileSync(join(process.cwd(), "public", NOTICE_PATH), "utf8"));

export default function Credits() {
  return (
    <main className="mx-auto min-h-svh max-w-2xl px-5 py-10 sm:px-10 sm:py-16">
      <Link
        href="/"
        className="font-mono text-[11px] tracking-[0.04em] text-white/50 transition-colors hover:text-white/80 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--ball)]"
      >
        ← Tennis Lab
      </Link>
      <h1 className="mt-10 text-2xl font-medium tracking-[-0.01em] text-white/90">Credits</h1>
      <section lang="en" className="mt-6 space-y-5 text-[14px] leading-relaxed text-white/70">
        <h2 className="text-[13px] font-medium text-white/80">{attribution.title}</h2>
        {attribution.blocks.map((block, index) =>
          block.kind === "prose" ? (
            <p key={index}>{block.text}</p>
          ) : (
            <ul key={index} className="space-y-1">
              {block.links.map((link) => (
                <li key={link.href}>
                  {link.label}:{" "}
                  <a href={link.href} className="break-all text-white/85 underline decoration-white/30 underline-offset-4 hover:decoration-white/70">
                    {link.href}
                  </a>
                </li>
              ))}
            </ul>
          ),
        )}
        <p className="pt-2 font-mono text-[11px] text-white/45">
          Plain text:{" "}
          <a href={`/${NOTICE_PATH}`} className="underline decoration-white/30 underline-offset-4 hover:decoration-white/70">
            /{NOTICE_PATH}
          </a>
        </p>
      </section>
    </main>
  );
}
