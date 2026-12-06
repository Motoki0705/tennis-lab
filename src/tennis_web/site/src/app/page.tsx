import Link from "next/link";

import { HeroStage } from "@/components/hero/hero-stage";
import { parseAppUrl } from "@/lib/app-url";

// Read at build time and written into the static HTML.
const APP_URL = parseAppUrl(process.env.NEXT_PUBLIC_TENNIS_WEB_APP_URL);

function ArrowUpRight() {
  return (
    <svg aria-hidden="true" viewBox="0 0 16 16" className="size-3.5" fill="none" stroke="currentColor" strokeWidth="1.5">
      <path d="M5 11 11 5M6 5h5v5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function Mark() {
  return (
    <svg aria-hidden="true" viewBox="0 0 20 20" className="size-5" fill="none">
      <circle cx="10" cy="10" r="7.25" stroke="currentColor" strokeOpacity="0.55" strokeWidth="1.2" />
      <path d="M3.4 7.2c3.1 1.9 10.1 1.9 13.2 0M3.4 12.8c3.1-1.9 10.1-1.9 13.2 0" stroke="currentColor" strokeOpacity="0.55" strokeWidth="1.2" />
      <circle cx="14.6" cy="5.4" r="1.6" fill="var(--ball)" />
    </svg>
  );
}

export default function Home() {
  return (
    <main className="hero relative isolate h-svh min-h-[560px] overflow-hidden">
      <div className="hero-backdrop absolute inset-0 -z-10" />
      <HeroStage />
      <div className="hero-scrim pointer-events-none absolute inset-0" />

      <header className="intro intro-1 absolute inset-x-0 top-0 z-10 flex items-center justify-between px-5 py-5 sm:px-10 sm:py-7">
        <span className="flex items-center gap-2.5 font-sans text-[15px] font-medium tracking-[-0.01em] text-white/90">
          <Mark />
          Tennis Lab
        </span>
        <a
          href={APP_URL}
          className="group inline-flex h-9 items-center gap-1.5 rounded-full border border-white/15 bg-white/[0.06] pr-3.5 pl-4 text-[13px] font-medium text-white/90 backdrop-blur-md transition-colors hover:border-white/30 hover:bg-white/[0.12] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--ball)]"
        >
          アプリを開く
          <span className="transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 motion-reduce:transition-none">
            <ArrowUpRight />
          </span>
        </a>
      </header>

      <div className="absolute inset-x-0 bottom-0 z-10 flex flex-col gap-5 px-5 pb-10 sm:px-10 sm:pb-14 md:flex-row md:items-end md:justify-between">
        <h1 className="intro intro-2 max-w-[13em] text-[clamp(2rem,4.6vw,4.25rem)] leading-[1.18] font-medium tracking-[-0.02em] text-white/95 [word-break:keep-all]">
          映像から、
          <wbr />
          試合を3Dで読み解く。
        </h1>
        <div className="intro intro-3 flex flex-wrap items-center gap-x-4 gap-y-2 font-mono text-[11px] tracking-[0.04em]">
          <p className="flex items-center gap-2 text-white/50">
            <span aria-hidden="true" className="size-1.5 rounded-full bg-[var(--ball)]" />
            実際のラリーを、4台のカメラから3Dで再構成
          </p>
          <Link
            href="/credits"
            className="text-white/35 underline decoration-white/20 underline-offset-4 transition-colors hover:text-white/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--ball)]"
          >
            Credits
          </Link>
          <Link href="/privacy" className="text-white/55 underline underline-offset-4 hover:text-white/80">
            プライバシー
          </Link>
          <Link href="/terms" className="text-white/55 underline underline-offset-4 hover:text-white/80">
            利用条件
          </Link>
        </div>
      </div>
    </main>
  );
}
