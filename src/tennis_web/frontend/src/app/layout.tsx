import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono, Noto_Sans_JP } from "next/font/google";
import { Suspense } from "react";

import { MatchHistoryGuard } from "@/components/app/match-history-guard";
import { MotionProvider } from "@/components/app/motion-provider";
import { SiteHeader } from "@/components/app/site-header";
import { TooltipProvider } from "@/components/ui/tooltip";
import { authRequired } from "@/lib/data/settings";
import "./globals.css";

const notoSansJp = Noto_Sans_JP({
  variable: "--font-noto-sans-jp",
  subsets: ["latin"],
  weight: ["400", "500", "700"],
});

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: { default: "Tennis Lab", template: "%s | Tennis Lab" },
  description: "試合の傾向と、次に取り組むことを選手に届ける分析サイト",
};

export const viewport: Viewport = {
  themeColor: "#2f6b5c",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="ja"
      className={`${notoSansJp.variable} ${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="flex min-h-full flex-col">
        {authRequired() && <Suspense fallback={null}><MatchHistoryGuard /></Suspense>}
        <MotionProvider>
          <TooltipProvider delayDuration={150}>
            <SiteHeader />
            <main className="flex-1">
              <Suspense fallback={<p className="mx-auto max-w-6xl px-4 py-8 text-sm">読み込み中…</p>}>
                {children}
              </Suspense>
            </main>
          </TooltipProvider>
        </MotionProvider>
      </body>
    </html>
  );
}
