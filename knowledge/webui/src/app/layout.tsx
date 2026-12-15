import type { Metadata, Viewport } from "next";
import { THEME_BOOTSTRAP } from "@/lib/theme";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/shell.css";
import "./styles/filters.css";
import "./styles/timeline.css";
import "./styles/detail.css";
import "./styles/graph.css";
import "./styles/papers.css";
import "./styles/citations.css";
import "./styles/summary.css";
import "./styles/compare.css";

export const metadata: Metadata = {
  title: "研究ライブラリ — tennis-lab",
  description: "tennis-lab の実験・論文・引用を辿る研究ライブラリ",
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: dark)", color: "#0b1117" },
    { media: "(prefers-color-scheme: light)", color: "#f3f5f8" },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    // The theme attribute is set before paint by the script below, so the
    // server markup intentionally differs from the first client render.
    <html lang="ja" data-theme="dark" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_BOOTSTRAP }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
