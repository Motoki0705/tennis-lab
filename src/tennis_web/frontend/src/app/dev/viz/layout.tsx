import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { SiteHeader } from "@/components/app/site-header";
import { LabNav } from "@/components/viz3d/lab/lab-nav";
import { requireApprovedAccount } from "@/lib/auth/access";
import { devPagesEnabled } from "@/lib/data/dev-pages";
import { authRequired, dataSourceKind } from "@/lib/data/settings";

export const metadata: Metadata = { title: "3D表示の部品（開発用）", robots: { index: false } };

export default async function VizLabLayout({ children }: LayoutProps<"/dev/viz">) {
  if (!devPagesEnabled(dataSourceKind())) notFound();
  if (authRequired()) await requireApprovedAccount();
  // A development page: the plain header, outside the app sidebar.
  return (
    <>
      <SiteHeader />
      <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-5 px-4 py-6 sm:px-6 sm:py-8">
        <div className="flex flex-col gap-2">
          <p className="text-xs font-medium tracking-wide text-muted-foreground">開発用の確認ページ・合成データ</p>
          <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">コートの3D表示の部品</h1>
          <p className="max-w-3xl text-sm text-muted-foreground">
            分析画面に組み込む前の部品を、合成データで見た目と操作を確かめるページです。デモ版のビルドだけで開き、実データを読む版では表示されません。
          </p>
        </div>
        <LabNav />
        {children}
      </main>
    </>
  );
}
