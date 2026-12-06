import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "利用条件 · Tennis Lab" };

export default function TermsPage() {
  return (
    <>
      <h1>利用条件</h1>
      <p>Tennis Web は、招待した選手が自分の試合を振り返るためのサービスです。試合を閲覧するには、Google ログインと運営者による承認が必要です。</p>
      <p>他の選手を含む試合データは承認された範囲で利用してください。試合データを第三者に共有、転載する場合は、関係者の許可を得てください。</p>
      <p>分析には映像から推定した値が含まれます。確認方法や推定の内訳は、アプリの各指標で参照できます。</p>
      <p>ログインと閲覧申請で扱う情報は、<Link href="/privacy">プライバシーポリシー</Link>をご覧ください。</p>
    </>
  );
}
