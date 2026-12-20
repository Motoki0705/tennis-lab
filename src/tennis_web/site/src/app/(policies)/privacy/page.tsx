import type { Metadata } from "next";

export const metadata: Metadata = { title: "プライバシーポリシー · Tennis Lab" };

const contact = process.env.TENNIS_WEB_CONTACT_EMAIL?.trim();
if (contact && !/^[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}$/i.test(contact)) {
  throw new Error("TENNIS_WEB_CONTACT_EMAIL must be an email address.");
}

export default function PrivacyPage() {
  return (
    <>
      <h1>プライバシーポリシー</h1>
      <p>Tennis Lab は、招待した選手が試合の記録と分析を振り返るために Tennis Web を運営します。</p>

      <h2>Google ログインと閲覧申請</h2>
      <p>
        Google ログイン時に、アカウント識別子、確認済みのメールアドレス、表示名などの基本プロフィールを受け取ります。
        アカウント識別子とセッション情報はログイン状態の確認に使います。閲覧を申請すると、アカウント識別子、メールアドレス、表示名と申請の記録を保存し、運営者が本人と閲覧範囲を確認するために使います。
        Google のアカウント情報は、ログイン、申請の管理、閲覧権限の確認に使います。
      </p>

      <h2>保存と処理</h2>
      <p>
        ログイン用の Cookie を使用します。アプリのセッションは最長30日間有効で、ログアウトや運営者による停止で失効します。
        申請、承認、閲覧権限の記録は利用者の管理に用いる間、運営者が管理するデータベースに保存します。
        Google はログインを提供し、Vercel はサイトとアプリを配信し、Cloudflare はアプリから API への通信を中継します。
        これらのサービスは、それぞれの機能を提供するために必要な通信情報を処理します。
      </p>

      <h2>登録情報の照会と削除</h2>
      <p>登録内容の確認、訂正、削除を希望する場合は、ログインに使用したアドレスを添えて運営者にご連絡ください。</p>
      {contact && <p>問い合わせ先 <a href={`mailto:${contact}`}>{contact}</a></p>}
    </>
  );
}
