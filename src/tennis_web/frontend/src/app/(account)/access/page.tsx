import type { Metadata } from "next";
import Link from "next/link";
import { redirect } from "next/navigation";

import { withBackendFeedback } from "@/components/app/with-backend-feedback";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { currentAccess, requestAccess } from "@/lib/auth/access";
import { logOut } from "@/lib/auth/actions";
import { authRequired } from "@/lib/data/settings";

export const metadata: Metadata = { title: "アクセス状況" };

const messages = {
  "signed-out": ["ログインが必要です", "試合を閲覧するには Google アカウントでログインしてください。"],
  expired: ["再ログインしてください", "セッションが終了しました。アクセス状況は管理者にお問い合わせください。"],
  unrequested: ["アクセス申請", "管理者に、試合の閲覧を申請します。"],
  pending: ["承認待ち", "管理者が申請を確認しています。承認後に試合を閲覧できます。"],
  approved: ["承認済み", "閲覧できる試合をサイドバーの試合一覧から確認できます。"],
  stopped: ["アクセス停止中", "アクセスについては管理者にお問い合わせください。"],
} as const;

export default function AccessPage() {
  if (!authRequired()) redirect("/matches");
  return withBackendFeedback(renderAccess);
}

async function renderAccess() {
  const { status } = await currentAccess();
  const [title, description] = messages[status];
  return (
    <Card className="mx-4 my-10 max-w-md sm:mx-auto">
      <CardHeader>
        <CardTitle><h1>{title}</h1></CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-wrap gap-3">
        {status === "unrequested" && (
          <form action={async () => {
            "use server";
            if (!authRequired()) redirect("/matches");
            await requestAccess();
            redirect("/access");
          }}>
            <Button type="submit">アクセスを申請</Button>
          </form>
        )}
        {status === "approved" && <Button asChild><Link href="/matches">試合を見る</Link></Button>}
        {status !== "signed-out" && (
          <form action={logOut}>
            <Button type="submit" variant="outline">ログアウト</Button>
          </form>
        )}
        {(status === "signed-out" || status === "expired") && <Button asChild><Link href="/login">ログインへ</Link></Button>}
      </CardContent>
    </Card>
  );
}
