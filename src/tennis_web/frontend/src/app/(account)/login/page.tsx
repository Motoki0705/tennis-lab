import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { signIn } from "@/auth";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { authRequired } from "@/lib/data/settings";

export const metadata: Metadata = { title: "ログイン" };

export default async function LoginPage({ searchParams }: PageProps<"/login">) {
  if (!authRequired()) redirect("/matches");
  const { error } = await searchParams;
  return (
    <Card className="mx-4 my-10 max-w-md sm:mx-auto">
      <CardHeader>
        <CardTitle><h1>ログイン</h1></CardTitle>
        <CardDescription>試合の閲覧には Google アカウントと管理者の承認が必要です。</CardDescription>
      </CardHeader>
      <CardContent>
        {error && <p role="alert" className="mb-4 text-sm text-destructive">ログインできませんでした。もう一度お試しください。</p>}
        <form action={async () => {
          "use server";
          if (!authRequired()) redirect("/matches");
          await signIn("google", { redirectTo: "/matches" });
        }}>
          <Button type="submit">Google でログイン</Button>
        </form>
        <p className="mt-4 text-sm text-muted-foreground">
          <a className="underline underline-offset-4" href="https://tennis-lab.net/privacy">プライバシーポリシー</a>
        </p>
      </CardContent>
    </Card>
  );
}
