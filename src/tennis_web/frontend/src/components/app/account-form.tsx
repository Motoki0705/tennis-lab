"use client";

import { type ReactNode, useActionState } from "react";

import { logOut } from "@/lib/auth/actions";

/**
 * A form around an account action (log out, request access). An action that
 * reached its end redirects; one that could not reach the API answers false,
 * and the form stays with `failure` so the person knows nothing was changed.
 */
export function AccountForm({ action, failure, children }: { action: () => Promise<boolean>; failure: string; children: ReactNode }) {
  const [done, submit] = useActionState(action, true);
  return (
    <form action={submit} className="flex flex-col gap-2">
      {children}
      {!done && <p role="alert" className="text-sm text-destructive">{failure}</p>}
    </form>
  );
}

export function LogOutForm({ children }: { children: ReactNode }) {
  return (
    <AccountForm action={logOut} failure="ログアウトできませんでした。ログインしたままです。時間をおいてもう一度お試しください。">
      {children}
    </AccountForm>
  );
}
