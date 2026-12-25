"use client";

import { type ReactNode, useActionState } from "react";

import { logOut } from "@/lib/auth/actions";

/**
 * A form around an account action (log out, request access). An action that
 * reached its end redirects. One without an answer from the API gives false: the
 * change may or may not have been made, so `failure` says only that it is not confirmed.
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
    <AccountForm action={logOut} failure="ログアウトを確認できませんでした。時間をおいてもう一度お試しください。">
      {children}
    </AccountForm>
  );
}
