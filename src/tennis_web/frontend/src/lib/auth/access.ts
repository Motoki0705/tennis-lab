import "server-only";

import { io } from "next/cache";
import { redirect } from "next/navigation";
import { cache } from "react";

import { auth, signOut } from "@/auth";
import { backend, BackendFailure, readBackend } from "@/lib/data/backend";
import type { ServerIdentity } from "./token";

const currentSession = cache(async () => {
  // Auth.js generates fresh cryptographic values even during a session read.
  await io();
  const google = (await auth())?.google;
  return google && typeof google.sid === "string" ? google : null;
});

export const currentAccess = cache(async () => {
  const google = await currentSession();
  if (!google) return { status: "signed-out" } as const;
  const result = await backend({ aud: "tennis-web-google", ...google }).GET("/v0/account");
  if (result.response.status === 401) return { status: "expired" } as const;
  if (result.response.status === 404) return { status: "unrequested" } as const;
  const account = readBackend(result);
  if (account.status === "approved") {
    return { status: "approved", accountId: account.id, sid: google.sid, displayName: google.name ?? google.email } as const;
  }
  return { status: account.status } as const;
});

export async function requestAccess() {
  const google = await currentSession();
  if (!google) redirect("/login");
  const result = await backend({ aud: "tennis-web-google", ...google }).POST("/v0/account/requests");
  if (result.response.status === 401) redirect("/access");
  readBackend(result);
}

export async function requireApprovedAccess() {
  const access = await currentAccess();
  if (access.status === "signed-out") redirect("/login");
  if (access.status !== "approved") redirect("/access");
  return access;
}

type ApprovedAccess = Awaited<ReturnType<typeof requireApprovedAccess>>;

export function accountIdentity(access: ApprovedAccess): ServerIdentity {
  return { aud: "tennis-web-api", sub: access.accountId, sid: access.sid };
}

export async function requireApprovedAccount() {
  return accountIdentity(await requireApprovedAccess());
}

export const matchBackend = cache(async () => backend(await requireApprovedAccount()));

/** The cookie is cleared only after the session is revoked: a copy of it must not keep working after a log out. */
export async function revokeAndSignOut(): Promise<never> {
  const google = await currentSession();
  if (google) {
    const { response } = await backend({ aud: "tennis-web-google", ...google }).DELETE("/v0/session");
    if (response.status !== 204) throw new BackendFailure("failed");
  }
  await signOut({ redirectTo: "/login" });
  throw new Error("Signing out did not redirect.");
}
