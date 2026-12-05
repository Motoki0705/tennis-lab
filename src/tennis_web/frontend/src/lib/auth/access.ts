import "server-only";

import { io } from "next/cache";
import { redirect } from "next/navigation";
import { cache } from "react";

import { auth, signOut } from "@/auth";
import { fetchBackend, readBackend } from "@/lib/data/backend";

type Account = {
  id: string;
  status: "pending" | "approved" | "stopped";
  role: "player" | "admin";
};

const currentSession = cache(async () => {
  // Auth.js generates fresh cryptographic values even during a session read.
  await io();
  const google = (await auth())?.google;
  return google && typeof google.sid === "string" ? google : null;
});

export const currentAccess = cache(async () => {
  const google = await currentSession();
  if (!google) return { status: "signed-out" } as const;
  const response = await fetchBackend("/v0/account", { aud: "tennis-web-google", ...google });
  if (response.status === 401) return { status: "expired" } as const;
  if (response.status === 404) return { status: "unrequested" } as const;
  const account = await readBackend<Account>(response);
  if (account.status === "approved") {
    return { status: "approved", accountId: account.id, sid: google.sid, displayName: google.name ?? google.email } as const;
  }
  return { status: account.status } as const;
});

export async function requestAccess() {
  const google = await currentSession();
  if (!google) redirect("/login");
  const response = await fetchBackend("/v0/account/requests", { aud: "tennis-web-google", ...google }, "POST");
  if (response.status === 401) redirect("/access");
  await readBackend<Account>(response);
}

export async function requireApprovedAccess() {
  const access = await currentAccess();
  if (access.status === "signed-out") redirect("/login");
  if (access.status !== "approved") redirect("/access");
  return access;
}

export async function requireApprovedAccount() {
  const access = await requireApprovedAccess();
  return { aud: "tennis-web-api", sub: access.accountId, sid: access.sid } as const;
}

export async function revokeAndSignOut() {
  const google = await currentSession();
  if (google) {
    const response = await fetchBackend("/v0/session", { aud: "tennis-web-google", ...google }, "DELETE");
    if (response.status !== 204) throw new Error("Tennis Web could not revoke the session.");
  }
  await signOut({ redirectTo: "/login" });
}
