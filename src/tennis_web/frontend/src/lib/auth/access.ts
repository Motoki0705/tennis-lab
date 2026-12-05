import "server-only";

import { io } from "next/cache";
import { redirect } from "next/navigation";
import { cache } from "react";

import { auth } from "@/auth";
import { fetchBackend, readBackend } from "@/lib/data/backend";

type Account = {
  id: string;
  status: "pending" | "approved" | "stopped";
  role: "player" | "admin";
};

const requireGoogle = cache(async () => {
  // Auth.js generates fresh cryptographic values even during a session read.
  await io();
  const google = (await auth())?.google;
  if (!google) redirect("/login");
  return google;
});

export const currentAccount = cache(async () => {
  const google = await requireGoogle();
  const response = await fetchBackend("/v0/account", { aud: "tennis-web-google", ...google });
  return response.status === 404 ? null : readBackend<Account>(response);
});

export async function requestAccess() {
  const google = await requireGoogle();
  const response = await fetchBackend("/v0/account/requests", { aud: "tennis-web-google", ...google }, "POST");
  await readBackend<Account>(response);
}

export async function requireApprovedAccount() {
  const account = await currentAccount();
  if (account?.status !== "approved") redirect("/access");
  return { aud: "tennis-web-api", sub: account.id } as const;
}
