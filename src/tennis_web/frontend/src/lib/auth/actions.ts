"use server";

import { redirect } from "next/navigation";

import { requestAccess, revokeAndSignOut } from "@/lib/auth/access";
import { BackendFailure } from "@/lib/data/backend";
import { authRequired } from "@/lib/data/settings";

/** Runs an account change that ends in a redirect; false when the API did not make it. */
async function changed(change: () => Promise<never>): Promise<boolean> {
  try {
    return await change();
  } catch (error) {
    if (!(error instanceof BackendFailure)) throw error;
    return false;
  }
}

export async function logOut(): Promise<boolean> {
  if (!authRequired()) redirect("/matches");
  return changed(revokeAndSignOut);
}

export async function sendAccessRequest(): Promise<boolean> {
  if (!authRequired()) redirect("/matches");
  return changed(async () => {
    await requestAccess();
    redirect("/access");
  });
}
