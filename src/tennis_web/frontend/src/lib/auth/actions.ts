"use server";

import { redirect } from "next/navigation";

import { revokeAndSignOut } from "@/lib/auth/access";
import { authRequired } from "@/lib/data/settings";

export async function logOut() {
  if (!authRequired()) redirect("/matches");
  await revokeAndSignOut();
}
