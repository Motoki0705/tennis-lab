import "server-only";

import NextAuth, { type Account, type Profile } from "next-auth";
import Google from "next-auth/providers/google";

import type { GoogleIdentity, GoogleSession } from "@/lib/auth/token";
import { fetchBackend, readBackend } from "@/lib/data/backend";

declare module "next-auth" {
  interface Session {
    google?: GoogleSession;
  }
}

function verifiedIdentity(account: Account | null | undefined, profile?: Profile): GoogleIdentity | undefined {
  if (
    account?.provider !== "google" ||
    typeof profile?.sub !== "string" ||
    !profile.sub ||
    profile.sub !== account.providerAccountId ||
    profile.sub.length > 255 ||
    profile.email_verified !== true ||
    typeof profile.email !== "string" ||
    !profile.email ||
    profile.email.length > 254
  ) return undefined;
  const name = typeof profile.name === "string" && profile.name.length <= 200 ? profile.name : null;
  return { sub: profile.sub, email: profile.email, name };
}

export const { handlers, auth, signIn, signOut } = NextAuth({
  providers: [Google],
  pages: { signIn: "/login", error: "/login" },
  session: { strategy: "jwt" },
  callbacks: {
    signIn: ({ account, profile }) => verifiedIdentity(account, profile) !== undefined,
    async jwt({ token, account, profile }) {
      if (account) {
        const google = verifiedIdentity(account, profile);
        if (!google) return null;
        const response = await fetchBackend("/v0/sessions", { aud: "tennis-web-google-login", sub: google.sub }, "POST");
        const session = await readBackend<{ id: string }>(response);
        token.google = { ...google, sid: session.id };
      }
      return token;
    },
    session({ session, token }) {
      // This claim is written from the verified provider profile at sign-in.
      return { ...session, google: token.google as GoogleSession | undefined };
    },
  },
});
