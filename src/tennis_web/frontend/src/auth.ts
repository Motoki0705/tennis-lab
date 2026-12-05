import "server-only";

import NextAuth, { type Account, type Profile } from "next-auth";
import Google from "next-auth/providers/google";

import type { GoogleIdentity } from "@/lib/auth/token";

declare module "next-auth" {
  interface Session {
    google?: GoogleIdentity;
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
    jwt({ token, account, profile }) {
      if (account) token.google = verifiedIdentity(account, profile);
      return token;
    },
    session({ session, token }) {
      // This claim is written from the verified provider profile at sign-in.
      return { ...session, google: token.google as GoogleIdentity | undefined };
    },
  },
});
