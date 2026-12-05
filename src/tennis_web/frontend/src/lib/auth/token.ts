import { createHmac } from "node:crypto";

export type GoogleIdentity = { sub: string; email: string; name: string | null };
export type GoogleSession = GoogleIdentity & { sid: string };
export type ServerIdentity =
  | { aud: "tennis-web-google-login"; sub: string }
  | { aud: "tennis-web-api"; sub: string; sid: string }
  | ({ aud: "tennis-web-google" } & GoogleSession);

export function signServerToken(identity: ServerIdentity, secret: string, now = Math.floor(Date.now() / 1000)) {
  if (Buffer.byteLength(secret) < 32) {
    throw new Error("Set TENNIS_WEB_API_SECRET to a secret of at least 32 bytes.");
  }
  const claims = Buffer.from(JSON.stringify({ ...identity, iat: now, exp: now + 60 })).toString("base64url");
  const signed = `v1.${claims}`;
  const signature = createHmac("sha256", secret).update(signed).digest("base64url");
  return `${signed}.${signature}`;
}
