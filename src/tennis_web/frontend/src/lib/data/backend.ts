import "server-only";

import { signServerToken, type ServerIdentity } from "@/lib/auth/token";

export async function fetchBackend(path: string, identity: ServerIdentity, method = "GET") {
  const origin = process.env.TENNIS_WEB_API_ORIGIN;
  if (!origin) throw new Error("Set TENNIS_WEB_API_ORIGIN to the Tennis Web API origin.");
  const base = new URL(origin);
  const local = base.protocol === "http:" && ["localhost", "127.0.0.1", "[::1]"].includes(base.hostname);
  if ((!local && base.protocol !== "https:") || base.username || base.password || base.pathname !== "/" || base.search || base.hash) {
    throw new Error("TENNIS_WEB_API_ORIGIN must be an HTTPS origin or an HTTP loopback origin.");
  }
  const target = new URL(path, base);
  if (target.origin !== base.origin) throw new Error("Unexpected Tennis Web API origin.");
  const token = signServerToken(identity, process.env.TENNIS_WEB_API_SECRET ?? "");
  return fetch(target, {
    method,
    headers: { Authorization: `Bearer ${token}` },
    cache: "no-store",
    redirect: "error",
    signal: AbortSignal.timeout(20_000),
  });
}

export async function readBackend<T>(response: Response): Promise<T> {
  if (!response.ok) throw new Error(`Tennis Web API returned HTTP ${response.status}.`);
  return response.json() as Promise<T>;
}
