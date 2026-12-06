import "server-only";

import createClient from "openapi-fetch";

import { signServerToken, type ServerIdentity } from "@/lib/auth/token";
import type { paths } from "@/lib/contract/openapi.generated";

export type BackendIssue = "unavailable" | "stale" | "failed";

export class BackendFailure extends Error {
  constructor(readonly issue: BackendIssue) {
    super(`Tennis Web API ${issue}`);
  }
}

export function backend(identity: ServerIdentity) {
  const origin = process.env.TENNIS_WEB_API_ORIGIN;
  if (!origin) throw new Error("Set TENNIS_WEB_API_ORIGIN to the Tennis Web API origin.");
  const base = new URL(origin);
  const local = base.protocol === "http:" && ["localhost", "127.0.0.1", "[::1]"].includes(base.hostname);
  if ((!local && base.protocol !== "https:") || base.username || base.password || base.pathname !== "/" || base.search || base.hash) {
    throw new Error("TENNIS_WEB_API_ORIGIN must be an HTTPS origin or an HTTP loopback origin.");
  }
  const token = signServerToken(identity, process.env.TENNIS_WEB_API_SECRET ?? "");
  const clientId = process.env.TENNIS_WEB_TUNNEL_CLIENT_ID;
  const clientSecret = process.env.TENNIS_WEB_TUNNEL_CLIENT_SECRET;
  if (Boolean(clientId) !== Boolean(clientSecret) || (clientId && base.protocol !== "https:")) {
    throw new Error("Configure both tunnel credentials with an HTTPS API origin.");
  }
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (clientId && clientSecret) {
    headers.set("CF-Access-Client-Id", clientId);
    headers.set("CF-Access-Client-Secret", clientSecret);
  }
  return createClient<paths>({
    baseUrl: base.origin,
    headers,
    async fetch(request) {
      if (new URL(request.url).origin !== base.origin) throw new Error("Unexpected Tennis Web API origin.");
      let response: Response;
      try {
        response = await fetch(request, { cache: "no-store", redirect: "error", signal: AbortSignal.timeout(20_000) });
      } catch {
        throw new BackendFailure("unavailable");
      }
      if ([502, 503, 504].includes(response.status)) throw new BackendFailure("unavailable");
      if (response.status !== 204 && !response.headers.get("content-type")?.includes("application/json")) {
        throw new BackendFailure("failed");
      }
      return response;
    },
  });
}

export function readBackend<T>({ data, error, response }: { data?: T; error?: unknown; response: Response }): T {
  if (data !== undefined && response.ok) return data;
  if (response.status === 409 && error && typeof error === "object" && "detail" in error && error.detail === "metrics_stale") {
    throw new BackendFailure("stale");
  }
  throw new BackendFailure("failed");
}
