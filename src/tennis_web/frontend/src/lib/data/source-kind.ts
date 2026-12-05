/**
 * Where the frontend reads match data from. The choice is explicit: an unset
 * or unknown value is an error instead of silently showing demo data in place
 * of real data, or the reverse.
 */
export const DATA_SOURCE_KINDS = ["demo", "api"] as const;
export type DataSourceKind = (typeof DATA_SOURCE_KINDS)[number];
export type AuthMode = "open-demo" | "required";

export function parseDataSourceKind(value: string | undefined): DataSourceKind {
  if (value === "demo" || value === "api") return value;
  throw new Error(
    `TENNIS_WEB_DATA_SOURCE must be "demo" or "api" (got ${value === undefined ? "unset" : JSON.stringify(value)}).`,
  );
}

/**
 * Pages are prerendered with the build-time source, so the server must run
 * with the same source it was built with.
 */
export function assertRuntimeMatchesBuild(runtime: string | undefined, built: string | undefined): DataSourceKind {
  const kind = parseDataSourceKind(runtime);
  if (built !== kind) {
    throw new Error(
      `TENNIS_WEB_DATA_SOURCE is ${JSON.stringify(kind)} at runtime but the build used ${built === undefined || built === "" ? "an unset value" : JSON.stringify(built)}. Rebuild with the same value.`,
    );
  }
  return kind;
}

export function parseAuthMode(value: string | undefined, source: DataSourceKind): AuthMode {
  if (value === "required" || (value === "open-demo" && source === "demo")) return value;
  throw new Error('TENNIS_WEB_AUTH_MODE must be "required", or "open-demo" with TENNIS_WEB_DATA_SOURCE=demo.');
}

export function assertAuthModeMatchesBuild(runtime: string | undefined, built: string | undefined, source: DataSourceKind) {
  const mode = parseAuthMode(runtime, source);
  if (built !== mode) {
    throw new Error(`TENNIS_WEB_AUTH_MODE is ${JSON.stringify(mode)} at runtime but the build used ${JSON.stringify(built)}. Rebuild with the same value.`);
  }
}
