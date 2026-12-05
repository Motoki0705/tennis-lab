import type { DataSourceKind } from "./source-kind";

/**
 * Development pages (`/dev/...`) show synthetic data only and exist only in
 * demo builds. In an `api` build (the deployed app) they answer 404, so they
 * never sit next to real players' data.
 */
export function devPagesEnabled(kind: DataSourceKind): boolean {
  return kind === "demo";
}
