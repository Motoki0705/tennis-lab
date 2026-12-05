import { readdirSync } from "node:fs";
import path from "node:path";

import type { SidebarFeature } from "../../src/lib/navigation/sidebar-features";

const PAGE = /^page\.(?:tsx|ts|jsx|js|mdx)$/;

/**
 * URL paths of the pages under `appDir`, such as "/access" or
 * "/matches/[matchId]/court". Route groups do not appear in the path;
 * private folders, parallel slots and intercepting routes are not pages of
 * their own URL.
 */
export function appPageRoutes(appDir: string): Set<string> {
  const routes = new Set<string>();
  const walk = (dir: string, segments: string[]) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (entry.isFile() && PAGE.test(entry.name)) routes.add(`/${segments.join("/")}`);
      if (!entry.isDirectory() || /^(?:_|@|\(\.)/.test(entry.name)) continue;
      const group = /^\(.+\)$/.test(entry.name);
      walk(path.join(dir, entry.name), group ? segments : [...segments, entry.name]);
    }
  };
  walk(appDir, []);
  return routes;
}

/** Fails for registered features whose path has no page, so the sidebar lists only implemented features. */
export function assertFeaturePages(features: readonly SidebarFeature[], routes: ReadonlySet<string>) {
  const missing = features.filter((feature) => !routes.has(feature.href));
  if (missing.length > 0) {
    throw new Error(`Sidebar features without a page: ${missing.map((f) => `${f.id} (${f.href})`).join(", ")}`);
  }
}
