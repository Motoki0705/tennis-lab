import type { ComponentType } from "react";

/**
 * A feature in the sidebar, such as a future practice planner. Register only
 * features whose page exists; the section is not shown while nothing is
 * registered, so the sidebar never lists placeholders.
 */
export type SidebarFeature = {
  id: string;
  label: string;
  /** App path of the feature's page. Its layout must use the app shell. */
  href: `/${string}`;
  icon: ComponentType<{ className?: string }>;
};

const HREF = /^\/[a-z0-9][a-z0-9/-]*$/;

export function defineSidebarFeatures(features: readonly SidebarFeature[]): readonly SidebarFeature[] {
  const ids = new Set<string>();
  const hrefs = new Set<string>();
  for (const feature of features) {
    if (!feature.id || ids.has(feature.id)) throw new Error(`Sidebar feature id ${JSON.stringify(feature.id)} must be unique.`);
    if (!HREF.test(feature.href) || feature.href.endsWith("/")) {
      throw new Error(`Sidebar feature ${feature.id} needs an app path like "/practice" (got ${JSON.stringify(feature.href)}).`);
    }
    if (hrefs.has(feature.href)) throw new Error(`Sidebar feature path ${feature.href} is registered twice.`);
    if (!feature.label.trim()) throw new Error(`Sidebar feature ${feature.id} needs a label.`);
    ids.add(feature.id);
    hrefs.add(feature.href);
  }
  return features;
}

/** Implemented features, in sidebar order. */
export const SIDEBAR_FEATURES = defineSidebarFeatures([]);
