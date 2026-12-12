import { EMPTY_FILTERS, type Filters } from "./explorer";

/** The library's views, in tab order. */
export const VIEWS = ["timeline", "graph", "papers", "citations", "summary", "compare"] as const;
export type View = (typeof VIEWS)[number];

/** Everything the address bar records, so reload, share and Back restore it. */
export interface LibraryLocation {
  filters: Filters;
  view: View;
  /** Open node detail, in any view. */
  node: string | null;
  /** Open paper; recorded only in the Papers view. */
  paper: string;
  citationSearch: string;
  citationRole: string;
  citationPaper: string;
  citationView: string;
  /** Zero-based page of the experiment list. */
  page: number;
}

// `paper` is both a node condition and the open paper; the condition uses its own key.
const filterParam = (key: keyof Filters) => (key === "paper" ? "paperFilter" : key);

function isView(value: string | null): value is View {
  return value !== null && (VIEWS as readonly string[]).includes(value);
}

/** Read a location from a query string; unknown views fall back as before. */
export function parseLocation(search: string): LibraryLocation {
  const params = new URLSearchParams(search);
  const filters = Object.fromEntries(
    (Object.keys(EMPTY_FILTERS) as (keyof Filters)[]).map((key) => [
      key,
      params.get(filterParam(key)) ?? EMPTY_FILTERS[key],
    ]),
  ) as unknown as Filters;
  const requested = params.get("view");
  const view: View = isView(requested)
    ? requested
    : params.has("citationSearch")
      ? "citations"
      : params.has("paper")
        ? "papers"
        : "timeline";
  const page = Number(params.get("page"));
  return {
    filters,
    view,
    node: params.get("node"),
    paper: params.get("paper") ?? "",
    citationSearch: params.get("citationSearch") ?? "",
    citationRole: params.get("citationRole") ?? "",
    citationPaper: params.get("citationPaper") ?? "",
    citationView: params.get("citationView") ?? "map",
    page: Number.isInteger(page) && page > 1 ? page - 1 : 0,
  };
}

/** The canonical query string (with `?`) of a location. */
export function serializeLocation(location: LibraryLocation): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(location.filters) as [keyof Filters, string][])
    if (value && value !== EMPTY_FILTERS[key]) params.set(filterParam(key), value);
  params.set("view", location.view);
  if (location.node) params.set("node", location.node);
  if (location.paper && location.view === "papers") params.set("paper", location.paper);
  if (location.citationSearch) params.set("citationSearch", location.citationSearch);
  if (location.citationRole) params.set("citationRole", location.citationRole);
  if (location.citationPaper) params.set("citationPaper", location.citationPaper);
  if (location.citationView !== "map") params.set("citationView", location.citationView);
  if (location.page > 0 && location.view === "timeline") params.set("page", String(location.page + 1));
  return `?${params}`;
}

/**
 * The in-app target of a link inside rendered Markdown (`/?node=…`,
 * `/?paper=…`), or null for any other link. Only same-origin links to the
 * library root qualify; everything else keeps normal browser navigation.
 */
export function inAppLink(href: string, origin: string): { node?: string; paper?: string } | null {
  let url: URL;
  try {
    url = new URL(href, origin);
  } catch {
    return null;
  }
  if (url.origin !== origin || url.pathname !== "/") return null;
  const node = url.searchParams.get("node");
  const paper = url.searchParams.get("paper");
  if (node && !paper) return { node };
  if (paper && !node) return { paper };
  return null;
}
