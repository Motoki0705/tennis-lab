/**
 * Links for the bibliographic identifiers stored in `external_ids`. Only
 * namespaces with a stable public resolver get a link; the rest are listed as
 * text. Values are used as stored and encoded per path segment.
 */
export interface ExternalIdLink {
  namespace: string;
  label: string;
  value: string;
  href: string | null;
}

const RESOLVERS: ReadonlyMap<string, { label: string; href: (value: string) => string }> = new Map([
  ["arxiv", { label: "arXiv", href: (v: string) => `https://arxiv.org/abs/${encodeURI(v)}` }],
  ["doi", { label: "DOI", href: (v: string) => `https://doi.org/${encodeURI(v)}` }],
  ["openalex", { label: "OpenAlex", href: (v: string) => `https://openalex.org/${encodeURIComponent(v)}` }],
  ["pmid", { label: "PubMed", href: (v: string) => `https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(v)}/` }],
  ["acl", { label: "ACL Anthology", href: (v: string) => `https://aclanthology.org/${encodeURIComponent(v)}/` }],
]);

/** Known resolvers first (in table order), then other namespaces by name. */
export function externalIdLinks(ids: Record<string, string>): ExternalIdLink[] {
  const order = Array.from(RESOLVERS.keys());
  const rank = (namespace: string) => {
    const index = order.indexOf(namespace);
    return index < 0 ? order.length : index;
  };
  return Object.entries(ids)
    .sort(([a], [b]) => rank(a) - rank(b) || (a < b ? -1 : a > b ? 1 : 0))
    .map(([namespace, value]) => {
      const resolver = RESOLVERS.get(namespace);
      return {
        namespace,
        label: resolver?.label ?? namespace,
        value,
        href: resolver ? resolver.href(value) : null,
      };
    });
}
