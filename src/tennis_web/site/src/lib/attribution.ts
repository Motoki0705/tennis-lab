/**
 * Reads the attribution notice shipped next to the rally asset (public/scene/ATTRIBUTION.txt).
 *
 * The export script writes the notice; the credits page renders it at build time. The text is
 * plain paragraphs separated by blank lines, the first being a one-line title. A line of the form
 * "<label>: https://..." is a link. A notice without the CC BY 4.0 link stops the build, because
 * the body points may only be shared with it.
 */
export const CC_BY_4_URL = "https://creativecommons.org/licenses/by/4.0/";

export interface AttributionLink {
  label: string;
  href: string;
}

export type AttributionBlock = { kind: "prose"; text: string } | { kind: "links"; links: AttributionLink[] };

export interface Attribution {
  title: string;
  blocks: AttributionBlock[];
}

const LINK_LINE = /^([^:]+):\s+(https:\/\/\S+)$/;

export function parseAttribution(text: string): Attribution {
  const [title, ...paragraphs] = text.trim().split(/\n[ \t]*\n/);
  if (!title || title.includes("\n")) {
    throw new Error("ATTRIBUTION.txt must start with a one-line title followed by a blank line.");
  }
  const blocks: AttributionBlock[] = [];
  for (const paragraph of paragraphs) {
    let prose: string[] = [];
    let links: AttributionLink[] = [];
    const flushProse = () => {
      if (prose.length) blocks.push({ kind: "prose", text: prose.join(" ") });
      prose = [];
    };
    const flushLinks = () => {
      if (links.length) blocks.push({ kind: "links", links });
      links = [];
    };
    for (const line of paragraph.split("\n").map((l) => l.trim())) {
      const link = LINK_LINE.exec(line);
      if (link) {
        flushProse();
        links.push({ label: link[1], href: link[2] });
      } else {
        flushLinks();
        prose.push(line);
      }
    }
    flushProse();
    flushLinks();
  }
  const linked = blocks.some((b) => b.kind === "links" && b.links.some((l) => l.href === CC_BY_4_URL));
  if (!linked) throw new Error(`ATTRIBUTION.txt must link the CC BY 4.0 license (${CC_BY_4_URL}).`);
  return { title, blocks };
}
