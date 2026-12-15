import { promises as fs } from "node:fs";
import path from "node:path";
import { Marked, marked } from "marked";
import sanitizeHtml from "sanitize-html";
import { markdownExcerpt } from "./text";
import type { SummaryHeading } from "./types";

export const KNOWLEDGE_DIR = path.resolve(process.env.KNOWLEDGE_DIR ?? "..");
export const NODES_DIR =
  process.env.KNOWLEDGE_NODES_DIR ?? path.join(KNOWLEDGE_DIR, "nodes");
export const RUNS_DIR =
  process.env.KNOWLEDGE_RUNS_DIR ?? path.join(KNOWLEDGE_DIR, "runs");
export const READING_DIR = path.join(KNOWLEDGE_DIR, "reading_library");

export async function markdownFiles(dir: string): Promise<string[]> {
  const entries = await fs.readdir(dir, { withFileTypes: true });
  const files = await Promise.all(
    entries.map(async (entry) => {
      const file = path.join(dir, entry.name);
      return entry.isDirectory()
        ? markdownFiles(file)
        : entry.isFile() && entry.name.endsWith(".md")
          ? [file]
          : [];
    }),
  );
  return files.flat().sort();
}

export function renderMarkdown(
  content: string,
  file: string,
  targets: Map<string, string>,
): string {
  return sanitizeRendered(marked.parse(content, { async: false }) as string, file, targets, false);
}

/** IDs the summary renderer gives its headings; any other heading ID is dropped. */
const SUMMARY_HEADING_ID = /^sec-\d+$/;

/**
 * The research summary with numbered IDs (`sec-1`, `sec-2`, ...) on its level-2
 * and level-3 headings, and the matching contents list in document order.
 */
export function renderSummary(
  content: string,
  file: string,
  targets: Map<string, string>,
): { html: string; toc: SummaryHeading[] } {
  const toc: SummaryHeading[] = [];
  const renderer = new Marked({
    renderer: {
      heading(text: string, level: number, raw: string) {
        if (level !== 2 && level !== 3) return false;
        const id = `sec-${toc.length + 1}`;
        toc.push({ id, level, text: markdownExcerpt(raw, 80) });
        return `<h${level} id="${id}">${text}</h${level}>\n`;
      },
    },
  });
  const html = sanitizeRendered(renderer.parse(content, { async: false }) as string, file, targets, true);
  return { html, toc };
}

function sanitizeRendered(
  html: string,
  file: string,
  targets: Map<string, string>,
  headingIds: boolean,
): string {
  return sanitizeHtml(html, {
    allowedTags: [...sanitizeHtml.defaults.allowedTags, "img"],
    allowedAttributes: {
      ...sanitizeHtml.defaults.allowedAttributes,
      a: ["href", "name", "target", "rel"],
      img: ["src", "alt", "title", "loading", "decoding"],
      ...(headingIds ? { h2: ["id"], h3: ["id"] } : {}),
    },
    transformTags: {
      ...(headingIds
        ? Object.fromEntries(
            ["h2", "h3"].map((tag) => [
              tag,
              (tagName: string, attrs: sanitizeHtml.Attributes) => {
                if (attrs.id !== undefined && !SUMMARY_HEADING_ID.test(attrs.id)) delete attrs.id;
                return { tagName, attribs: attrs };
              },
            ]),
          )
        : {}),
      img: (_tag, attrs) => {
        const src = attrs.src ?? "";
        if (!/^(?:[a-z]+:|\/)/i.test(src)) {
          const resolved = path.resolve(path.dirname(file), src);
          const relative = path.relative(RUNS_DIR, resolved);
          if (!relative.startsWith("..") && !path.isAbsolute(relative))
            attrs.src = `/api/assets/${relative}`;
          else {
            const repoPath = path.relative(
              path.resolve(KNOWLEDGE_DIR, ".."),
              resolved,
            );
            if (!repoPath.startsWith(".."))
              attrs.src = `https://raw.githubusercontent.com/Motoki0705/tennis-lab/main/${repoPath}`;
          }
        }
        attrs.loading = "lazy";
        attrs.decoding = "async";
        return { tagName: "img", attribs: attrs };
      },
      a: (_tag, attrs) => {
        const href = attrs.href ?? "";
        if (!/^(?:[a-z]+:|\/|#)/i.test(href)) {
          const [local, fragment] = href.split("#");
          const target = targets.get(path.resolve(path.dirname(file), local));
          if (target) attrs.href = target;
          else {
            const relative = path.relative(
              path.resolve(KNOWLEDGE_DIR, ".."),
              path.resolve(path.dirname(file), local),
            );
            if (!relative.startsWith(".."))
              attrs.href = `https://github.com/Motoki0705/tennis-lab/blob/main/${relative}${fragment ? `#${fragment}` : ""}`;
          }
        }
        // Absolute web links leave the library in a new tab; in-app links stay.
        if (/^https?:\/\//i.test(attrs.href ?? "")) {
          attrs.target = "_blank";
          attrs.rel = "noreferrer";
        } else {
          delete attrs.target;
          delete attrs.rel;
        }
        return { tagName: "a", attribs: attrs };
      },
    },
  });
}
