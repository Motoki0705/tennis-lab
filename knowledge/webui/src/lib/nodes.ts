import { promises as fs } from "node:fs";
import path from "node:path";

import matter from "gray-matter";
import { readCitations } from "./citation-library";
import {
  KNOWLEDGE_DIR,
  NODES_DIR,
  RUNS_DIR,
  PAPERS_DIR,
  markdownFiles,
  renderMarkdown,
} from "./content";
import type { Paper, PaperTier, JsonValue } from "./types";

const PAPER_TIERS: readonly PaperTier[] = ["human", "unverified"];
const PAPER_ID_RE = /^paper-[1-9][0-9]{3}-[a-z0-9]+(?:-[a-z0-9]+)*$/;

async function listPaperFiles(): Promise<{ file: string; tier: PaperTier }[]> {
  const stat = await fs
    .lstat(PAPERS_DIR)
    .catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOENT") return null;
      throw error;
    });
  if (!stat) return [];
  if (!stat.isDirectory() || stat.isSymbolicLink())
    throw new Error(`${PAPERS_DIR}: expected regular Papers directory`);
  const topEntries = await fs.readdir(PAPERS_DIR, { withFileTypes: true });
  const tierDirs = new Map<PaperTier, string>();
  for (const entry of topEntries) {
    const full = path.join(PAPERS_DIR, entry.name);
    if (entry.name === "README.md" && entry.isFile() && !entry.isSymbolicLink())
      continue;
    if (
      entry.isSymbolicLink() ||
      !entry.isDirectory() ||
      !PAPER_TIERS.includes(entry.name as PaperTier)
    ) {
      throw new Error(
        `${full}: expected Papers/human/ or Papers/unverified/ directory. Run kg_validate.py.`,
      );
    }
    tierDirs.set(entry.name as PaperTier, full);
  }
  const results: { file: string; tier: PaperTier }[] = [];
  for (const tier of PAPER_TIERS) {
    const tierDir = tierDirs.get(tier);
    if (!tierDir) continue;
    const entries = (await fs.readdir(tierDir, { withFileTypes: true })).sort(
      (a, b) => a.name.localeCompare(b.name),
    );
    for (const entry of entries) {
      const full = path.join(tierDir, entry.name);
      if (
        entry.name === "README.md" &&
        entry.isFile() &&
        !entry.isSymbolicLink()
      )
        continue;
      if (
        entry.isSymbolicLink() ||
        !entry.isDirectory() ||
        !PAPER_ID_RE.test(entry.name)
      ) {
        throw new Error(
          `${full}: expected Papers/${tier}/paper-YYYY-slug/ directory. Run kg_validate.py.`,
        );
      }
      const children = await fs.readdir(full, { withFileTypes: true });
      if (
        children.length !== 1 ||
        children[0].name !== "paper.md" ||
        !children[0].isFile() ||
        children[0].isSymbolicLink()
      ) {
        throw new Error(
          `${full}: only regular paper.md is allowed. Run kg_validate.py.`,
        );
      }
      results.push({ file: path.join(full, "paper.md"), tier });
    }
  }
  return results;
}

import type {
  KnowledgeEdge,
  KnowledgeGraph,
  KnowledgeNode,
  Relation,
} from "./types";

async function hasCurves(id: string): Promise<boolean> {
  try {
    await fs.access(path.join(RUNS_DIR, id, "curves.png"));
    return true;
  } catch {
    return false;
  }
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.map((v) => String(v));
}

function asRelations(value: unknown): Relation[] {
  if (!Array.isArray(value)) return [];
  return value
    .filter(
      (v): v is Record<string, unknown> => typeof v === "object" && v !== null,
    )
    .map((v) => ({
      to: String(v.to ?? ""),
      rel: v.rel ? String(v.rel) : undefined,
    }))
    .filter((r) => r.to);
}

async function parseFile(
  file: string,
  targets: Map<string, string>,
): Promise<KnowledgeNode> {
  const raw = await fs.readFile(file, "utf-8");
  const { data, content } = matter(raw);
  const id = String(data.id ?? path.basename(file, ".md"));
  const type = data.type === "group" ? "group" : "run";
  return {
    id,
    type,
    task: String(data.task),
    sequence: Number(data.sequence),
    recordedAt: isoDay(data.recorded_at),
    dateSource: data.date_source,
    papers: asStringArray(data.papers),
    searchText: content.toLowerCase(),
    file: path.relative(KNOWLEDGE_DIR, file),
    title: String(data.title ?? id),
    issue: data.issue as number | number[] | undefined,
    provider: data.provider ? String(data.provider) : undefined,
    date: data.date ? isoDay(data.date) : undefined,
    status: data.status ? String(data.status) : undefined,
    config: (data.config as Record<string, JsonValue>) ?? undefined,
    metrics: (data.metrics as Record<string, JsonValue>) ?? undefined,
    artifacts: (data.artifacts as Record<string, JsonValue>) ?? undefined,
    parents: asStringArray(data.parents),
    members: asStringArray(data.members),
    relations: asRelations(data.relations),
    tags: asStringArray(data.tags),
    bodyHtml: renderMarkdown(content.trim(), file, targets),
    curvesUrl: (await hasCurves(id)) ? `/api/curves/${id}` : undefined,
  };
}

function buildEdges(nodes: KnowledgeNode[]): KnowledgeEdge[] {
  const known = new Set(nodes.map((n) => n.id));
  const edges: KnowledgeEdge[] = [];
  for (const n of nodes) {
    for (const p of n.parents) {
      if (known.has(p)) {
        edges.push({
          id: `${p}->${n.id}`,
          source: p,
          target: n.id,
          kind: "parent",
        });
      }
    }
    if (n.type === "group") {
      for (const m of n.members) {
        if (known.has(m)) {
          edges.push({
            id: `${n.id}~${m}`,
            source: n.id,
            target: m,
            kind: "member",
          });
        }
      }
    }
    for (const r of n.relations) {
      if (known.has(r.to)) {
        edges.push({
          id: `${n.id}=>${r.to}`,
          source: n.id,
          target: r.to,
          kind: "relation",
          label: r.rel,
        });
      }
    }
  }
  return edges;
}

function isoDay(value: unknown): string {
  return value instanceof Date
    ? value.toISOString().slice(0, 10)
    : String(value ?? "");
}

export async function getGraph(): Promise<KnowledgeGraph> {
  const entries = await markdownFiles(NODES_DIR);
  const targets = new Map<string, string>();
  const identities = new Set<string>();
  const sequences = new Set<string>();
  for (const file of entries) {
    const { data } = matter(await fs.readFile(file, "utf8"));
    const seqKey = `${data.task}/${data.sequence}`;
    if (
      !/^(run|group)-[a-z0-9-]+$/.test(data.id) ||
      !/^[a-z][a-z0-9_]*$/.test(data.task) ||
      !Number.isInteger(data.sequence) ||
      data.sequence < 1 ||
      data.sequence > 999999 ||
      path.basename(file) !==
        `${String(data.sequence).padStart(6, "0")}-${data.id}.md` ||
      path.basename(path.dirname(file)) !== data.task ||
      identities.has(data.id) ||
      sequences.has(seqKey)
    ) {
      throw new Error(
        `Invalid node identity or duplicate sequence: ${file}. Run kg_validate.py.`,
      );
    }
    identities.add(data.id);
    sequences.add(seqKey);
    targets.set(path.resolve(file), `/?node=${encodeURIComponent(data.id)}`);
  }
  const paperEntries = await listPaperFiles();
  const paperIds = new Set<string>();
  for (const { file } of paperEntries) {
    const { data } = matter(await fs.readFile(file, "utf8"));
    if (
      typeof data.id !== "string" ||
      !PAPER_ID_RE.test(data.id) ||
      data.id !== path.basename(path.dirname(file)) ||
      paperIds.has(data.id)
    ) {
      throw new Error(
        `Invalid or duplicate paper identity: ${file}. Run kg_validate.py.`,
      );
    }
    paperIds.add(data.id);
    targets.set(path.resolve(file), `/?paper=${encodeURIComponent(data.id)}`);
  }
  const papers: Paper[] = await Promise.all(
    paperEntries.map(async ({ file, tier }) => {
      const { data, content } = matter(await fs.readFile(file, "utf8"));
      return {
        id: data.id,
        tier,
        file: path.relative(KNOWLEDGE_DIR, file).split(path.sep).join("/"),
        title: data.title,
        year: data.year,
        authors: asStringArray(data.authors),
        tasks: asStringArray(data.tasks),
        source: data.source,
        summary: data.summary,
        reason: data.reason,
        externalIds: data.external_ids,
        bodyHtml: renderMarkdown(content, file, targets),
      };
    }),
  );
  const nodes = await Promise.all(
    entries.map((file) => parseFile(file, targets)),
  );
  nodes.sort((a, b) => a.task.localeCompare(b.task) || a.sequence - b.sequence);
  const summaryFile = path.join(KNOWLEDGE_DIR, "summary.md");
  const summaryHtml = renderMarkdown(
    await fs.readFile(summaryFile, "utf8"),
    summaryFile,
    targets,
  );
  return {
    nodes,
    edges: buildEdges(nodes),
    papers,
    summaryHtml,
    citations: await readCitations(papers),
  };
}
