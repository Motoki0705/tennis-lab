import { promises as fs } from "node:fs";
import path from "node:path";

import matter from "gray-matter";
import { readCitations } from "./citation-library";
import { httpUrl } from "./citation-documents";
import {
  KNOWLEDGE_DIR,
  NODES_DIR,
  RUNS_DIR,
  READING_DIR,
  markdownFiles,
  renderMarkdown,
} from "./content";

import type {
  JsonValue,
  KnowledgeEdge,
  KnowledgeGraph,
  KnowledgeNode,
  Paper,
  Relation,
} from "./types";

const PAPER_FILE = /^paper-[1-9][0-9]{3}-[a-z0-9]+(?:-[a-z0-9]+)*\.md$/;

async function entriesIfPresent(directory: string) {
  const stat = await fs.lstat(directory).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return null;
    throw error;
  });
  if (!stat) return [];
  if (!stat.isDirectory())
    throw new Error(`${directory}: expected a regular directory. Run kg_validate.py.`);
  return fs.readdir(directory, { withFileTypes: true });
}

async function listPaperFiles(): Promise<string[]> {
  const collections = await entriesIfPresent(READING_DIR);
  for (const entry of collections) {
    if (!entry.isDirectory() || !["papers", "notes", "relations"].includes(entry.name))
      throw new Error(`${path.join(READING_DIR, entry.name)}: invalid reading library collection. Run kg_validate.py.`);
  }
  const directory = path.join(READING_DIR, "papers");
  const entries = await entriesIfPresent(directory);
  return entries.map((entry) => {
    const file = path.join(directory, entry.name);
    if (!entry.isFile() || PAPER_FILE.exec(entry.name)?.[0] !== entry.name)
      throw new Error(`${file}: expected a regular Markdown paper card. Run kg_validate.py.`);
    return file;
  }).sort();
}

function isText(value: unknown): value is string {
  return typeof value === "string" && Boolean(value.trim());
}

function textList(value: unknown): value is string[] {
  return Array.isArray(value) && value.length > 0 && value.every(isText);
}

function readPaperMetadata(data: Record<string, unknown>, file: string) {
  const { id, title, year, authors, summaries, reading, adoptions } = data;
  const status: unknown = Array.isArray(reading) ? reading.at(-1)?.status : undefined;
  if (
    id !== path.basename(file, ".md") ||
    data.type !== "paper" ||
    data.schema_version !== 1 ||
    !isText(title) ||
    typeof year !== "number" || !Number.isInteger(year) || !String(id).startsWith(`paper-${year}-`) ||
    !textList(authors) ||
    !textList(summaries) ||
    (status !== "read" && status !== "unverified")
  ) throw new Error("invalid paper identity, bibliography, summaries or reading status");

  const reasons: Paper["adoptions"] = {};
  if (adoptions !== undefined) {
    if (!adoptions || typeof adoptions !== "object" || Array.isArray(adoptions) || adoptions instanceof Date)
      throw new Error("expected adoptions keyed by task");
    for (const [task, entries] of Object.entries(adoptions)) {
      const texts: unknown = Array.isArray(entries) && entries.map((entry) => entry?.reason);
      if (!/^[a-z][a-z0-9_]*$/.test(task) || !textList(texts))
        throw new Error(`invalid adoption for ${task}`);
      reasons[task] = texts;
    }
  }
  return {
    id: String(id), title, year, authors, summaries, readingStatus: status,
    source: httpUrl(data.source), adoptions: reasons,
  } satisfies Omit<Paper, "file" | "externalIds" | "bodyHtml">;
}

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
  const paperEntries = await Promise.all((await listPaperFiles()).map(async (file) => {
    try {
      const { data, content } = matter(await fs.readFile(file, "utf8"));
      return { file, content, externalIds: data.external_ids, paper: readPaperMetadata(data, file) };
    } catch (error) {
      throw new Error(`${file}: ${error instanceof Error ? error.message : String(error)}. Run kg_validate.py.`);
    }
  }));
  for (const { file, paper } of paperEntries)
    targets.set(path.resolve(file), `/?paper=${encodeURIComponent(paper.id)}`);
  const papers: Paper[] = paperEntries.map(({ file, content, externalIds, paper }) => ({
    ...paper,
    file: path.relative(KNOWLEDGE_DIR, file).split(path.sep).join("/"),
    externalIds,
    bodyHtml: renderMarkdown(content, file, targets),
  }));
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
