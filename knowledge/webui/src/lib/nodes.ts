import { createHash } from "node:crypto";
import { existsSync, promises as fs, readFileSync } from "node:fs";
import path from "node:path";

import matter from "gray-matter";
import { readCitations } from "./citation-library";
import { readPapers } from "./reading-library";
import { readTaskRegistry } from "./task-registry";
import {
  KNOWLEDGE_DIR,
  NODES_DIR,
  RUNS_DIR,
  markdownFiles,
  renderMarkdown,
  renderSummary,
} from "./content";

import type {
  JsonValue,
  KnowledgeGraph,
  KnowledgeNode,
  NodeDetail,
  Paper,
  Relation,
} from "./types";

// Node files are read synchronously on purpose: for ~1,000 small files a
// sequential read takes ~30 ms, while the same reads through the libuv thread
// pool took ~240 ms (WSL2 ext4, measured 2026-12). The block is short and the
// server is a local single-user browser.
function hasCurves(id: string): boolean {
  return existsSync(path.join(RUNS_DIR, id, "curves.png"));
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

function asRecord(value: unknown): Record<string, JsonValue> | undefined {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, JsonValue>)
    : undefined;
}

function isoDay(value: unknown): string {
  return value instanceof Date
    ? value.toISOString().slice(0, 10)
    : String(value ?? "");
}

type ParsedNode = { node: Omit<KnowledgeNode, "curvesUrl">; detail: NodeDetail };

function parseNode(
  raw: string,
  file: string,
  targets: Map<string, string>,
): ParsedNode {
  const { data, content } = matter(raw);
  const id = String(data.id ?? path.basename(file, ".md"));
  const type = data.type === "group" ? "group" : "run";
  return {
    node: {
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
      parents: asStringArray(data.parents),
      members: asStringArray(data.members),
      relations: asRelations(data.relations),
      tags: asStringArray(data.tags),
    },
    detail: {
      id,
      bodyHtml: renderMarkdown(content.trim(), file, targets),
      artifacts: asRecord(data.artifacts),
      repro: asRecord(data.repro),
    },
  };
}

/**
 * Parsed nodes by file. An entry is reused only for the same raw text and the
 * same link targets, so the result always equals a fresh parse of the current
 * files: every request still reads every Markdown file, and an edit, a new
 * file or a removed file shows on the next load.
 */
const parsedNodes = new Map<string, { raw: string; targets: string; parsed: ParsedNode }>();

function targetsSignature(targets: Map<string, string>): string {
  const hash = createHash("sha1");
  for (const [file, target] of Array.from(targets).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)))
    hash.update(`${file}\0${target}\n`);
  return hash.digest("hex");
}

function parseCached(raw: string, file: string, targets: Map<string, string>, signature: string): ParsedNode {
  const cached = parsedNodes.get(file);
  if (cached && cached.raw === raw && cached.targets === signature) return cached.parsed;
  const parsed = parseNode(raw, file, targets);
  parsedNodes.set(file, { raw, targets: signature, parsed });
  return parsed;
}

function nodeIdentity(file: string, raw: string) {
  const { data } = matter(raw);
  if (
    !/^(run|group)-[a-z0-9-]+$/.test(data.id) ||
    !/^[a-z][a-z0-9_]*$/.test(data.task) ||
    !Number.isInteger(data.sequence) ||
    data.sequence < 1 ||
    data.sequence > 999999 ||
    path.basename(file) !==
      `${String(data.sequence).padStart(6, "0")}-${data.id}.md` ||
    path.basename(path.dirname(file)) !== data.task
  ) {
    throw new Error(`Invalid node identity: ${file}. Run kg_validate.py.`);
  }
  return { id: String(data.id), sequenceKey: `${data.task}/${data.sequence}` };
}

function readRaw(files: string[]): Map<string, string> {
  return new Map(files.map((file) => [file, readFileSync(file, "utf8")]));
}

interface LoadedNodes {
  nodes: KnowledgeNode[];
  linkedNodes: KnowledgeNode[];
  details: Map<string, NodeDetail>;
  papers: Paper[];
  targets: Map<string, string>;
}

/** Nodes, the nodes papers link outside the node scope, and the papers. */
async function loadNodes(): Promise<LoadedNodes> {
  const directory = path.resolve(NODES_DIR);
  const entries = await markdownFiles(directory);
  const raws = readRaw(entries);
  const targets = new Map<string, string>();
  const identities = new Set<string>();
  const sequences = new Set<string>();
  for (const file of entries) {
    const { id, sequenceKey } = nodeIdentity(file, raws.get(file)!);
    if (identities.has(id) || sequences.has(sequenceKey)) {
      throw new Error(
        `Invalid node identity or duplicate sequence: ${file}. Run kg_validate.py.`,
      );
    }
    identities.add(id);
    sequences.add(sequenceKey);
    targets.set(file, `/?node=${encodeURIComponent(id)}`);
  }

  const canonicalDirectory = path.join(KNOWLEDGE_DIR, "nodes");
  const linkedFiles = new Map<string, { file: string; raw: string }>();
  let canonicalFiles: Promise<string[]> | undefined;
  async function hasNode(id: string): Promise<boolean> {
    if (identities.has(id) || linkedFiles.has(id)) return true;
    if (directory === canonicalDirectory) return false;
    canonicalFiles ??= markdownFiles(canonicalDirectory).catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOENT") return [];
      throw error;
    });
    const candidates = (await canonicalFiles).filter((file) => path.basename(file).slice(7) === `${id}.md`);
    if (candidates.length > 1) throw new Error(`Duplicate knowledge node ID: ${id}`);
    const [file] = candidates;
    if (!file) return false;
    const raw = await fs.readFile(file, "utf8");
    nodeIdentity(file, raw);
    linkedFiles.set(id, { file, raw });
    targets.set(file, `/?node=${encodeURIComponent(id)}`);
    return true;
  }

  const papers = await readPapers(targets, hasNode);
  const signature = targetsSignature(targets);
  const parse = (file: string, raw: string) => {
    const { node, detail } = parseCached(raw, file, targets, signature);
    return { node: hasCurves(node.id) ? { ...node, curvesUrl: `/api/curves/${node.id}` } : node, detail };
  };
  const parsed = entries.map((file) => parse(file, raws.get(file)!));
  const linkedParsed = Array.from(linkedFiles.values(), ({ file, raw }) => parse(file, raw));
  const live = new Set([...entries, ...Array.from(linkedFiles.values(), ({ file }) => file)]);
  for (const file of parsedNodes.keys()) if (!live.has(file)) parsedNodes.delete(file);

  const nodes = parsed.map((p) => p.node);
  nodes.sort((a, b) => a.task.localeCompare(b.task) || a.sequence - b.sequence);
  const details = new Map([...parsed, ...linkedParsed].map((p) => [p.detail.id, p.detail]));
  return { nodes, linkedNodes: linkedParsed.map((p) => p.node), details, papers, targets };
}

export async function getGraph(): Promise<KnowledgeGraph> {
  const { nodes, linkedNodes, papers, targets } = await loadNodes();
  const summaryFile = path.join(KNOWLEDGE_DIR, "summary.md");
  const [summary, tasks, citations] = await Promise.all([
    fs.readFile(summaryFile, "utf8").then((raw) => renderSummary(raw, summaryFile, targets)),
    readTaskRegistry(),
    readCitations(papers),
  ]);
  return {
    nodes,
    linkedNodes,
    papers,
    summaryHtml: summary.html,
    summaryToc: summary.toc,
    tasks,
    citations,
  };
}

/** Findings, artifacts and reproduction record of one node, or undefined for an unknown ID. */
export async function getNodeDetail(id: string): Promise<NodeDetail | undefined> {
  return (await loadNodes()).details.get(id);
}
