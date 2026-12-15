import { promises as fs } from "node:fs";
import path from "node:path";
import matter from "gray-matter";
import { httpUrl } from "./citation-documents";
import { KNOWLEDGE_DIR, READING_DIR, renderMarkdown } from "./content";
import { markdownExcerpt } from "./text";
import type {
  Paper,
  PaperNote,
  PaperRelation,
  ReadingAuthor,
  ReadingEndpoint,
  ReadingEvent,
} from "./types";

const ID_PATTERNS = {
  paper: /^paper-[1-9][0-9]{3}-[a-z0-9]+(?:-[a-z0-9]+)*$/,
  note: /^note-[0-9a-f]{32}$/,
  relation: /^relation-[0-9a-f]{32}$/,
};
type RecordType = keyof typeof ID_PATTERNS;
type Metadata = Record<string, unknown>;

function isText(value: unknown): value is string {
  return typeof value === "string" && Boolean(value.trim());
}

function textList(value: unknown): value is string[] {
  return Array.isArray(value) && value.length > 0 && value.every(isText);
}

function isMap(value: unknown): value is Metadata {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value) && !(value instanceof Date);
}

function isAuthor(value: unknown): value is ReadingAuthor {
  return value === "user" || value === "ai";
}

function calendarDay(value: unknown): value is string {
  if (typeof value !== "string" || !/^(?!0000)\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const date = new Date(value);
  return Number.isFinite(date.getTime()) && date.toISOString().slice(0, 10) === value;
}

function utcTimestamp(value: unknown): value is string {
  if (typeof value !== "string" || !/^(?!0000)\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/.test(value)) return false;
  const date = new Date(value);
  return Number.isFinite(date.getTime()) && date.toISOString().replace(".000Z", "Z") === value;
}

function invalid(file: string, reason: string): never {
  throw new Error(`${file}: ${reason}. Run kg_validate.py.`);
}

async function entriesIfPresent(directory: string) {
  const stat = await fs.lstat(directory).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return null;
    throw error;
  });
  if (!stat) return [];
  if (!stat.isDirectory()) invalid(directory, "expected a regular directory");
  return fs.readdir(directory, { withFileTypes: true });
}

async function readRecords<T>(
  type: RecordType,
  parse: (id: string, data: Metadata, content: string, file: string) => T,
) {
  const directory = path.join(READING_DIR, `${type}s`);
  const entries = await entriesIfPresent(directory);
  const files = entries.map((entry) => {
    const file = path.join(directory, entry.name);
    const id = path.basename(entry.name, ".md");
    if (!entry.isFile() || !entry.name.endsWith(".md") || ID_PATTERNS[type].exec(id)?.[0] !== id)
      invalid(file, `expected a regular Markdown ${type} record`);
    return file;
  }).sort();
  return Promise.all(files.map(async (file) => {
    try {
      const { data, content } = matter(await fs.readFile(file, "utf8"));
      const id = path.basename(file, ".md");
      if (data.id !== id || data.type !== type || data.schema_version !== 1)
        throw new Error(`invalid ${type} identity or schema_version`);
      return await parse(id, data, content.trim(), file);
    } catch (error) {
      invalid(file, error instanceof Error ? error.message : String(error));
    }
  }));
}

function readPaperMetadata(id: string, data: Metadata) {
  const { title, year, authors, summaries, reading, adoptions } = data;
  const status: unknown = Array.isArray(reading) ? reading.at(-1)?.status : undefined;
  if (
    !isText(title) ||
    typeof year !== "number" || !Number.isInteger(year) || !id.startsWith(`paper-${year}-`) ||
    !textList(authors) || data.author !== "ai" || !textList(summaries) ||
    (status !== "read" && status !== "unverified") || !Array.isArray(reading) ||
    !isMap(data.external_ids)
  ) throw new Error("invalid bibliography, summaries or reading status");

  let readDate: string | null = null;
  const events: ReadingEvent[] = [];
  for (const event of reading) {
    if (!isMap(event) || !isAuthor(event.author) || (event.status !== "read" && event.status !== "unverified"))
      throw new Error("invalid reading record");
    if (event.date === undefined) {
      events.push({ status: event.status, author: event.author });
      continue;
    }
    if (event.status !== "read" || !calendarDay(event.date))
      throw new Error("invalid reading date, expected YYYY-MM-DD");
    events.push({ status: event.status, author: event.author, date: event.date });
    if (readDate === null || event.date > readDate) readDate = event.date;
  }
  const reasons: Paper["adoptions"] = {};
  if (adoptions !== undefined) {
    if (!isMap(adoptions)) throw new Error("expected adoptions keyed by task");
    for (const [task, entries] of Object.entries(adoptions)) {
      if (!/^[a-z][a-z0-9_]*$/.test(task) || !Array.isArray(entries) || !entries.length)
        throw new Error(`invalid adoption for ${task}`);
      reasons[task] = entries.map((entry) => {
        if (!isMap(entry) || !isAuthor(entry.author) || !isText(entry.reason))
          throw new Error(`invalid adoption for ${task}`);
        return { author: entry.author, reason: entry.reason };
      });
    }
  }
  return {
    id, title, year, authors, summaries, readingStatus: status, readDate, reading: events,
    source: httpUrl(data.source), adoptions: reasons,
    externalIds: data.external_ids as Record<string, string>,
  } satisfies Omit<Paper, "file" | "bodyHtml" | "notes" | "relations">;
}

export async function readPapers(targets: Map<string, string>, hasNode: (id: string) => Promise<boolean>) {
  const collections = await entriesIfPresent(READING_DIR);
  for (const entry of collections) {
    if (!entry.isDirectory() || !["papers", "notes", "relations"].includes(entry.name))
      invalid(path.join(READING_DIR, entry.name), "invalid reading library collection");
  }
  const entries = await readRecords("paper", (id, data, content, file) => ({
    paper: readPaperMetadata(id, data), content, file,
  }));
  for (const { file, paper } of entries)
    targets.set(path.resolve(file), `/?paper=${encodeURIComponent(paper.id)}`);
  const papers = new Map(entries.map(({ file, content, paper }) => [
    paper.id,
    {
      ...paper,
      file: path.relative(KNOWLEDGE_DIR, file).split(path.sep).join("/"),
      bodyHtml: renderMarkdown(content, file, targets),
      notes: [],
      relations: [],
    } as Paper,
  ]));
  const notes = await readRecords("note", (id, data, content, file) => {
    const { author, edited_by_ai: edited, recorded_at: recordedAt, papers: paperIds } = data;
    if (!isAuthor(author) || typeof edited !== "boolean" || (author === "ai" && edited))
      throw new Error("invalid note author or edited_by_ai");
    if (!utcTimestamp(recordedAt) || !content || !textList(paperIds) || new Set(paperIds).size !== paperIds.length)
      throw new Error("expected a note timestamp, body and distinct paper IDs");
    for (const paperId of paperIds) {
      if (!papers.has(paperId)) throw new Error(`unknown paper ${paperId}`);
    }
    const writer = author === "user" && edited ? "user-edited" : author;
    const note: PaperNote = {
      id, writer, recordedAt, paperIds: [...paperIds],
      bodyHtml: renderMarkdown(content, file, targets),
      excerpt: markdownExcerpt(content),
    };
    return { note, paperIds };
  });
  const notePapers = new Map(notes.map(({ note, paperIds }) => [note.id, paperIds]));
  // Record timestamps use fixed-width UTC text. File order breaks ties.
  notes.sort((a, b) => a.note.recordedAt.localeCompare(b.note.recordedAt));
  for (const { note, paperIds } of notes) {
    for (const paperId of paperIds) papers.get(paperId)!.notes.push(note);
  }

  async function endpoint(value: unknown, source: boolean): Promise<ReadingEndpoint> {
    if (isMap(value)) {
      const { type, id } = value;
      if (typeof id === "string" && type === "paper" && papers.has(id)) return { type, id };
      if (typeof id === "string" && type === "note" && notePapers.has(id)) return { type, id };
      if (!source) {
        if (typeof id === "string" && type === "node" && await hasNode(id)) return { type, id };
        if ((type === "issue" || type === "pr") && typeof id === "number" && Number.isSafeInteger(id) && id > 0)
          return { type, id: String(id) };
        if (type === "code" && isText(id) && id !== "." && !id.includes("\\") &&
            !id.startsWith("/") && !id.endsWith("/") && !id.split("/").includes("..") && path.posix.normalize(id) === id)
          return { type, id };
      }
    }
    throw new Error(`invalid or unknown relation endpoint ${JSON.stringify(value)}`);
  }

  const relations = await readRecords("relation", async (id, data) => {
    const { kind, author, status, evidence } = data;
    if (typeof kind !== "string" || !/^[a-z][a-z0-9_]*$/.test(kind) ||
        !isAuthor(author) || (status !== "confirmed" && status !== "proposed") || !isText(evidence))
      throw new Error("invalid relation kind, author, status or evidence");
    const from = await endpoint(data.from, true);
    const to = await endpoint(data.to, false);
    return { record: { id, kind, author, status, evidence } satisfies Omit<PaperRelation, "endpoint" | "direction">, from, to };
  });

  function linkedPapers(end: ReadingEndpoint) {
    if (end.type === "paper") return [end.id];
    return end.type === "note" ? notePapers.get(end.id)! : [];
  }

  for (const { record, from, to } of relations) {
    const sources = new Set(linkedPapers(from));
    for (const id of sources) {
      papers.get(id)!.relations.push({
        ...record, endpoint: to, direction: "outgoing",
        viaNote: from.type === "note" ? from.id : undefined,
      });
    }
    for (const id of linkedPapers(to)) {
      if (sources.has(id)) continue;
      papers.get(id)!.relations.push({
        ...record, endpoint: from, direction: "incoming",
        viaNote: to.type === "note" ? to.id : undefined,
      });
    }
  }
  return Array.from(papers.values());
}
