export type NodeType = "run" | "group";
export type JsonValue =
  | string
  | number
  | boolean
  | null
  | JsonValue[]
  | { [key: string]: JsonValue };

export type Relation = { to: string; rel?: string };

/**
 * A knowledge node as the browser receives it for every list, graph, filter
 * and comparison. The rendered findings, artifacts and reproduction record
 * are fetched per node from `/api/nodes/<id>` (see {@link NodeDetail}).
 */
export interface KnowledgeNode {
  id: string;
  type: NodeType;
  title: string;
  task: string;
  sequence: number;
  recordedAt: string;
  dateSource?: string;
  papers: string[];
  searchText: string;
  file: string;
  issue?: number | number[];
  provider?: string;
  date?: string;
  status?: string;
  config?: Record<string, JsonValue>;
  metrics?: Record<string, JsonValue>;
  parents: string[];
  members: string[];
  relations: Relation[];
  tags: string[];
  /** Set when knowledge/runs/<id>/curves.png exists; served via /api/curves/<id>. */
  curvesUrl?: string;
}

/** The per-node record loaded when a detail opens. */
export interface NodeDetail {
  id: string;
  bodyHtml: string;
  artifacts?: Record<string, JsonValue>;
  repro?: Record<string, JsonValue>;
}

export type EdgeKind = "parent" | "member" | "relation";

export interface KnowledgeEdge {
  id: string;
  source: string;
  target: string;
  kind: EdgeKind;
  label?: string;
}

/** A level-2 or level-3 heading of the research summary, for its contents list. */
export interface SummaryHeading {
  id: string;
  level: 2 | 3;
  text: string;
}

/** A research topic from `registry/tasks.yaml`. */
export interface TaskInfo {
  id: string;
  status: "active" | "retired";
  module?: string;
  since?: string;
  successor?: string;
  note?: string;
}

export interface KnowledgeGraph {
  nodes: KnowledgeNode[];
  linkedNodes: KnowledgeNode[];
  papers: Paper[];
  summaryHtml: string;
  summaryToc: SummaryHeading[];
  /** Registered topics keyed by task ID. */
  tasks: Record<string, TaskInfo>;
  citations: import("./citation-types").CitationLoadResult;
}

export type ReadingStatus = "read" | "unverified";
export type ReadingAuthor = "user" | "ai";
export type NoteWriter = ReadingAuthor | "user-edited";

export interface PaperNote {
  id: string;
  writer: NoteWriter;
  recordedAt: string;
  bodyHtml: string;
  /** Plain-text preview of the note body for lists. */
  excerpt: string;
  /** Every paper the note is attached to, in stored order. */
  paperIds: string[];
}

export type ReadingEndpoint = {
  type: "paper" | "note" | "node" | "code" | "issue" | "pr";
  id: string;
};

export interface PaperRelation {
  id: string;
  kind: string;
  author: ReadingAuthor;
  status: "confirmed" | "proposed";
  evidence: string;
  endpoint: ReadingEndpoint;
  direction: "incoming" | "outgoing";
  viaNote?: string;
}

/** One stored reading-state record, in stored order. */
export interface ReadingEvent {
  status: ReadingStatus;
  author: ReadingAuthor;
  date?: string;
}

export interface Paper {
  id: string;
  readingStatus: ReadingStatus;
  readDate: string | null;
  reading: ReadingEvent[];
  file: string;
  title: string;
  year: number;
  authors: string[];
  source: string;
  summaries: string[];
  adoptions: Record<string, { author: ReadingAuthor; reason: string }[]>;
  externalIds: Record<string, string>;
  bodyHtml: string;
  notes: PaperNote[];
  relations: PaperRelation[];
}

export type PaperSearchMatch = Pick<Paper, "id" | "readingStatus" | "readDate">;
