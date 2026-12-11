export type NodeType = "run" | "group";
export type JsonValue =
  | string
  | number
  | boolean
  | null
  | JsonValue[]
  | { [key: string]: JsonValue };

export type Relation = { to: string; rel?: string };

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
  artifacts?: Record<string, JsonValue>;
  parents: string[];
  members: string[];
  relations: Relation[];
  tags: string[];
  bodyHtml: string;
  /** Set when knowledge/runs/<id>/curves.png exists; served via /api/curves/<id>. */
  curvesUrl?: string;
}

export type EdgeKind = "parent" | "member" | "relation";

export interface KnowledgeEdge {
  id: string;
  source: string;
  target: string;
  kind: EdgeKind;
  label?: string;
}

export interface KnowledgeGraph {
  nodes: KnowledgeNode[];
  linkedNodes: KnowledgeNode[];
  edges: KnowledgeEdge[];
  papers: Paper[];
  summaryHtml: string;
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

export interface Paper {
  id: string;
  readingStatus: ReadingStatus;
  readDate: string | null;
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
