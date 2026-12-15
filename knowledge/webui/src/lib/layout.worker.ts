import { layoutGraph, type LayoutEdge, type LayoutNode, type Placement } from "./layout";

export type LayoutRequest = { nodes: LayoutNode[]; edges: LayoutEdge[] };
export type LayoutResponse = { ok: true; placements: Placement[] } | { ok: false; error: string };

// Runs the graph layout off the main thread: hundreds of nodes take a second
// or more, which would otherwise freeze typing in the filters.
const scope = self as unknown as {
  onmessage: ((event: MessageEvent<LayoutRequest>) => void) | null;
  postMessage(message: LayoutResponse): void;
};

scope.onmessage = (event) => {
  let response: LayoutResponse;
  try {
    response = { ok: true, placements: layoutGraph(event.data.nodes, event.data.edges) };
  } catch (error) {
    response = { ok: false, error: error instanceof Error ? error.message : String(error) };
  }
  scope.postMessage(response);
};
