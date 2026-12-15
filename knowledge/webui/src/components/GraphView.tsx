"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import ReactFlow, {
  Background,
  Controls,
  MarkerType,
  MiniMap,
  Panel,
  useReactFlow,
  useStore,
  type Edge,
  type Node,
} from "reactflow";
import "reactflow/dist/style.css";
import { buildEdges } from "@/lib/graph-edges";
import type { LayoutEdge, Placement } from "@/lib/layout";
import type { LayoutRequest, LayoutResponse } from "@/lib/layout.worker";
import type { KnowledgeNode } from "@/lib/types";
import { nodeTypes } from "./nodeTypes";

const GRAPH_MIN_ZOOM = 0.005;

const PROVIDERS = ["claude", "codex", "gemini", "human"] as const;
const STATUSES: [string, string][] = [
  ["done", "完了"],
  ["failed", "失敗"],
  ["running", "実行中"],
  ["planned", "計画中"],
];

/** Everything the layout reads from the nodes, so equal keys mean equal layouts. */
function layoutKey(nodes: readonly KnowledgeNode[]): string {
  return nodes.map((n) => `${n.id}:${n.type}:${n.members.join("+")}:${n.parents.join("+")}`).join(",");
}

// Recent layouts, so returning to the graph or to an earlier filter is instant.
const layoutCache = new Map<string, Placement[]>();
const LAYOUT_CACHE_SIZE = 6;
const LAYOUT_DELAY_MS = 60;
function remember(key: string, placements: Placement[]) {
  layoutCache.delete(key);
  layoutCache.set(key, placements);
  while (layoutCache.size > LAYOUT_CACHE_SIZE) layoutCache.delete(layoutCache.keys().next().value!);
}

type Shown = { key: string; nodes: readonly KnowledgeNode[]; placements: Placement[] };

/**
 * Lays the nodes out in a worker. Until a new layout arrives, the last one
 * stays on screen and `pending` is set; a failed layout is reported, never
 * replaced by another layout.
 */
function useGraphLayout(nodes: readonly KnowledgeNode[]) {
  const key = useMemo(() => layoutKey(nodes), [nodes]);
  const latest = useRef(nodes);
  latest.current = nodes;
  const [done, setDone] = useState<Shown | null>(null);
  const [failure, setFailure] = useState<{ key: string; message: string } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const cached = layoutCache.get(key);

  useEffect(() => {
    if (layoutCache.has(key)) return;
    const current = latest.current;
    let worker: Worker | null = null;
    // A short wait lets fast typing settle on one layout.
    const timer = window.setTimeout(() => {
      worker = new Worker(new URL("../lib/layout.worker.ts", import.meta.url));
      worker.onmessage = (event: MessageEvent<LayoutResponse>) => {
        worker?.terminate();
        if (event.data.ok) {
          remember(key, event.data.placements);
          setDone({ key, nodes: current, placements: event.data.placements });
        } else {
          setFailure({ key, message: event.data.error });
        }
      };
      worker.onerror = (event) => {
        worker?.terminate();
        setFailure({ key, message: event.message || "レイアウト用のワーカーを起動できませんでした。" });
      };
      const edges: LayoutEdge[] = buildEdges(current)
        .filter((e) => e.kind === "parent")
        .map(({ source, target }) => ({ source, target }));
      const request: LayoutRequest = {
        nodes: current.map(({ id, type, members }) => ({ id, type, members })),
        edges,
      };
      worker.postMessage(request);
    }, LAYOUT_DELAY_MS);
    // A newer node set or leaving the graph cancels the layout in flight.
    return () => {
      window.clearTimeout(timer);
      worker?.terminate();
    };
  }, [key, attempt]);

  const shown: Shown | null = cached ? { key, nodes, placements: cached } : done;
  return {
    shown,
    pending: shown?.key !== key,
    error: failure?.key === key ? failure.message : null,
    retry: () => {
      setFailure(null);
      setAttempt((n) => n + 1);
    },
  };
}

/** Pans to the opened node when it lies outside the visible area. */
function KeepSelectedInView({ id }: { id: string | null }) {
  const flow = useReactFlow();
  const width = useStore((s) => s.width);
  const height = useStore((s) => s.height);
  useEffect(() => {
    if (!id) return;
    const node = flow.getNode(id);
    if (!node?.positionAbsolute || !node.width || !node.height) return;
    const { x, y, zoom } = flow.getViewport();
    const left = node.positionAbsolute.x * zoom + x;
    const top = node.positionAbsolute.y * zoom + y;
    const inside = left >= 0 && top >= 0 && left + node.width * zoom <= width && top + node.height * zoom <= height;
    if (inside) return;
    flow.setCenter(node.positionAbsolute.x + node.width / 2, node.positionAbsolute.y + node.height / 2, {
      zoom: Math.max(zoom, 0.55),
      duration: 300,
    });
    // Only a change of the opened node pans; zooming by hand afterwards is left alone.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);
  return null;
}

export function GraphView({
  nodes,
  selected,
  onSelect,
}: {
  nodes: KnowledgeNode[];
  selected: string | null;
  onSelect: (id: string) => void;
}) {
  const [relations, setRelations] = useState(false);
  const [legend, setLegend] = useState(true);
  const { shown, pending, error, retry } = useGraphLayout(nodes);

  const flowNodes = useMemo(() => {
    if (!shown) return [];
    const byId = new Map(shown.nodes.map((n) => [n.id, n]));
    return shown.placements.map(
      (p): Node<KnowledgeNode> => ({
        id: p.id,
        type: p.kind === "group" ? "groupNode" : "runNode",
        data: byId.get(p.id)!,
        position: p.position,
        ...(p.parent ? { parentNode: p.parent, extent: "parent" as const } : {}),
        ...(p.size ? { style: { width: p.size.w, height: p.size.h } } : {}),
        ...(p.id === selected ? { selected: true } : {}),
      }),
    );
  }, [shown, selected]);

  const flowEdges = useMemo(() => {
    if (!shown) return [];
    // A run drawn inside a group is already connected to it by containment.
    const parentOf = new Map(shown.placements.flatMap((p) => (p.parent ? [[p.id, p.parent] as const] : [])));
    return buildEdges(shown.nodes)
      .filter((e) => e.kind === "parent" || (relations && e.kind === "relation"))
      .filter((e) => parentOf.get(e.target) !== e.source && parentOf.get(e.source) !== e.target)
      .map(
        (e): Edge => ({
          id: e.id,
          source: e.source,
          target: e.target,
          label: e.label,
          className: `kg-edge kg-edge--${e.kind}`,
          markerEnd: { type: MarkerType.ArrowClosed },
        }),
      );
  }, [shown, relations]);

  // Enter on a focused node opens it, like a click (React Flow only selects).
  function onKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    if (event.key !== "Enter") return;
    const target = (event.target as HTMLElement).closest<HTMLElement>(".react-flow__node");
    const id = target?.dataset.id;
    if (id) {
      event.preventDefault();
      onSelect(id);
    }
  }

  if (error) {
    return (
      <div className="graph-container graph-container--message" role="alert">
        <p>グラフを配置できませんでした: {error}</p>
        <button type="button" className="btn btn--small" onClick={retry}>
          もう一度配置する
        </button>
      </div>
    );
  }
  if (!shown) {
    return (
      <div className="graph-container graph-container--message" role="status">
        グラフを配置しています（{nodes.length.toLocaleString("ja-JP")} 件）…
      </div>
    );
  }
  return (
    <div className="graph-container" onKeyDown={onKeyDown} aria-busy={pending || undefined}>
      {pending && (
        <p className="graph-pending" role="status">
          新しい条件でグラフを配置しています…
        </p>
      )}
      <ReactFlow
        // A new node set mounts a new canvas, which fits it to the view.
        key={shown.key}
        nodes={flowNodes}
        edges={flowEdges}
        nodeTypes={nodeTypes}
        onNodeClick={(_, n) => onSelect(n.id)}
        fitView
        // Low enough that the initial fit and the fit button include every
        // node of the full library (hundreds of experiments).
        minZoom={GRAPH_MIN_ZOOM}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        onlyRenderVisibleElements
      >
        <Background gap={24} size={1.2} />
        <Controls showInteractive={false} />
        <MiniMap pannable zoomable ariaLabel="知識グラフの縮小図" />
        <KeepSelectedInView id={selected} />
        <Panel position="top-left" className="graph-panel">
          <label className="graph-toggle">
            <input type="checkbox" checked={relations} onChange={(e) => setRelations(e.target.checked)} />
            比較・確認などの関連線を表示
          </label>
          <button
            type="button"
            className="text-button graph-legend-toggle"
            aria-expanded={legend}
            onClick={() => setLegend((open) => !open)}
          >
            凡例
          </button>
          {legend && (
            <div className="graph-legend" aria-label="凡例" role="group">
              <div>
                <span className="legend-title">記録者</span>
                {PROVIDERS.map((p) => (
                  <span key={p} className="provider-chip" data-provider={p}>
                    {p}
                  </span>
                ))}
                <span className="provider-chip">その他</span>
              </div>
              <div>
                <span className="legend-title">状態</span>
                {STATUSES.map(([status, label]) => (
                  <span key={status} className="legend-status">
                    <span className={`status-dot ${status}`} />
                    {label}
                  </span>
                ))}
              </div>
              <div>
                <span className="legend-title">線と枠</span>
                <span className="legend-line">前提 → 後続</span>
                {relations && <span className="legend-line legend-line--relation">関連</span>}
                <span className="legend-group">グループ</span>
              </div>
            </div>
          )}
        </Panel>
      </ReactFlow>
    </div>
  );
}
