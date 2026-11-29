"use client";
import { useMemo, useState } from "react";
import ReactFlow, {
  Background,
  Controls,
  MarkerType,
  MiniMap,
} from "reactflow";
import "reactflow/dist/style.css";
import { layoutGraph } from "@/lib/layout";
import type { KnowledgeGraph } from "@/lib/types";
import { nodeTypes } from "./nodeTypes";

const GRAPH_MIN_ZOOM = 0.005;

export function GraphView({
  graph,
  onSelect,
}: {
  graph: KnowledgeGraph;
  onSelect: (id: string) => void;
}) {
  const [relations, setRelations] = useState(false);
  const { nodes, edges } = useMemo(() => {
    const ids = new Set(graph.nodes.map((n) => n.id));
    const visibleEdges = graph.edges.filter(
      (e) =>
        ids.has(e.source) &&
        ids.has(e.target) &&
        (e.kind === "parent" || (relations && e.kind === "relation")),
    );
    return {
      nodes: layoutGraph(
        graph.nodes,
        visibleEdges.filter((e) => e.kind === "parent"),
      ),
      edges: visibleEdges.map((e) => ({
        ...e,
        label: e.label,
        style: {
          stroke: e.kind === "relation" ? "#8b83cb" : "#7f98a6",
          strokeDasharray: e.kind === "relation" ? "5 4" : undefined,
        },
        markerEnd: { type: MarkerType.ArrowClosed, color: "#7f98a6" },
      })),
    };
  }, [graph, relations]);
  return (
    <div className="graph-container">
      <label className="graph-toggle">
        <input
          type="checkbox"
          checked={relations}
          onChange={(e) => setRelations(e.target.checked)}
        />{" "}
        比較・確認などの関連線を表示
      </label>
      <ReactFlow
        key={`${graph.nodes.map((n) => n.id).join(",")}`}
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodeClick={(_, n) => onSelect(n.id)}
        fitView
        // Low enough that the initial fit and the fit button include every
        // node of the full library (hundreds of experiments).
        minZoom={GRAPH_MIN_ZOOM}
        nodesDraggable={false}
        nodesConnectable={false}
        onlyRenderVisibleElements
      >
        <Background color="#293846" gap={24} />
        <Controls />
        <MiniMap
          pannable
          zoomable
          ariaLabel="知識グラフの縮小図"
          nodeColor="#508f85"
          maskColor="rgba(5, 12, 16, 0.7)"
          style={{ background: "#0d1a20" }}
        />
      </ReactFlow>
    </div>
  );
}
