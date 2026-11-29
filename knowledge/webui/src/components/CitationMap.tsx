"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import dagre from "dagre";
import ReactFlow, {
  Background,
  MarkerType,
  MiniMap,
  Position,
  useNodesInitialized,
  useReactFlow,
  type Edge,
  type Node,
  type ReactFlowInstance,
} from "reactflow";
import "reactflow/dist/style.css";
import { CITATION_ROLES, ROLE_LABELS, TEXT_LABELS } from "@/lib/citation-types";
import type {
  CitationPaper,
  CitationRole,
  CitationSearch,
} from "@/lib/citation-types";
import type { CitationRelation } from "@/lib/citations";
import { identificationPending } from "@/lib/citations";
import {
  citationMapStatus,
  citationMapView,
  INITIAL_MAP_SCOPE,
  MAP_FULL_NODE_LIMIT,
  MAP_NEIGHBOR_STEP,
  relationTargetId,
  revealMore,
  type CitationMapScope,
} from "@/lib/citation-view";
import {
  ROLE_COLORS,
  SHORT_ROLES,
  UNDECIDED_COLOR,
  relationColor,
} from "./citationStyle";

const NODE_W = 228;
const NODE_H = 96;
/** Draw the minimap only when there is something to navigate. */
const MINIMAP_NODES = 12;

/** Fit target: one node and its drawn neighbours, or every drawn node (null). */
type FitTarget = { id: string | null; nonce: number };

function motion(): number {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ? 0
    : 280;
}

function FitController({
  nonce,
  nodes,
  drawn,
}: {
  nonce: number;
  /** Nodes to fit, or null for every drawn node. */
  nodes: string[] | null;
  drawn: string[];
}) {
  const flow = useReactFlow();
  const ready = useNodesInitialized();
  const key = (nodes ?? drawn).join(",");
  useEffect(() => {
    if (!ready) return;
    void flow.fitView({
      padding: 0.16,
      maxZoom: 1,
      minZoom: 0.02,
      duration: motion(),
      nodes: nodes?.map((id) => ({ id })),
    });
    // `key` stands for `nodes`; refit when the target or drawn set changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, nonce, key, flow]);
  return null;
}

export function CitationMap({
  root,
  search,
  relations,
  role,
  selected,
  detailOpen,
  onSelect,
  expanded,
  onExpanded,
  onShowList,
}: {
  root: CitationPaper;
  search: CitationSearch;
  relations: CitationRelation[];
  role: CitationRole | "";
  selected: string;
  /** The paper detail is actually shown (a selection may be out of scope). */
  detailOpen: boolean;
  /** Open a paper; `from` is the control the user pressed. */
  onSelect: (id: string, from: HTMLElement) => void;
  expanded: boolean;
  onExpanded: (expanded: boolean) => void;
  onShowList: () => void;
}) {
  const canvas = useRef<HTMLDivElement>(null);
  const [instance, setInstance] = useState<ReactFlowInstance | null>(null);
  const [scope, setScope] = useState<CitationMapScope>(INITIAL_MAP_SCOPE);
  const [target, setTarget] = useState<FitTarget>({ id: null, nonce: 0 });
  const view = useMemo(
    () => citationMapView(relations, search, selected, scope),
    [relations, search, selected, scope],
  );
  const drawn = useMemo(() => new Set(view.nodeIds), [view]);
  const selectedNode = selected && drawn.has(selected) ? selected : "";
  const focus = useCallback(
    (id: string | null) => setTarget((t) => ({ id, nonce: t.nonce + 1 })),
    [],
  );

  // Keep a selection's neighbourhood after its detail closes.
  useEffect(() => {
    if (!selected) return;
    setScope((s) =>
      selected in s.revealed
        ? s
        : { ...s, revealed: { ...s.revealed, [selected]: MAP_NEIGHBOR_STEP } },
    );
  }, [selected]);
  // On a large map, move to the selection wherever it was chosen.
  useEffect(() => {
    if (selectedNode && view.large)
      setTarget((t) => ({ id: selectedNode, nonce: t.nonce + 1 }));
  }, [selectedNode, view.large]);
  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    let frame = 0;
    let first = true;
    const observer = new ResizeObserver(() => {
      if (first) {
        first = false;
        return;
      }
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() =>
        setTarget((t) => ({ ...t, nonce: t.nonce + 1 })),
      );
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, []);
  useEffect(() => {
    if (!expanded) return;
    const exit = (event: KeyboardEvent) => {
      // With a detail open, Escape closes the detail first.
      if (event.key === "Escape" && !detailOpen) onExpanded(false);
    };
    window.addEventListener("keydown", exit);
    return () => window.removeEventListener("keydown", exit);
  }, [expanded, detailOpen, onExpanded]);

  const fitNodes = useMemo(() => {
    if (!target.id || !drawn.has(target.id)) return null;
    const ids = new Set([target.id]);
    for (const rel of view.relations) {
      const to = relationTargetId(rel);
      if (rel.source.id === target.id) ids.add(to);
      if (to === target.id) ids.add(rel.source.id);
    }
    return [...ids];
  }, [target, view, drawn]);

  const { nodes, edges } = useMemo(() => {
    const papers = new Map([[root.id, root]]);
    const unresolved = new Map<string, CitationRelation>();
    for (const rel of view.relations) {
      papers.set(rel.source.id, rel.source);
      if (rel.target) papers.set(rel.target.id, rel.target);
      else unresolved.set(relationTargetId(rel), rel);
    }
    const layout = new dagre.graphlib.Graph();
    layout.setGraph({
      rankdir: "LR",
      nodesep: 28,
      ranksep: 150,
      marginx: 15,
      marginy: 15,
    });
    layout.setDefaultEdgeLabel(() => ({}));
    for (const id of view.nodeIds)
      layout.setNode(id, { width: NODE_W, height: NODE_H });
    for (const rel of view.relations)
      layout.setEdge(rel.source.id, relationTargetId(rel));
    dagre.layout(layout);
    const onPath = new Set(view.path);
    const pathNodes = new Set(
      view.relations
        .filter((rel) => onPath.has(rel.id))
        .flatMap((rel) => [rel.source.id, relationTargetId(rel)]),
    );
    const edges: Edge[] = view.relations.map((rel) => {
      const to = relationTargetId(rel);
      const color = relationColor(rel.roles, role);
      const strong =
        onPath.has(rel.id) ||
        (!!selectedNode &&
          (rel.source.id === selectedNode || to === selectedNode));
      return {
        id: rel.id,
        source: rel.source.id,
        target: to,
        label: rel.roles.length
          ? rel.roles.map((r) => SHORT_ROLES[r]).join(" / ")
          : "役割未確定",
        style: {
          stroke: color,
          strokeWidth: strong ? 2.8 : 1.5,
          strokeDasharray: rel.roles.length ? undefined : "5 4",
          opacity: selectedNode && !strong ? 0.45 : 1,
        },
        labelStyle: { fill: "#dcefe8", fontSize: 11 },
        labelBgStyle: { fill: "#142830", fillOpacity: 0.92 },
        labelBgPadding: [5, 3] as [number, number],
        labelBgBorderRadius: 4,
        markerEnd: { type: MarkerType.ArrowClosed, color },
        ariaLabel: `${rel.source.title} → ${rel.target?.title ?? "未同定"}: ${rel.roles.map((r) => ROLE_LABELS[r]).join(" / ") || "役割未確定"}`,
      };
    });
    const nodes: Node[] = view.nodeIds.map((id) => {
      const paper = papers.get(id);
      const rel = paper ? undefined : unresolved.get(id);
      if (!paper && !rel)
        throw new Error(`citation map node ${id} has no data`);
      const title = paper ? paper.title : rel!.references[0].citation;
      const selection = paper ? paper.id : rel!.source.id;
      const hidden = view.hidden[id];
      const position = layout.node(id);
      const classes = [
        "citation-flow-node",
        id === root.id ? "root" : "",
        paper && paper.id === selected ? "selected" : "",
        paper ? `text-${paper.text_status}` : "unresolved",
        pathNodes.has(id) ? "on-path" : "",
      ];
      return {
        id,
        position: { x: position.x - NODE_W / 2, y: position.y - NODE_H / 2 },
        sourcePosition: Position.Right,
        targetPosition: Position.Left,
        className: classes.filter(Boolean).join(" "),
        style: { width: NODE_W, padding: 0, pointerEvents: "all" as const },
        data: {
          label: (
            <div className="citation-node-body">
              <button
                className="citation-node"
                onClick={(event) => onSelect(selection, event.currentTarget)}
                aria-label={`${paper?.title ?? "未同定の参考文献"} の引用詳細`}
              >
                <span className="citation-node-flags">
                  {id === root.id && <b className="flag-root">起点</b>}
                  <span className="flag-text">
                    {paper ? TEXT_LABELS[paper.text_status] : "未同定"}
                  </span>
                  {paper && identificationPending(paper) && (
                    <span className="flag-pending">照会未完了</span>
                  )}
                </span>
                <strong>{title}</strong>
                <span className="citation-node-meta">
                  {paper
                    ? `${paper.year ?? "年不明"} · ${paper.external_ids.doi ?? paper.external_ids.arxiv ?? paper.id}`
                    : rel!.references[0].ref_id}
                </span>
              </button>
              {hidden > 0 && (
                <button
                  className="citation-node-more"
                  title={`未表示の関係 ${hidden} 件（最大 ${MAP_NEIGHBOR_STEP} 件ずつ追加）`}
                  aria-label={`${title} の未表示の関係 ${hidden} 件から最大 ${MAP_NEIGHBOR_STEP} 件を地図に追加`}
                  onClick={() => {
                    setScope((s) =>
                      revealMore(relations, search, selected, s, id),
                    );
                    focus(id);
                  }}
                >
                  +{hidden}
                </button>
              )}
            </div>
          ),
        },
      };
    });
    return { nodes, edges };
  }, [
    root,
    view,
    relations,
    search,
    role,
    selected,
    selectedNode,
    onSelect,
    focus,
  ]);

  const omitted = view.total.relations - view.relations.length;
  const status = citationMapStatus(view, scope);
  const reset = () => {
    setScope(INITIAL_MAP_SCOPE);
    focus(null);
  };
  const roles = CITATION_ROLES.filter((r) =>
    view.relations.some((rel) => rel.roles.includes(r)),
  );
  return (
    <div className={`citation-map-frame ${expanded ? "expanded" : ""}`}>
      <div className="citation-map-bar">
        <p
          className="citation-scope"
          role="status"
          aria-live="polite"
          aria-label="地図の表示範囲"
        >
          <strong>{status.label}</strong>
          <span>
            関係 <b>{view.relations.length}</b> / {view.total.relations}
          </span>
          <span>
            論文 <b>{view.drawnNodes.papers}</b> / {view.total.papers}
          </span>
          {view.total.unresolved > 0 && (
            <span>
              未同定の参考文献 <b>{view.drawnNodes.unresolved}</b> /{" "}
              {view.total.unresolved}
            </span>
          )}
          {omitted > 0 && (
            <span className="citation-omitted">省略 {omitted} 関係</span>
          )}
        </p>
        <div
          className="citation-map-tools"
          role="toolbar"
          aria-label="地図の操作"
        >
          <button onClick={() => focus(root.id)}>起点へ</button>
          <button
            onClick={() => focus(selectedNode)}
            disabled={!selectedNode}
            title={
              selected && !selectedNode
                ? "選択論文はこの役割の地図に含まれません"
                : undefined
            }
          >
            選択論文へ
          </button>
          <button onClick={() => focus(null)}>全体表示</button>
          <button
            aria-label="縮小"
            onClick={() => void instance?.zoomOut({ duration: motion() })}
          >
            −
          </button>
          <button
            aria-label="拡大"
            onClick={() => void instance?.zoomIn({ duration: motion() })}
          >
            ＋
          </button>
          <button
            className="citation-expand"
            aria-pressed={expanded}
            onClick={() => onExpanded(!expanded)}
          >
            {expanded ? "拡大表示を閉じる (Esc)" : "拡大表示"}
          </button>
        </div>
      </div>
      {view.large && (
        <div className="citation-scope-panel">
          <div className="citation-scope-row">
            <p className="citation-note">
              {view.full
                ? `全${view.total.relations}関係を描画中。ズームとミニマップで移動できます。`
                : `初期表示は探索で到達した論文間の関係（最大${MAP_FULL_NODE_LIMIT}論文）と起点の主な関係${MAP_NEIGHBOR_STEP}件。各論文の「+数」で${MAP_NEIGHBOR_STEP}件ずつ追加します。`}
            </p>
            <div className="citation-scope-actions">
              {status.offerAll && (
                <button
                  className="primary"
                  onClick={() => {
                    setScope((s) => ({ ...s, all: true }));
                    focus(null);
                  }}
                >
                  全{view.total.relations}関係を地図に表示
                </button>
              )}
              {status.offerReset && (
                <button onClick={reset}>探索の骨格に戻す</button>
              )}
              <button onClick={onShowList}>関係一覧で全件を読む</button>
            </div>
          </div>
          {view.sources.length > 0 && (
            <div
              className="citation-source-chips"
              role="group"
              aria-label="引用元の論文"
            >
              <span>引用元</span>
              {view.sources.map((source) => (
                <button
                  key={source.id}
                  className={source.drawn ? "drawn" : ""}
                  aria-label={`${source.title}: ${source.relations} 関係${source.hidden ? `（未表示 ${source.hidden}）` : ""}を地図で表示`}
                  onClick={() => {
                    if (!source.drawn || source.hidden)
                      setScope((s) =>
                        source.drawn
                          ? revealMore(
                              relations,
                              search,
                              selected,
                              s,
                              source.id,
                            )
                          : {
                              ...s,
                              revealed: {
                                ...s.revealed,
                                [source.id]: MAP_NEIGHBOR_STEP,
                              },
                            },
                      );
                    focus(source.id);
                  }}
                >
                  <span className="citation-source-title">{source.title}</span>
                  <b>{source.relations}</b>
                  {source.hidden > 0 && <small>未表示 {source.hidden}</small>}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
      <div ref={canvas} className="citation-canvas" aria-label="引用マップ">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onInit={setInstance}
          fitView
          fitViewOptions={{ padding: 0.16, maxZoom: 1 }}
          minZoom={0.02}
          maxZoom={1.6}
          nodesDraggable={false}
          nodesConnectable={false}
          nodesFocusable={false}
          edgesFocusable={false}
          elementsSelectable={false}
        >
          <FitController
            nonce={target.nonce}
            nodes={fitNodes}
            drawn={view.nodeIds}
          />
          <Background color="#2a4149" gap={24} />
          {view.nodeIds.length > MINIMAP_NODES && (
            <MiniMap
              pannable
              zoomable
              ariaLabel="引用マップの縮小図"
              nodeColor={(n) =>
                n.className?.includes("selected")
                  ? "#f2d49b"
                  : n.className?.includes("root")
                    ? "#e2b45e"
                    : "#3d7470"
              }
              maskColor="rgba(5, 12, 16, 0.7)"
              style={{ background: "#0d1a20" }}
            />
          )}
        </ReactFlow>
      </div>
      <div className="citation-legend" aria-label="地図の凡例">
        {(role ? [role] : roles).map((r) => (
          <span key={r}>
            <i style={{ background: ROLE_COLORS[r] }} />
            {SHORT_ROLES[r]}
          </span>
        ))}
        {view.relations.some((rel) => !rel.roles.length) && (
          <span>
            <i className="dashed" style={{ borderColor: UNDECIDED_COLOR }} />
            役割未確定
          </span>
        )}
        <span>
          <i className="node root" />
          起点
        </span>
        <span>
          <i className="node selected" />
          選択中
        </span>
        <span>
          <i className="node unresolved" />
          未同定
        </span>
        <span>
          <i className="node failed" />
          本文取得失敗
        </span>
      </div>
    </div>
  );
}
