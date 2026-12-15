"use client";

import { useMemo } from "react";
import type { KnowledgeGraph } from "@/lib/types";
import { taskLabel } from "@/lib/filter-labels";
import { taskInfo } from "@/lib/tasks";
import { Icon } from "./Icon";

/**
 * The task rail. Counts follow the view: experiments and groups everywhere
 * except Papers, which counts the papers adopted for each task. A retired
 * task stays listed with its state as a description, so its name and count
 * remain the button's accessible name.
 */
export function Sidebar({
  graph,
  tasks,
  activeTask,
  countPapers,
  onTask,
  onHelp,
}: {
  graph: KnowledgeGraph;
  tasks: string[];
  activeTask: string;
  countPapers: boolean;
  onTask: (task: string) => void;
  onHelp: () => void;
}) {
  const counts = useMemo(() => {
    const nodes = new Map<string, number>();
    for (const n of graph.nodes) nodes.set(n.task, (nodes.get(n.task) ?? 0) + 1);
    const papers = new Map<string, number>();
    for (const p of graph.papers)
      for (const task of Object.keys(p.adoptions)) papers.set(task, (papers.get(task) ?? 0) + 1);
    return { nodes, papers };
  }, [graph]);
  const count = (task: string) => (countPapers ? counts.papers : counts.nodes).get(task) ?? 0;
  const total = countPapers ? graph.papers.length : graph.nodes.length;
  const active = tasks.filter((t) => taskInfo(graph.tasks, t)?.status !== "retired");
  const retired = tasks.filter((t) => taskInfo(graph.tasks, t)?.status === "retired");

  // A plain render function, not a nested component, so buttons keep their identity (and focus).
  function taskButton(task: string) {
    const info = taskInfo(graph.tasks, task);
    const n = count(task);
    const retiredTask = info?.status === "retired";
    const descId = `task-desc-${task}`;
    return (
      <li key={task}>
        <button
          type="button"
          className={`task-button ${activeTask === task ? "active" : ""}`}
          aria-current={activeTask === task ? "true" : undefined}
          aria-describedby={retiredTask ? descId : undefined}
          data-empty={n === 0 || undefined}
          title={info?.module ? `${taskLabel(task)} — ${info.module}` : undefined}
          onClick={() => onTask(task)}
        >
          <span className="task-name">{taskLabel(task)}</span>
          {retiredTask && (
            <span className="task-flag" aria-hidden="true">
              廃止
            </span>
          )}
          <b>{n.toLocaleString("ja-JP")}</b>
        </button>
        {retiredTask && (
          <span id={descId} hidden>
            廃止したタスク{info?.since ? `（${info.since}から）` : ""}
            {info?.successor ? `。後継は ${taskLabel(info.successor)}` : ""}
          </span>
        )}
      </li>
    );
  }

  return (
    <aside className="sidebar">
      <div className="brand">
        <span className="brand-logo" aria-hidden="true">
          TL
        </span>
        <span className="brand-text">
          <strong>研究ライブラリ</strong>
          <span>tennis-lab knowledge</span>
        </span>
      </div>
      <nav className="task-nav" aria-label="タスク">
        <p className="sidebar-label">
          <span>タスク</span>
          <span>{countPapers ? "採録論文" : "記録数"}</span>
        </p>
        <button
          type="button"
          className={`task-button task-button--all ${!activeTask ? "active" : ""}`}
          aria-current={!activeTask ? "true" : undefined}
          onClick={() => onTask("")}
        >
          <span className="task-name">すべてのタスク</span>
          <b>{total.toLocaleString("ja-JP")}</b>
        </button>
        <ul className="task-list">{active.map(taskButton)}</ul>
        {retired.length > 0 && (
          <>
            <p className="sidebar-label sidebar-label--sub">
              <span>廃止したタスク</span>
            </p>
            <ul className="task-list task-list--retired">{retired.map(taskButton)}</ul>
          </>
        )}
      </nav>
      <div className="sidebar-footer">
        <button type="button" className="text-button" onClick={onHelp}>
          <Icon name="keyboard" />
          ショートカット <kbd>?</kbd>
        </button>
      </div>
    </aside>
  );
}
