"use client";

import { useMemo, useState } from "react";
import type { KnowledgeNode } from "@/lib/types";
import { comparisonRows, type ComparisonRow } from "@/lib/compare";
import { metricsCsv } from "@/lib/explorer";
import { sequenceLabel } from "@/lib/format";
import { taskLabel } from "@/lib/filter-labels";
import { Icon } from "./Icon";
import { StatusPill } from "./TimelineView";

function download(nodes: KnowledgeNode[]) {
  const url = URL.createObjectURL(
    new Blob(["﻿" + metricsCsv(nodes)], { type: "text/csv;charset=utf-8" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = "experiment-comparison.csv";
  a.click();
  URL.revokeObjectURL(url);
}

function Rows({ title, rows, columns }: { title: string; rows: ComparisonRow[]; columns: number }) {
  return (
    <tbody>
      <tr className="comparison-group">
        <th scope="rowgroup" colSpan={columns + 1}>
          {title} <span className="count">{rows.length}</span>
        </th>
      </tr>
      {rows.length === 0 && (
        <tr>
          <td colSpan={columns + 1} className="muted">
            表示する項目はありません。
          </td>
        </tr>
      )}
      {rows.map((row) => (
        <tr
          key={row.key}
          data-key={row.key}
          data-differs={row.differs || undefined}
          data-conflict={row.conflict || undefined}
        >
          <th scope="row">
            {row.conflict ? (
              <span className="diff-mark" title="記録された値が異なります">
                <span className="visually-hidden">値が異なる</span>
              </span>
            ) : (
              row.differs && (
                <span className="diff-mark diff-mark--partial" title="一部の実験だけが記録しています">
                  <span className="visually-hidden">一部のみ記録</span>
                </span>
              )
            )}
            {row.key}
          </th>
          {row.values.map((value, i) => (
            <td key={i} data-missing={row.raw[i] === undefined || undefined}>
              {value}
            </td>
          ))}
        </tr>
      ))}
    </tbody>
  );
}

export function CompareView({
  nodes,
  onOpen,
  onRemove,
  onClear,
  onBrowse,
}: {
  nodes: KnowledgeNode[];
  onOpen: (id: string) => void;
  onRemove: (id: string) => void;
  onClear: () => void;
  onBrowse: () => void;
}) {
  const [diffOnly, setDiffOnly] = useState(false);
  const metrics = useMemo(() => comparisonRows(nodes.map((n) => n.metrics)), [nodes]);
  const config = useMemo(() => comparisonRows(nodes.map((n) => n.config)), [nodes]);
  const pick = (rows: ComparisonRow[]) => (diffOnly ? rows.filter((r) => r.differs) : rows);
  const differing = metrics.filter((r) => r.differs).length + config.filter((r) => r.differs).length;

  return (
    <div className="comparison">
      <div className="section-caption">
        <span className="section-count">{nodes.length} 件を比較</span>
        <div className="comparison-actions">
          <label className="switch">
            <input type="checkbox" checked={diffOnly} onChange={(e) => setDiffOnly(e.target.checked)} disabled={nodes.length < 2} />
            差分のある項目だけ表示（{differing}）
          </label>
          <button type="button" onClick={() => download(nodes)} disabled={!nodes.length}>
            <Icon name="arrowDown" />
            CSVを書き出す
          </button>
          <button type="button" onClick={onClear} disabled={!nodes.length}>
            選択を解除
          </button>
        </div>
      </div>
      <p className="comparison-note">
        <Icon name="info" />
        <span>
          データ・split・seed・評価指標の定義を確かめてから比べてください。評価条件の異なる値に自動の順位付けはしません。
          <span className="comparison-legend">
            <span className="diff-mark" aria-hidden="true" />
            値が異なる
            <span className="diff-mark diff-mark--partial" aria-hidden="true" />
            一部の実験だけが記録
          </span>
        </span>
      </p>
      {!nodes.length ? (
        <div className="empty-state">
          <Icon name="compare" size={28} />
          <h3>比較する実験がありません</h3>
          <p>実験一覧の各行にある「比較」にチェックを入れると、最大4件まで並べられます。</p>
          <button type="button" className="btn btn--primary" onClick={onBrowse}>
            実験一覧へ
          </button>
        </div>
      ) : (
        <div className="table-scroll">
          <table className="comparison-table">
            <thead>
              <tr>
                <th scope="col" className="comparison-corner">
                  項目
                </th>
                {nodes.map((n) => (
                  <th scope="col" key={n.id}>
                    <div className="comparison-head">
                      <div className="comparison-head__meta">
                        <StatusPill node={n} />
                        <span>
                          {taskLabel(n.task)} #{sequenceLabel(n.sequence)}
                        </span>
                      </div>
                      <button type="button" className="comparison-title" onClick={() => onOpen(n.id)}>
                        {n.title}
                      </button>
                      <small>{n.date ?? `${n.recordedAt}（登録日）`}</small>
                      <button
                        type="button"
                        className="text-button"
                        aria-label={`${n.title} を比較から外す`}
                        onClick={() => onRemove(n.id)}
                      >
                        <Icon name="close" size={12} />
                        外す
                      </button>
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <Rows title="指標" rows={pick(metrics)} columns={nodes.length} />
            <Rows title="設定" rows={pick(config)} columns={nodes.length} />
          </table>
        </div>
      )}
    </div>
  );
}
