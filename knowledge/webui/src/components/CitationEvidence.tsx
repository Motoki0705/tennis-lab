"use client";
import {
  DECISION_LABELS,
  IDENTIFICATION_LABELS,
  ROLE_LABELS,
} from "@/lib/citation-types";
import type { CitationReference } from "@/lib/citation-types";

export function Evidence({ reference }: { reference: CitationReference }) {
  return (
    <div className="citation-evidence">
      <div className="citation-badges">
        <b>{reference.ref_id}</b>
        <span
          className={`state-${reference.identification_status === "resolved" ? "ok" : "warn"}`}
        >
          {IDENTIFICATION_LABELS[reference.identification_status]}
        </span>
        <span
          className={`state-${reference.decision_status === "classified" ? "ok" : "warn"}`}
        >
          {DECISION_LABELS[reference.decision_status]}
        </span>
        {reference.roles.map((r) => (
          <span key={r} className={`role-badge role-${r}`}>
            {ROLE_LABELS[r]}
          </span>
        ))}
      </div>
      <p className="citation-original">{reference.citation}</p>
      <dl>
        <dt>判断理由</dt>
        <dd>{reference.reason}</dd>
        <dt>根拠の位置</dt>
        <dd>
          {reference.evidence.length ? (
            <ul>
              {reference.evidence.map((e) => (
                <li key={e}>{e}</li>
              ))}
            </ul>
          ) : (
            "根拠の記録なし"
          )}
        </dd>
      </dl>
      {reference.lookup && (
        <details className="citation-lookup">
          <summary>照会に使う情報</summary>
          <dl>
            <dt>題名</dt>
            <dd>{reference.lookup.title || "未記録"}</dd>
            <dt>年 / 著者</dt>
            <dd>
              {reference.lookup.year ?? "年不明"} /{" "}
              {reference.lookup.authors.join(", ") || "著者不明"}
            </dd>
            <dt>照会元リンク</dt>
            <dd>
              {reference.lookup.links.length
                ? reference.lookup.links.map((link) => (
                    <div key={link}>
                      <a href={link} target="_blank" rel="noreferrer">
                        {link}
                      </a>
                    </div>
                  ))
                : "リンクの記録なし"}
            </dd>
          </dl>
        </details>
      )}
    </div>
  );
}
