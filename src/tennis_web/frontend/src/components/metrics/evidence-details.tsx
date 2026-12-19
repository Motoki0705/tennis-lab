import { estimateRuleLabel, estimateTableLabel, isConflictReason, reasonLabel } from "@/lib/contract/statistics-copy";
import type { EstimatedInputGroup, MetricEvidence } from "@/lib/contract/types";

type InputEvidence = Pick<MetricEvidence, "estimatedInputCount" | "estimatedInputBreakdown">;

export function EstimateDetails({ evidence }: { evidence: InputEvidence }) {
  const { estimatedInputCount: count, estimatedInputBreakdown: groups } = evidence;
  if (count === 0 && !groups?.length) return null;
  if (!groups || groups.some((g) => !Number.isInteger(g.count) || g.count < 1)
    || groups.reduce((total, g) => total + g.count, 0) !== count) {
    throw new Error("Inconsistent estimated input breakdown.");
  }

  const rules = new Map<string, EstimatedInputGroup[]>();
  for (const group of groups) {
    const entries = rules.get(group.rule) ?? [];
    entries.push(group);
    rules.set(group.rule, entries);
  }
  return (
    <div className="my-2 space-y-1 border-l-2 border-violet-300 pl-2 text-xs leading-relaxed text-muted-foreground">
      <p className="font-semibold text-violet-900">推定の根拠</p>
      <p>推定で補った入力 {count}件</p>
      <ul className="space-y-1.5">
        {[...rules].map(([rule, entries]) => (
          <li key={rule}>
            <p className="font-medium text-foreground">
              {estimateRuleLabel(rule)} <span className="whitespace-nowrap tabular-nums">{entries.reduce((n, g) => n + g.count, 0)}件</span>
            </p>
            {entries.map(({ table, reason, count }) => (
              <p key={`${table}/${reason}`}>
                出所　{estimateTableLabel(table)}{entries.length > 1 && `（${count}件）`} ・ {reasonLabel(reason)}
              </p>
            ))}
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Related rates can have the same inputs. Show the breakdown once without adding the counts across cells. */
export function SharedEstimateDetails({ cells, subject }: { cells: (InputEvidence & { label: string })[]; subject?: string }) {
  const groups = Map.groupBy(cells.filter((cell) => cell.estimatedInputCount > 0),
    (cell) => JSON.stringify([cell.estimatedInputCount, cell.estimatedInputBreakdown]));
  return [...groups].map(([key, group]) => (
    <div key={key} className="mt-2">
      <p className="font-medium text-foreground">
        {subject && `${subject}　`}{group.length === cells.length && cells.length > 1
          ? "各項目に共通" : group.map(({ label }) => label).join("・")}
      </p>
      <EstimateDetails evidence={group[0]} />
    </div>
  ));
}

export function HoldReasons({ counts = {}, excluded = {}, unavailable, unit = "件" }: {
  counts?: Record<string, number>;
  excluded?: Record<string, number>;
  unavailable?: string;
  unit?: string;
}) {
  // Unavailable values can include both exclusions and holds. A scalar can
  // still have a conflict among the observations left out of its strict value.
  const codes = new Set([
    ...Object.keys(counts),
    ...Object.keys(excluded).filter(isConflictReason),
    ...(unavailable?.split(",").map((s) => s.trim()).filter(Boolean) ?? []),
  ]);
  const conflicts: string[] = [];
  const others: string[] = [];
  for (const code of codes) {
    const n = (counts[code] ?? 0) + (excluded[code] ?? 0);
    const text = `${reasonLabel(code)}${n ? ` ${n}${unit}` : ""}`;
    (isConflictReason(code) ? conflicts : others).push(text);
  }
  return (
    <>
      {conflicts.length > 0 && (
        <div className="my-1 border-l-2 border-status-critical pl-2">
          <p className="font-semibold text-status-critical">矛盾</p>
          <ul>{[...new Set(conflicts)].map((label) => <li key={label}>{label}</li>)}</ul>
        </div>
      )}
      {others.length > 0 && (
        <ul className="list-disc space-y-1 pl-4">
          {[...new Set(others)].map((label) => <li key={label}>{label}</li>)}
        </ul>
      )}
    </>
  );
}
