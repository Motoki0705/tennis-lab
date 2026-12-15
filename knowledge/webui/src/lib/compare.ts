import { formatValue } from "./format";
import type { JsonValue } from "./types";

/** One condition or measurement across the compared experiments. */
export interface ComparisonRow {
  key: string;
  /** Display text per experiment, in the caller's order; missing is "—". */
  values: string[];
  /** Raw values per experiment (undefined when the experiment lacks the key). */
  raw: (JsonValue | undefined)[];
  /** True when the experiments do not all show the same text (a missing key counts). */
  differs: boolean;
  /** True when two experiments that record the key show different text. */
  conflict: boolean;
}

/**
 * Rows for every key that any experiment records, sorted by key. A key that
 * one experiment lacks differs from one it records; equality compares the
 * displayed text, so `1` and `"1"` are reported as equal only when they print
 * the same. No row is ranked: values from different evaluation conditions are
 * never ordered.
 */
export function comparisonRows(
  records: (Record<string, JsonValue> | undefined)[],
): ComparisonRow[] {
  const keys = Array.from(new Set(records.flatMap((r) => Object.keys(r ?? {})))).sort();
  return keys.map((key) => {
    const raw = records.map((r) => (r && Object.hasOwn(r, key) ? r[key] : undefined));
    const values = raw.map((value) => formatValue(value));
    const present = raw.map((value) => value !== undefined);
    const recorded = values.filter((_, i) => present[i]);
    const conflict = recorded.some((v) => v !== recorded[0]);
    return {
      key,
      values,
      raw,
      conflict,
      differs: records.length > 1 && (conflict || present.some((p) => p !== present[0])),
    };
  });
}
