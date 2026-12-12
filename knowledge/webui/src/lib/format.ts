import type { JsonValue } from "./types";

/**
 * Display formatting shared by the list, detail, graph and comparison views.
 * Every helper is locale-fixed ("ja-JP"), so the server render and the
 * browser render produce the same text. Callers keep the raw value for
 * tooltips, exports and exact tables.
 */
const LOCALE = "ja-JP";

/** Preserve structured measurements and booleans at every display/export boundary. */
export function formatValue(value: unknown, missing = "—"): string {
  if (value == null) return missing;
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

/**
 * A compact number for scanning lists. Integers stay exact. Other values keep
 * six significant digits, or two decimals from 1,000 up so that large
 * non-integers never read as integers. Non-finite values are shown verbatim.
 */
export function compactNumber(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  if (Number.isInteger(value)) return value.toLocaleString(LOCALE);
  return Math.abs(value) >= 1000
    ? value.toLocaleString(LOCALE, { maximumFractionDigits: 2 })
    : value.toLocaleString(LOCALE, { maximumSignificantDigits: 6 });
}

/** A measurement for lists and graph nodes; non-numbers use {@link formatValue}. */
export function formatMetric(value: JsonValue | undefined): string {
  return typeof value === "number" ? compactNumber(value) : formatValue(value);
}

/** Calendar month of an ISO day (`YYYY-MM-DD`), or null when the day is not ISO. */
export function monthKey(day: string): string | null {
  return /^\d{4}-\d{2}-\d{2}$/.test(day) ? day.slice(0, 7) : null;
}

export function monthLabel(key: string): string {
  const [year, month] = key.split("-");
  return `${year}年${Number(month)}月`;
}

/** `MM/DD` of an ISO day; anything else is shown verbatim. */
export function shortDay(day: string): string {
  return /^\d{4}-\d{2}-\d{2}$/.test(day) ? `${day.slice(5, 7)}/${day.slice(8, 10)}` : day;
}

/** Stored UTC record times (`YYYY-MM-DDTHH:MM:SSZ`) shown without conversion. */
export function formatUtcTimestamp(value: string): string {
  return value.replace("T", " ").replace("Z", " UTC");
}

/** Zero-padded sequence number used in node file names. */
export function sequenceLabel(sequence: number): string {
  return String(sequence).padStart(6, "0");
}

export function issueNumbers(issue: number | number[] | undefined): number[] {
  return issue == null ? [] : [issue].flat();
}

/** Host of an absolute URL without `www.`, for labelling primary sources. */
export function sourceHost(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}
