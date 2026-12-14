/** Small formatting helpers shared by the terminal views. */

export type Tone = "gain" | "loss" | "flat";

export const toneText: Record<Tone, string> = {
  gain: "text-gain",
  loss: "text-loss",
  flat: "text-ink-3",
};

export const toneBg: Record<Tone, string> = {
  gain: "bg-gain",
  loss: "bg-loss",
  flat: "bg-ink-3",
};

export function toneOf(n: number | null | undefined): Tone {
  if (n === null || n === undefined || Number.isNaN(n) || n === 0) return "flat";
  return n > 0 ? "gain" : "loss";
}

/** "PRE_OPEN" -> "Pre open", "HIGH_VOLATILITY" -> "High volatility" */
export function humanize(value: string | null | undefined): string {
  if (!value) return "—";
  const s = value.replace(/_/g, " ").toLowerCase();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export function fmtPrice(n: number | null | undefined): string {
  if (n === null || n === undefined) return "—";
  return `₹${n.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function fmtIndex(n: number | null | undefined): string {
  if (n === null || n === undefined) return "—";
  return n.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

export function fmtPct(n: number | null | undefined, digits = 2): string {
  if (n === null || n === undefined) return "—";
  return `${n > 0 ? "+" : ""}${n.toFixed(digits)}%`;
}

export function fmtTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit" });
}

export const FRESHNESS_LABEL: Record<string, string> = {
  LIVE: "Live",
  DELAYED: "Delayed",
  HISTORICAL_EOD: "End of day",
  UNAVAILABLE: "Unavailable",
};
