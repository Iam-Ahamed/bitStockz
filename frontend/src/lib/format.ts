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

export function fmtDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-IN", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function fmtProb(n: number | null | undefined, digits = 0): string {
  if (n === null || n === undefined) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

export const FRESHNESS_LABEL: Record<string, string> = {
  LIVE: "Live",
  DELAYED: "Delayed",
  HISTORICAL_EOD: "End of day",
  UNAVAILABLE: "Unavailable",
};

/** Translate technical market regimes into simple everyday phrases. */
export function friendlyRegime(regime: string | null | undefined): string {
  if (!regime) return "Unknown";
  const r = regime.toUpperCase();
  if (r.includes("STRONG_BULL")) return "Strong Uptrend";
  if (r.includes("WEAK_BULL")) return "Gentle Uptrend";
  if (r.includes("STRONG_BEAR")) return "Strong Downtrend";
  if (r.includes("WEAK_BEAR")) return "Gentle Downtrend";
  if (r.includes("SIDEWAYS")) return "Sideways / Flat";
  if (r.includes("LOW_VOL")) return "Calm Market";
  if (r.includes("HIGH_VOL")) return "Bumpy / Big Swings";
  if (r.includes("UNUSUAL")) return "Unusual Activity";
  return humanize(regime);
}

/** Short plain-English interpretation of India VIX (market fear gauge). */
export function friendlyVixLabel(vix: number | null | undefined): string {
  if (vix === null || vix === undefined || Number.isNaN(vix)) return "No reading";
  if (vix < 13) return "Very calm";
  if (vix < 18) return "Normal swings";
  if (vix < 24) return "Getting choppy";
  return "High fear · big swings";
}

/** Short plain-English interpretation of RSI (0-100 momentum score). */
export function friendlyRsiLabel(rsi: number): string {
  if (!Number.isFinite(rsi)) return "No reading";
  if (rsi >= 70) return "Hot (overbought)";
  if (rsi <= 30) return "Cool (oversold)";
  if (rsi >= 55) return "Gaining strength";
  if (rsi <= 45) return "Losing steam";
  return "Balanced";
}

/** Short plain-English interpretation of ADX (trend strength score). */
export function friendlyAdxLabel(adx: number): string {
  if (!Number.isFinite(adx)) return "No reading";
  if (adx >= 40) return "Very strong trend";
  if (adx >= 25) return "Clear trend";
  if (adx >= 18) return "Mild trend";
  return "Weak / choppy";
}

/** Non-advisory label for signal action badges (keeps API enum values unchanged). */
export function friendlyAction(action: string | null | undefined): string {
  const a = (action || "").toUpperCase();
  if (a === "BUY") return "Bullish setup (research)";
  if (a === "SELL") return "Bearish setup (research)";
  if (a === "WAIT") return "Wait / no setup";
  return humanize(action);
}
