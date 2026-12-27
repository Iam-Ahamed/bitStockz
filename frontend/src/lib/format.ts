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
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return `₹${n.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/** Indian compact rupee format: ₹10.00 lakh, ₹1.25 Cr, or ₹42,500 */
export function fmtRupeesCompact(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  const sign = n < 0 ? "-" : "";
  const abs = Math.abs(n);
  if (abs >= 1_00_00_000) return `${sign}₹${(abs / 1_00_00_000).toFixed(2)} Cr`;
  if (abs >= 1_00_000) return `${sign}₹${(abs / 1_00_000).toFixed(2)} lakh`;
  return `${sign}₹${abs.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
}

/** Plain-English directional arrow symbol so colour is never the sole cue. */
export function toneArrow(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n) || n === 0) return "—";
  return n > 0 ? "▲" : "▼";
}

/**
 * Strip raw database / network / traceback strings so users only see plain, safe messages.
 * Never exposes DB usernames, hosts, ports, or SQLAlchemy/psycopg2 details in the UI.
 */
export function sanitizeUiError(raw: string | null | undefined): string {
  if (!raw) return "Something went wrong. Please try again.";
  const lower = raw.toLowerCase();
  if (
    lower.includes("psycopg") ||
    lower.includes("sqlalchemy") ||
    lower.includes("operationalerror") ||
    lower.includes("password authentication failed") ||
    lower.includes("asyncpg") ||
    lower.includes("port 5432") ||
    lower.includes("bitstockz_app")
  ) {
    return "The local database isn't connected right now. File-based research views still work, and no real money is affected.";
  }
  if (
    lower.includes("failed to fetch") ||
    lower.includes("networkerror") ||
    lower.includes("err_connection_refused")
  ) {
    return "Can't reach the local data server. Make sure the backend is running, then click Refresh.";
  }
  if (lower.includes("timeout")) {
    return "The local data server took too long to respond. Please retry in a moment.";
  }
  return raw;
}

/** Non-advisory label for V3 paper-test actions. */
export function friendlyV3Action(action: string | null | undefined): string {
  const a = (action || "").toUpperCase();
  if (a === "BUY") return "Paper-test buy";
  if (a === "SELL" || a === "EXIT") return "Paper-test exit";
  if (a === "WAIT" || a === "HOLD") return "Hold / wait";
  return humanize(action);
}

export function fmtIndex(n: number | null | undefined): string {
  if (n === null || n === undefined) return "—";
  return n.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

export function fmtPct(n: number | null | undefined, digits = 2): string {
  if (n === null || n === undefined) return "—";
  return `${n > 0 ? "+" : ""}${n.toFixed(digits)}%`;
}

/** Human-friendly age from a number of seconds: 45s, 12m ago, 3h ago, 2d ago. */
export function fmtAge(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}

/** Translate internal market-session codes into simple phrases. */
export function friendlySession(code: string | null | undefined): string {
  if (!code) return "—";
  const c = code.toUpperCase();
  if (c.includes("WEEKEND")) return "Weekend · market closed";
  if (c.includes("OUTSIDE")) return "Outside market hours";
  if (c.includes("MORNING")) return "Morning active window";
  if (c.includes("CLOSING")) return "Closing hour";
  return humanize(code).replace(/Killzone/gi, "active window");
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

const STRATEGY_ACRONYMS: Record<string, string> = {
  smc: "SMC",
  ema: "EMA",
  rsi: "RSI",
  macd: "MACD",
  vwap: "VWAP",
  avwap: "AVWAP",
  adx: "ADX",
  atr: "ATR",
  fvg: "FVG",
  ict: "ICT",
  htf: "HTF",
  mtf: "MTF",
  orb: "ORB",
  bos: "BOS",
  ai: "AI",
};

/** Turn internal strategy ids into readable names: ST_EMA20_PULLBACK -> EMA20 pullback. */
export function friendlyStrategy(name: string | null | undefined): string {
  if (!name) return "—";
  const words = name
    .replace(/^(ST|SWING|INTRADAY|SCALPING)_/i, "")
    .split("_")
    .filter(Boolean);
  if (words.length === 0) return humanize(name);
  const out = words.map((w, i) => {
    const lower = w.toLowerCase();
    if (STRATEGY_ACRONYMS[lower]) return STRATEGY_ACRONYMS[lower];
    return i === 0 ? lower.charAt(0).toUpperCase() + lower.slice(1) : lower;
  });
  return out.join(" ");
}

const CATEGORY_LABELS: Record<string, string> = {
  AI_STRONG_BULLISH: "AI strong bullish",
  AI_STRONG_BEARISH: "AI strong bearish",
  SHORT_TERM_2_7D: "2–7 day ideas",
  SCALPING_OPPORTUNITIES: "Quick trades",
  INTRADAY_BREAKOUTS: "Same-day breakouts",
  SWING_MOMENTUM: "Multi-week momentum",
  SMC_BULLISH: "Big-player bullish",
  LIQUIDITY_SWEEP_WATCH: "Liquidity sweep watch",
  FVG_RETEST_WATCH: "Gap retest watch",
  VOLUME_EXPLOSION: "Volume spike",
  RELATIVE_STRENGTH_LEADERS: "Strong vs market",
  REVERSAL_WATCH: "Reversal watch",
  TWENTY_DAY_BREAKOUT: "20-day breakout",
  FIFTY_TWO_WEEK_HIGH_WATCH: "52-week high watch",
  LOW_RISK_OPPORTUNITY_WATCH: "Lower-risk watch",
  HIGH_VOLATILITY_WARNING: "High volatility warning",
};

/** Plain-English label for a screener quick-pick category id. */
export function friendlyCategory(id: string | null | undefined, fallback?: string | null): string {
  if (!id) return fallback ? humanize(fallback) : "—";
  return CATEGORY_LABELS[id] ?? (fallback ? humanize(fallback) : humanize(id));
}
