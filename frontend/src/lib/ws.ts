export interface QuotePulseMessage {
  event: "QUOTE_PULSE" | "TRADING_SIGNAL_ALERT" | "MONITORING_ALERT" | "REFRESH_COMPLETED" | "SCAN_COMPLETED";
  symbol?: string;
  exchange?: string;
  timeframe?: string;
  last_price?: number;
  change_pct?: number;
  volume?: number;
  market_status?: string;
  data_source?: string;
  freshness_status?: string;
  timestamp_utc?: string;
  action?: string;
  confidence_score?: number;
  exact_update_timestamp?: string;
  interval?: string;
  alert?: {
    alert_id: string;
    event_type: string;
    symbol: string;
    title: string;
    message: string;
    severity: string;
    created_at: string;
  };
}

export type WsConnectionState = "connected" | "reconnecting" | "offline";

export interface MarketStreamOptions {
  maxRetries?: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
  onStateChange?: (state: WsConnectionState) => void;
}

import { fetchWsTicket } from "./api";

const WS_BASE = process.env.NEXT_PUBLIC_WS_URL || "ws://localhost:8000/ws/market";

export function computeBackoffDelayMs(attempt: number, baseDelayMs = 1000, maxDelayMs = 30000): number {
  const exp = Math.min(maxDelayMs, baseDelayMs * Math.pow(2, attempt));
  const jitter = Math.floor(Math.random() * Math.min(500, exp * 0.25));
  return Math.min(maxDelayMs, exp + jitter);
}

export function connectMarketStream(
  symbol: string,
  timeframe: string,
  onMessage: (msg: QuotePulseMessage) => void,
  onStatusChange?: (connected: boolean) => void,
  exchange = "NSE",
  options: MarketStreamOptions = {}
): () => void {
  const maxRetries = options.maxRetries ?? 5;
  const baseDelayMs = options.baseDelayMs ?? 1000;
  const maxDelayMs = options.maxDelayMs ?? 30000;

  let ws: WebSocket | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;
  let attempt = 0;
  let closedByCaller = false;

  const emitState = (state: WsConnectionState) => {
    options.onStateChange?.(state);
    onStatusChange?.(state === "connected");
  };

  const scheduleReconnect = () => {
    if (closedByCaller) return;
    if (attempt >= maxRetries) {
      emitState("offline");
      return;
    }
    const delay = computeBackoffDelayMs(attempt, baseDelayMs, maxDelayMs);
    attempt += 1;
    emitState("reconnecting");
    retryTimer = setTimeout(() => {
      retryTimer = null;
      void connect();
    }, delay);
  };

  const connect = async () => {
    if (closedByCaller) return;
    try {
      const qs = new URLSearchParams({
        symbol,
        timeframe,
        exchange,
      });
      try {
        const res = await fetchWsTicket();
        if (res?.ticket) {
          qs.set("ticket", res.ticket);
        }
      } catch {
        // Fallback for unauthenticated dev mode when ticket issuance is unavailable
      }
      if (closedByCaller) return;
      ws = new WebSocket(`${WS_BASE}?${qs.toString()}`);
      ws.onopen = () => {
        attempt = 0;
        emitState("connected");
      };
      ws.onclose = () => {
        ws = null;
        scheduleReconnect();
      };
      ws.onerror = () => {
        if (ws && ws.readyState <= WebSocket.OPEN) {
          ws.close();
        }
      };
      ws.onmessage = (evt) => {
        try {
          const parsed = JSON.parse(evt.data) as QuotePulseMessage;
          onMessage(parsed);
        } catch {
          // Ignore malformed frame
        }
      };
    } catch {
      scheduleReconnect();
    }
  };

  void connect();

  return () => {
    closedByCaller = true;
    if (retryTimer !== null) {
      clearTimeout(retryTimer);
      retryTimer = null;
    }
    if (ws && ws.readyState <= WebSocket.OPEN) {
      ws.close();
    }
    emitState("offline");
  };
}
