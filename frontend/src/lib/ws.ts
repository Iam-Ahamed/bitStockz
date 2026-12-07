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

const WS_BASE = process.env.NEXT_PUBLIC_WS_URL || "ws://localhost:8000/ws/market";
const PUBLIC_API_KEY = process.env.NEXT_PUBLIC_API_KEY || "";

export function connectMarketStream(
  symbol: string,
  timeframe: string,
  onMessage: (msg: QuotePulseMessage) => void,
  onStatusChange?: (connected: boolean) => void,
  exchange = "NSE"
): () => void {
  let ws: WebSocket | null = null;

  try {
    const qs = new URLSearchParams({
      symbol,
      timeframe,
      exchange,
    });
    if (PUBLIC_API_KEY) {
      qs.set("api_key", PUBLIC_API_KEY);
    }
    ws = new WebSocket(`${WS_BASE}?${qs.toString()}`);
    ws.onopen = () => onStatusChange?.(true);
    ws.onclose = () => onStatusChange?.(false);
    ws.onerror = () => onStatusChange?.(false);
    ws.onmessage = (evt) => {
      try {
        const parsed = JSON.parse(evt.data) as QuotePulseMessage;
        onMessage(parsed);
      } catch {
        // Ignore malformed frame
      }
    };
  } catch {
    onStatusChange?.(false);
  }

  return () => {
    if (ws && ws.readyState <= WebSocket.OPEN) {
      ws.close();
    }
  };
}
