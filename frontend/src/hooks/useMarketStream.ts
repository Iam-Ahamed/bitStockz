"use client";

import { useEffect, useRef, useState } from "react";
import { connectMarketStream, type QuotePulseMessage, type WsConnectionState } from "@/lib/ws";

export interface UseMarketStreamHandlers {
  onQuotePulse?: (msg: QuotePulseMessage) => void;
  onSignalAlert?: (msg: QuotePulseMessage) => void;
  onMonitoringAlert?: (msg: QuotePulseMessage) => void;
  onRefreshCompleted?: (msg: QuotePulseMessage) => void;
}

/** Shared hook managing WebSocket connection state, live pulse price, and slice-scoped event routing. */
export function useMarketStream(
  symbol: string,
  timeframe: string,
  exchange: string,
  handlers: UseMarketStreamHandlers
) {
  const [wsState, setWsState] = useState<WsConnectionState>("reconnecting");
  const [livePulsePrice, setLivePulsePrice] = useState<number | null>(null);
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  useEffect(() => {
    setLivePulsePrice(null);
    return connectMarketStream(
      symbol,
      timeframe,
      (msg) => {
        if (msg.event === "QUOTE_PULSE" && msg.symbol === symbol && msg.last_price) {
          setLivePulsePrice(msg.last_price);
          handlersRef.current.onQuotePulse?.(msg);
        } else if (msg.event === "TRADING_SIGNAL_ALERT") {
          handlersRef.current.onSignalAlert?.(msg);
        } else if (msg.event === "MONITORING_ALERT" && msg.alert) {
          handlersRef.current.onMonitoringAlert?.(msg);
        } else if (msg.event === "REFRESH_COMPLETED" || msg.event === "SCAN_COMPLETED") {
          handlersRef.current.onRefreshCompleted?.(msg);
        }
      },
      undefined,
      exchange,
      { onStateChange: setWsState }
    );
  }, [symbol, timeframe, exchange]);

  return {
    wsState,
    wsConnected: wsState === "connected",
    livePulsePrice,
    setLivePulsePrice,
  };
}
