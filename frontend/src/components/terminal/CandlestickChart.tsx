"use client";

import { useEffect, useRef, useState } from "react";
import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  createChart,
  createSeriesMarkers,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type LogicalRange,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import type {
  CandleBar,
  ChartOverlays,
  DataQualityOut,
  FreshnessStatus,
  RiskPlan,
} from "@/types/market";

interface CandlestickChartProps {
  symbol: string;
  timeframe: string;
  candles: CandleBar[];
  riskPlan: RiskPlan | null;
  overlays?: ChartOverlays | null;
  freshnessStatus: FreshnessStatus;
  dataSource: string;
  quality?: DataQualityOut | null;
  loading: boolean;
  livePulsePrice?: number | null;
}

export function CandlestickChart({
  symbol,
  timeframe,
  candles,
  riskPlan,
  overlays,
  freshnessStatus,
  dataSource,
  quality,
  loading,
  livePulsePrice,
}: CandlestickChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const subContainerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const subChartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volumeSeriesRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const ema9Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const ema21Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const ema50Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const vwapRef = useRef<ISeriesApi<"Line"> | null>(null);
  const avwapRef = useRef<ISeriesApi<"Line"> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);
  const markersApiRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);

  const [showEMA, setShowEMA] = useState(true);
  const [showVWAP, setShowVWAP] = useState(true);
  const [showSR, setShowSR] = useState(true);
  const [showOBFVG, setShowOBFVG] = useState(true);
  const [showLiq, setShowLiq] = useState(true);
  const [showStructure, setShowStructure] = useState(true);
  const [showAvwap, setShowAvwap] = useState(true);
  const [subPane, setSubPane] = useState<"NONE" | "RSI" | "MACD" | "ADX" | "ATR">("RSI");

  // 1. Initialize main chart ONCE (no full teardown on overlay/candle updates)
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const chart = createChart(container, {
      width: container.clientWidth,
      height: 400,
      layout: {
        background: { type: ColorType.Solid, color: "#0b0f17" },
        textColor: "#94a3b8",
        fontFamily: "var(--font-mono), monospace",
      },
      grid: {
        vertLines: { color: "rgba(30, 41, 59, 0.45)" },
        horzLines: { color: "rgba(30, 41, 59, 0.45)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: "#38bdf8", width: 1, style: 2 },
        horzLine: { color: "#38bdf8", width: 1, style: 2 },
      },
      rightPriceScale: { borderColor: "#1e293b" },
      timeScale: { borderColor: "#1e293b", timeVisible: true, secondsVisible: false },
    });
    chartRef.current = chart;

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#10b981",
      downColor: "#ef4444",
      borderVisible: false,
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    });
    candleSeriesRef.current = candleSeries;

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "volume",
    });
    chart.priceScale("volume").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
    volumeSeriesRef.current = volumeSeries;

    ema9Ref.current = chart.addSeries(LineSeries, { color: "#38bdf8", lineWidth: 1, title: "EMA 9" });
    ema21Ref.current = chart.addSeries(LineSeries, { color: "#f59e0b", lineWidth: 1, title: "EMA 21" });
    ema50Ref.current = chart.addSeries(LineSeries, { color: "#fb7185", lineWidth: 1, lineStyle: 1, title: "EMA 50" });
    vwapRef.current = chart.addSeries(LineSeries, { color: "#a78bfa", lineWidth: 1, lineStyle: 2, title: "VWAP" });
    avwapRef.current = chart.addSeries(LineSeries, { color: "#ec4899", lineWidth: 1, lineStyle: 1, title: "AVWAP" });
    markersApiRef.current = createSeriesMarkers(candleSeries, []);

    const handleRangeSync = (range: LogicalRange | null) => {
      if (range && subChartRef.current) {
        try {
          subChartRef.current.timeScale().setVisibleLogicalRange(range);
        } catch {
          // Ignore sync mismatch during pane rebuild
        }
      }
    };
    chart.timeScale().subscribeVisibleLogicalRangeChange(handleRangeSync);

    const handleResize = () => {
      if (containerRef.current && chartRef.current) {
        chartRef.current.applyOptions({ width: containerRef.current.clientWidth });
      }
    };
    window.addEventListener("resize", handleResize);

    return () => {
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(handleRangeSync);
      window.removeEventListener("resize", handleResize);
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      priceLinesRef.current = [];
      markersApiRef.current = null;
    };
  }, []);

  // 2. Sync OHLCV candles, indicator curves, S/R, Liquidity Pools, and OB/FVG bounding zones without tearing down chart
  useEffect(() => {
    const chart = chartRef.current;
    const candleSeries = candleSeriesRef.current;
    const volumeSeries = volumeSeriesRef.current;
    if (!chart || !candleSeries || !volumeSeries) return;

    // Clear previous horizontal price lines
    for (const pl of priceLinesRef.current) {
      try {
        candleSeries.removePriceLine(pl);
      } catch {
        // Ignore stale line
      }
    }
    priceLinesRef.current = [];

    if (candles.length === 0) {
      candleSeries.setData([]);
      volumeSeries.setData([]);
      ema9Ref.current?.setData([]);
      ema21Ref.current?.setData([]);
      ema50Ref.current?.setData([]);
      vwapRef.current?.setData([]);
      avwapRef.current?.setData([]);
      markersApiRef.current?.setMarkers([]);
      return;
    }

    candleSeries.setData(
      candles.map((c) => ({
        time: c.time as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );
    volumeSeries.setData(
      candles.map((c) => ({
        time: c.time as UTCTimestamp,
        value: c.volume,
        color: c.close >= c.open ? "rgba(16, 185, 129, 0.28)" : "rgba(239, 68, 68, 0.28)",
      }))
    );

    ema9Ref.current?.setData(showEMA ? candles.filter((c) => c.ema_9 !== null).map((c) => ({ time: c.time as UTCTimestamp, value: c.ema_9 as number })) : []);
    ema21Ref.current?.setData(showEMA ? candles.filter((c) => c.ema_21 !== null).map((c) => ({ time: c.time as UTCTimestamp, value: c.ema_21 as number })) : []);
    ema50Ref.current?.setData(showEMA ? candles.filter((c) => c.ema_50 !== null).map((c) => ({ time: c.time as UTCTimestamp, value: c.ema_50 as number })) : []);
    vwapRef.current?.setData(showVWAP ? candles.filter((c) => c.vwap !== null).map((c) => ({ time: c.time as UTCTimestamp, value: c.vwap as number })) : []);

    const minTime = candles[0].time;
    const maxTime = candles[candles.length - 1].time;
    avwapRef.current?.setData(
      showAvwap && overlays?.anchored_vwap?.length
        ? overlays.anchored_vwap.filter((p) => p.time >= minTime && p.time <= maxTime).map((p) => ({ time: p.time as UTCTimestamp, value: p.value }))
        : []
    );

    if (showStructure && overlays?.bos_choch_markers?.length) {
      const markers: SeriesMarker<Time>[] = overlays.bos_choch_markers
        .filter((m) => m.confirmed && m.time >= minTime)
        .sort((a, b) => a.time - b.time)
        .map((m) => ({
          time: m.time as UTCTimestamp,
          position: m.direction === "BULLISH" ? "belowBar" : "aboveBar",
          color: m.direction === "BULLISH" ? "#10b981" : "#ef4444",
          shape: m.direction === "BULLISH" ? "arrowUp" : "arrowDown",
          text: m.label,
        }));
      markersApiRef.current?.setMarkers(markers);
    } else {
      markersApiRef.current?.setMarkers([]);
    }

    const addLine = (opts: Parameters<ISeriesApi<"Candlestick">["createPriceLine"]>[0]) => {
      priceLinesRef.current.push(candleSeries.createPriceLine(opts));
    };

    if (showSR && overlays?.support_resistance?.length) {
      for (const lvl of overlays.support_resistance.slice(0, 4)) {
        if (!lvl.confirmed) continue;
        addLine({
          price: lvl.price,
          color: lvl.level_type === "SUPPORT" ? "rgba(16, 185, 129, 0.55)" : "rgba(239, 68, 68, 0.55)",
          lineWidth: 1,
          lineStyle: 3,
          axisLabelVisible: true,
          title: lvl.role_reversal ? `FLIP ${lvl.label}` : lvl.label,
        });
      }
    }

    if (showLiq && overlays?.liquidity_zones?.length) {
      for (const lq of overlays.liquidity_zones.slice(0, 4)) {
        if (!lq.confirmed) continue;
        addLine({
          price: lq.price,
          color: "rgba(56, 189, 248, 0.5)",
          lineWidth: 1,
          lineStyle: 1,
          axisLabelVisible: true,
          title: lq.label,
        });
      }
    }

    // Confirmed Order Blocks & FVG Zone Upper/Lower Bounds + CE midpoint
    if (showOBFVG && overlays) {
      for (const ob of (overlays.order_blocks || []).slice(-2)) {
        if (!ob.confirmed) continue;
        const color = ob.direction === "BULLISH" ? "rgba(34, 211, 238, 0.72)" : "rgba(244, 63, 94, 0.72)";
        addLine({ price: ob.high, color, lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: `${ob.label} HI` });
        addLine({ price: ob.low, color, lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: `${ob.label} LO` });
      }
      for (const fvg of (overlays.fvg_zones || []).slice(-2)) {
        if (!fvg.confirmed) continue;
        addLine({ price: fvg.high, color: "rgba(168, 85, 247, 0.68)", lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: `${fvg.label} HI` });
        addLine({ price: fvg.low, color: "rgba(168, 85, 247, 0.68)", lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: `${fvg.label} LO` });
        if (fvg.midpoint !== null) {
          addLine({ price: fvg.midpoint, color: "rgba(192, 132, 252, 0.5)", lineWidth: 1, lineStyle: 4, axisLabelVisible: false, title: `${fvg.label} CE` });
        }
      }
    }

    if (riskPlan && riskPlan.approved) {
      addLine({ price: riskPlan.entry_price, color: "#e2e8f0", lineWidth: 1, lineStyle: 0, axisLabelVisible: true, title: "ENTRY" });
      if (riskPlan.stop_loss) addLine({ price: riskPlan.stop_loss, color: "#ef4444", lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: "STOP" });
      if (riskPlan.target_1) addLine({ price: riskPlan.target_1, color: "#10b981", lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: "T1" });
      if (riskPlan.target_2) addLine({ price: riskPlan.target_2, color: "#38bdf8", lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: "T2" });
      if (riskPlan.target_3) addLine({ price: riskPlan.target_3, color: "#818cf8", lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: "T3" });
    }

    chart.timeScale().fitContent();
  }, [candles, riskPlan, overlays, showEMA, showVWAP, showSR, showOBFVG, showLiq, showStructure, showAvwap]);

  // 3. Real-time last candle update when live WS quote arrives
  useEffect(() => {
    const cs = candleSeriesRef.current;
    if (!cs || livePulsePrice === null || livePulsePrice === undefined || candles.length === 0) return;
    const last = candles[candles.length - 1];
    try {
      cs.update({
        time: last.time as UTCTimestamp,
        open: last.open,
        high: Math.max(last.high, livePulsePrice),
        low: Math.min(last.low, livePulsePrice),
        close: livePulsePrice,
      });
    } catch {
      // Ignore if time ordering shifted during switch
    }
  }, [livePulsePrice, candles]);

  // 4. Synchronized Sub-Pane Oscillator Chart (RSI / MACD / ADX / ATR)
  useEffect(() => {
    const subEl = subContainerRef.current;
    if (!subEl || subPane === "NONE" || candles.length === 0) {
      subChartRef.current = null;
      return;
    }

    const subChart = createChart(subEl, {
      width: subEl.clientWidth,
      height: 130,
      layout: {
        background: { type: ColorType.Solid, color: "#0b0f17" },
        textColor: "#94a3b8",
        fontFamily: "var(--font-mono), monospace",
      },
      grid: {
        vertLines: { color: "rgba(30, 41, 59, 0.35)" },
        horzLines: { color: "rgba(30, 41, 59, 0.35)" },
      },
      rightPriceScale: { borderColor: "#1e293b" },
      timeScale: { borderColor: "#1e293b", timeVisible: true, secondsVisible: false },
    });
    subChartRef.current = subChart;

    if (subPane === "RSI") {
      const s = subChart.addSeries(LineSeries, { color: "#38bdf8", lineWidth: 2, title: "RSI(14)" });
      s.setData(candles.filter((c) => c.rsi_14 !== undefined && c.rsi_14 !== null).map((c) => ({ time: c.time as UTCTimestamp, value: c.rsi_14 as number })));
      s.createPriceLine({ price: 70, color: "rgba(239,68,68,0.45)", lineWidth: 1, lineStyle: 2, title: "70" });
      s.createPriceLine({ price: 30, color: "rgba(16,185,129,0.45)", lineWidth: 1, lineStyle: 2, title: "30" });
    } else if (subPane === "MACD") {
      const hist = subChart.addSeries(HistogramSeries, { title: "Hist" });
      hist.setData(
        candles
          .filter((c) => c.macd_hist !== undefined && c.macd_hist !== null)
          .map((c) => ({
            time: c.time as UTCTimestamp,
            value: c.macd_hist as number,
            color: (c.macd_hist as number) >= 0 ? "rgba(16,185,129,0.55)" : "rgba(239,68,68,0.55)",
          }))
      );
      const macdLine = subChart.addSeries(LineSeries, { color: "#38bdf8", lineWidth: 1, title: "MACD" });
      macdLine.setData(candles.filter((c) => c.macd !== undefined && c.macd !== null).map((c) => ({ time: c.time as UTCTimestamp, value: c.macd as number })));
      const sigLine = subChart.addSeries(LineSeries, { color: "#f59e0b", lineWidth: 1, title: "Signal" });
      sigLine.setData(candles.filter((c) => c.macd_signal !== undefined && c.macd_signal !== null).map((c) => ({ time: c.time as UTCTimestamp, value: c.macd_signal as number })));
    } else if (subPane === "ADX") {
      const s = subChart.addSeries(LineSeries, { color: "#f59e0b", lineWidth: 2, title: "ADX(14)" });
      s.setData(candles.filter((c) => c.adx_14 !== undefined && c.adx_14 !== null).map((c) => ({ time: c.time as UTCTimestamp, value: c.adx_14 as number })));
      s.createPriceLine({ price: 25, color: "rgba(56,189,248,0.45)", lineWidth: 1, lineStyle: 2, title: "25 Trend" });
    } else if (subPane === "ATR") {
      const s = subChart.addSeries(LineSeries, { color: "#a78bfa", lineWidth: 2, title: "ATR(14)" });
      s.setData(candles.filter((c) => c.atr_14 !== undefined && c.atr_14 !== null).map((c) => ({ time: c.time as UTCTimestamp, value: c.atr_14 as number })));
    }

    const syncMainRange = chartRef.current?.timeScale().getVisibleLogicalRange();
    if (syncMainRange) {
      subChart.timeScale().setVisibleLogicalRange(syncMainRange);
    } else {
      subChart.timeScale().fitContent();
    }
    const handleSubRange = (range: LogicalRange | null) => {
      if (range && chartRef.current) {
        try {
          chartRef.current.timeScale().setVisibleLogicalRange(range);
        } catch {
          // Ignore sync mismatch
        }
      }
    };
    subChart.timeScale().subscribeVisibleLogicalRangeChange(handleSubRange);

    const onResizeSub = () => {
      if (subContainerRef.current) subChart.applyOptions({ width: subContainerRef.current.clientWidth });
    };
    window.addEventListener("resize", onResizeSub);
    return () => {
      subChart.timeScale().unsubscribeVisibleLogicalRangeChange(handleSubRange);
      window.removeEventListener("resize", onResizeSub);
      subChart.remove();
      subChartRef.current = null;
    };
  }, [candles, subPane]);

  const latestBar = candles[candles.length - 1];
  const prevBar = candles[candles.length - 2];
  const displayPrice = livePulsePrice ?? latestBar?.close ?? null;
  const chgPct =
    displayPrice !== null && prevBar?.close
      ? ((displayPrice / prevBar.close) - 1) * 100
      : null;

  return (
    <div className="rounded-lg border border-slate-800/90 bg-[#0f1623]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-2.5">
        <div className="flex items-center gap-3">
          <span className="font-mono text-sm font-bold text-slate-100">
            {symbol}
          </span>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
            {timeframe}
          </span>
          <span
            className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
              freshnessStatus === "LIVE"
                ? "bg-emerald-500/15 text-emerald-400"
                : freshnessStatus === "DELAYED"
                  ? "bg-amber-500/15 text-amber-300"
                  : freshnessStatus === "HISTORICAL_EOD"
                    ? "bg-sky-500/15 text-sky-300"
                    : "bg-red-500/15 text-red-400"
            }`}
          >
            {freshnessStatus} • {dataSource}
          </span>
          {displayPrice !== null && (
            <div className="flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-sm font-semibold text-slate-100">
                ₹{displayPrice.toLocaleString("en-IN", { minimumFractionDigits: 2 })}
              </span>
              {chgPct !== null && (
                <span
                  className={`text-xs font-medium ${
                    chgPct >= 0 ? "text-emerald-400" : "text-red-400"
                  }`}
                >
                  {chgPct >= 0 ? "+" : ""}
                  {chgPct.toFixed(2)}%
                </span>
              )}
            </div>
          )}
        </div>

        {/* Confirmed Chart Overlay & Indicator Toggles */}
        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
          {[
            { label: "EMA", on: showEMA, toggle: () => setShowEMA((v) => !v) },
            { label: "VWAP", on: showVWAP, toggle: () => setShowVWAP((v) => !v) },
            { label: "BOS/CHoCH", on: showStructure, toggle: () => setShowStructure((v) => !v) },
            { label: "S/R", on: showSR, toggle: () => setShowSR((v) => !v) },
            { label: "OB/FVG", on: showOBFVG, toggle: () => setShowOBFVG((v) => !v) },
            { label: "LIQ", on: showLiq, toggle: () => setShowLiq((v) => !v) },
            { label: "AVWAP", on: showAvwap, toggle: () => setShowAvwap((v) => !v) },
          ].map((btn) => (
            <button
              key={btn.label}
              type="button"
              onClick={btn.toggle}
              className={`rounded border px-1.5 py-0.5 transition ${
                btn.on
                  ? "border-sky-500/40 bg-sky-500/15 text-sky-300"
                  : "border-slate-800 bg-[#0b0f17] text-slate-500"
              }`}
            >
              {btn.label}
            </button>
          ))}
          <span className="mx-1 text-slate-700">|</span>
          {(["RSI", "MACD", "ADX", "ATR", "NONE"] as const).map((pane) => (
            <button
              key={pane}
              type="button"
              onClick={() => setSubPane(pane)}
              className={`rounded border px-1.5 py-0.5 transition ${
                subPane === pane
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  : "border-slate-800 bg-[#0b0f17] text-slate-500"
              }`}
            >
              {pane}
            </button>
          ))}
          {loading && <span className="ml-1 text-sky-400">Syncing...</span>}
        </div>
      </div>

      {quality?.is_stale && (
        <div className="border-b border-red-500/30 bg-red-500/10 px-4 py-1.5 text-[11px] text-red-300">
          STALE DATA WARNING: {quality.stale_reason || "Feed is stale; fresh directional signals blocked."}
        </div>
      )}

      <div className="relative p-2">
        <div ref={containerRef} className="h-[400px] w-full" />
        {subPane !== "NONE" && candles.length > 0 && (
          <div className="mt-1 border-t border-slate-800/80 pt-1">
            <div className="px-2 font-mono text-[9px] uppercase text-slate-500">
              Sub-Pane Indicator: {subPane}
            </div>
            <div ref={subContainerRef} className="h-[130px] w-full" />
          </div>
        )}
        {candles.length === 0 && !loading && (
          <div className="absolute inset-0 flex items-center justify-center text-xs text-slate-500">
            Live/historical candles unavailable for {symbol} ({timeframe}).
          </div>
        )}
      </div>
    </div>
  );
}
