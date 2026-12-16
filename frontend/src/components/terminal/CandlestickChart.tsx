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
  type CandlestickData,
  type HistogramData,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type LogicalRange,
  type MouseEventParams,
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
import { FRESHNESS_LABEL, fmtPct, fmtPrice, toneOf, toneText } from "@/lib/format";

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

/** Chart palette. Mirrors the CSS tokens in globals.css (canvas can't read CSS variables). */
const C = {
  panel: "#12171d",
  line: "#242c35",
  grid: "rgba(255, 255, 255, 0.045)",
  text: "#7d8896",
  accent: "#8fa3ff",
  gain: "#46d39a",
  loss: "#f77d76",
  ema9: "#8fa3ff",
  ema21: "#f0b45a",
  ema50: "#e58bb0",
  vwap: "#7fd3d8",
  avwap: "#c9a7ff",
};

type SubPane = "NONE" | "RSI" | "MACD" | "ADX" | "ATR";
type Legend = { o: number; h: number; l: number; c: number; v: number | null };

/**
 * lightweight-charts draws on a <canvas>, which cannot resolve `var(--font-mono)`.
 * Read the real font stack that next/font generated instead.
 */
function resolveMonoFont(el: HTMLElement): string {
  const v = getComputedStyle(el).getPropertyValue("--font-num").trim();
  return v || "ui-monospace, Menlo, monospace";
}

function baseOptions(el: HTMLElement) {
  return {
    autoSize: true,
    layout: {
      background: { type: ColorType.Solid, color: C.panel },
      textColor: C.text,
      fontFamily: resolveMonoFont(el),
      fontSize: 11,
    },
    grid: {
      vertLines: { color: C.grid },
      horzLines: { color: C.grid },
    },
    rightPriceScale: { borderColor: C.line },
    timeScale: { borderColor: C.line, timeVisible: true, secondsVisible: false },
  };
}

function fmtVol(v: number | null): string {
  if (v === null) return "—";
  if (v >= 1e7) return `${(v / 1e7).toFixed(2)} Cr`;
  if (v >= 1e5) return `${(v / 1e5).toFixed(2)} L`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)} K`;
  return v.toFixed(0);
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
  // Only re-fit the view when the dataset itself changes, not when an overlay is toggled.
  const fitKeyRef = useRef<string>("");

  const [showEMA, setShowEMA] = useState(true);
  const [showVWAP, setShowVWAP] = useState(true);
  const [showSR, setShowSR] = useState(true);
  const [showOBFVG, setShowOBFVG] = useState(true);
  const [showLiq, setShowLiq] = useState(true);
  const [showStructure, setShowStructure] = useState(true);
  const [showAvwap, setShowAvwap] = useState(true);
  const [subPane, setSubPane] = useState<SubPane>("RSI");
  const [hover, setHover] = useState<Legend | null>(null);

  // 1. Initialise the main chart once.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const chart = createChart(container, {
      ...baseOptions(container),
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: C.accent, width: 1, style: 2, labelBackgroundColor: "#323c47" },
        horzLine: { color: C.accent, width: 1, style: 2, labelBackgroundColor: "#323c47" },
      },
    });
    chartRef.current = chart;

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: C.gain,
      downColor: C.loss,
      borderVisible: false,
      wickUpColor: C.gain,
      wickDownColor: C.loss,
    });
    candleSeriesRef.current = candleSeries;

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "volume",
      lastValueVisible: false,
      priceLineVisible: false,
    });
    chart.priceScale("volume").applyOptions({ scaleMargins: { top: 0.84, bottom: 0 } });
    volumeSeriesRef.current = volumeSeries;

    const line = { lastValueVisible: false, priceLineVisible: false } as const;
    ema9Ref.current = chart.addSeries(LineSeries, { ...line, color: C.ema9, lineWidth: 1, title: "EMA 9" });
    ema21Ref.current = chart.addSeries(LineSeries, { ...line, color: C.ema21, lineWidth: 1, title: "EMA 21" });
    ema50Ref.current = chart.addSeries(LineSeries, { ...line, color: C.ema50, lineWidth: 1, lineStyle: 1, title: "EMA 50" });
    vwapRef.current = chart.addSeries(LineSeries, { ...line, color: C.vwap, lineWidth: 1, lineStyle: 2, title: "VWAP" });
    avwapRef.current = chart.addSeries(LineSeries, { ...line, color: C.avwap, lineWidth: 1, lineStyle: 1, title: "AVWAP" });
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

    const handleCrosshair = (param: MouseEventParams<Time>) => {
      const cs = candleSeriesRef.current;
      const vs = volumeSeriesRef.current;
      if (!cs || !param.time || !param.seriesData) {
        setHover(null);
        return;
      }
      const d = param.seriesData.get(cs) as CandlestickData<Time> | undefined;
      if (!d || !("open" in d)) {
        setHover(null);
        return;
      }
      const vol = vs ? (param.seriesData.get(vs) as HistogramData<Time> | undefined) : undefined;
      setHover({ o: d.open, h: d.high, l: d.low, c: d.close, v: vol?.value ?? null });
    };
    chart.subscribeCrosshairMove(handleCrosshair);

    return () => {
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(handleRangeSync);
      chart.unsubscribeCrosshairMove(handleCrosshair);
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      volumeSeriesRef.current = null;
      priceLinesRef.current = [];
      markersApiRef.current = null;
    };
  }, []);

  // 2. Push candles, indicator curves and overlays without tearing the chart down.
  useEffect(() => {
    const chart = chartRef.current;
    const candleSeries = candleSeriesRef.current;
    const volumeSeries = volumeSeriesRef.current;
    if (!chart || !candleSeries || !volumeSeries) return;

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
        color: c.close >= c.open ? "rgba(70, 211, 154, 0.22)" : "rgba(247, 125, 118, 0.22)",
      }))
    );

    const toLine = (pick: (c: CandleBar) => number | null | undefined) =>
      candles
        .filter((c) => pick(c) !== null && pick(c) !== undefined)
        .map((c) => ({ time: c.time as UTCTimestamp, value: pick(c) as number }));

    ema9Ref.current?.setData(showEMA ? toLine((c) => c.ema_9) : []);
    ema21Ref.current?.setData(showEMA ? toLine((c) => c.ema_21) : []);
    ema50Ref.current?.setData(showEMA ? toLine((c) => c.ema_50) : []);
    vwapRef.current?.setData(showVWAP ? toLine((c) => c.vwap) : []);

    const minTime = candles[0].time;
    const maxTime = candles[candles.length - 1].time;
    avwapRef.current?.setData(
      showAvwap && overlays?.anchored_vwap?.length
        ? overlays.anchored_vwap
            .filter((p) => p.time >= minTime && p.time <= maxTime)
            .map((p) => ({ time: p.time as UTCTimestamp, value: p.value }))
        : []
    );

    if (showStructure && overlays?.bos_choch_markers?.length) {
      const markers: SeriesMarker<Time>[] = overlays.bos_choch_markers
        .filter((m) => m.confirmed && m.time >= minTime)
        .sort((a, b) => a.time - b.time)
        .map((m) => ({
          time: m.time as UTCTimestamp,
          position: m.direction === "BULLISH" ? "belowBar" : "aboveBar",
          color: m.direction === "BULLISH" ? C.gain : C.loss,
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
          color: lvl.level_type === "SUPPORT" ? "rgba(70, 211, 154, 0.55)" : "rgba(247, 125, 118, 0.55)",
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
          color: "rgba(143, 163, 255, 0.5)",
          lineWidth: 1,
          lineStyle: 1,
          axisLabelVisible: true,
          title: lq.label,
        });
      }
    }

    if (showOBFVG && overlays) {
      for (const ob of (overlays.order_blocks || []).slice(-2)) {
        if (!ob.confirmed) continue;
        const color = ob.direction === "BULLISH" ? "rgba(127, 211, 216, 0.75)" : "rgba(229, 139, 176, 0.75)";
        addLine({ price: ob.high, color, lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: `${ob.label} HI` });
        addLine({ price: ob.low, color, lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: `${ob.label} LO` });
      }
      for (const fvg of (overlays.fvg_zones || []).slice(-2)) {
        if (!fvg.confirmed) continue;
        addLine({ price: fvg.high, color: "rgba(201, 167, 255, 0.7)", lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: `${fvg.label} HI` });
        addLine({ price: fvg.low, color: "rgba(201, 167, 255, 0.7)", lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: `${fvg.label} LO` });
        if (fvg.midpoint !== null) {
          addLine({ price: fvg.midpoint, color: "rgba(201, 167, 255, 0.45)", lineWidth: 1, lineStyle: 4, axisLabelVisible: false, title: `${fvg.label} CE` });
        }
      }
    }

    if (riskPlan && riskPlan.approved) {
      addLine({ price: riskPlan.entry_price, color: "#e9edf1", lineWidth: 1, lineStyle: 0, axisLabelVisible: true, title: "Entry" });
      if (riskPlan.stop_loss) addLine({ price: riskPlan.stop_loss, color: C.loss, lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: "Stop" });
      if (riskPlan.target_1) addLine({ price: riskPlan.target_1, color: C.gain, lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: "T1" });
      if (riskPlan.target_2) addLine({ price: riskPlan.target_2, color: C.accent, lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: "T2" });
      if (riskPlan.target_3) addLine({ price: riskPlan.target_3, color: C.avwap, lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: "T3" });
    }

    const fitKey = `${symbol}|${timeframe}|${minTime}|${candles.length}`;
    if (fitKeyRef.current !== fitKey) {
      fitKeyRef.current = fitKey;
      chart.timeScale().fitContent();
    }
  }, [candles, riskPlan, overlays, symbol, timeframe, showEMA, showVWAP, showSR, showOBFVG, showLiq, showStructure, showAvwap]);

  // 3. Real-time last candle update when a live quote arrives.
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

  // 4. Synchronised indicator pane (RSI / MACD / ADX / ATR).
  useEffect(() => {
    const subEl = subContainerRef.current;
    if (!subEl || subPane === "NONE" || candles.length === 0) {
      subChartRef.current = null;
      return;
    }

    const subChart = createChart(subEl, baseOptions(subEl));
    subChartRef.current = subChart;

    const num = (pick: (c: CandleBar) => number | null | undefined) =>
      candles
        .filter((c) => pick(c) !== undefined && pick(c) !== null)
        .map((c) => ({ time: c.time as UTCTimestamp, value: pick(c) as number }));

    if (subPane === "RSI") {
      const s = subChart.addSeries(LineSeries, { color: C.accent, lineWidth: 2, title: "RSI 14" });
      s.setData(num((c) => c.rsi_14));
      s.createPriceLine({ price: 70, color: "rgba(247,125,118,0.45)", lineWidth: 1, lineStyle: 2, title: "70" });
      s.createPriceLine({ price: 30, color: "rgba(70,211,154,0.45)", lineWidth: 1, lineStyle: 2, title: "30" });
    } else if (subPane === "MACD") {
      const hist = subChart.addSeries(HistogramSeries, { title: "Hist" });
      hist.setData(
        candles
          .filter((c) => c.macd_hist !== undefined && c.macd_hist !== null)
          .map((c) => ({
            time: c.time as UTCTimestamp,
            value: c.macd_hist as number,
            color: (c.macd_hist as number) >= 0 ? "rgba(70,211,154,0.55)" : "rgba(247,125,118,0.55)",
          }))
      );
      subChart.addSeries(LineSeries, { color: C.accent, lineWidth: 1, title: "MACD" }).setData(num((c) => c.macd));
      subChart.addSeries(LineSeries, { color: C.ema21, lineWidth: 1, title: "Signal" }).setData(num((c) => c.macd_signal));
    } else if (subPane === "ADX") {
      const s = subChart.addSeries(LineSeries, { color: C.ema21, lineWidth: 2, title: "ADX 14" });
      s.setData(num((c) => c.adx_14));
      s.createPriceLine({ price: 25, color: "rgba(143,163,255,0.45)", lineWidth: 1, lineStyle: 2, title: "25 trend" });
    } else if (subPane === "ATR") {
      subChart.addSeries(LineSeries, { color: C.avwap, lineWidth: 2, title: "ATR 14" }).setData(num((c) => c.atr_14));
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

    return () => {
      subChart.timeScale().unsubscribeVisibleLogicalRangeChange(handleSubRange);
      subChart.remove();
      subChartRef.current = null;
    };
  }, [candles, subPane]);

  const latestBar = candles[candles.length - 1];
  const prevBar = candles[candles.length - 2];
  const displayPrice = livePulsePrice ?? latestBar?.close ?? null;
  const chgPct =
    displayPrice !== null && prevBar?.close ? (displayPrice / prevBar.close - 1) * 100 : null;
  const legend: Legend | null =
    hover ??
    (latestBar
      ? { o: latestBar.open, h: latestBar.high, l: latestBar.low, c: displayPrice ?? latestBar.close, v: latestBar.volume }
      : null);

  const overlayToggles = [
    { label: "EMA", color: C.ema9, on: showEMA, toggle: () => setShowEMA((v) => !v), title: "Exponential moving averages 9, 21, 50" },
    { label: "VWAP", color: C.vwap, on: showVWAP, toggle: () => setShowVWAP((v) => !v), title: "Volume-weighted average price" },
    { label: "AVWAP", color: C.avwap, on: showAvwap, toggle: () => setShowAvwap((v) => !v), title: "Anchored VWAP" },
    { label: "Structure", color: C.gain, on: showStructure, toggle: () => setShowStructure((v) => !v), title: "Break of structure and change of character" },
    { label: "Support/Resistance", color: C.loss, on: showSR, toggle: () => setShowSR((v) => !v), title: "Confirmed support and resistance levels" },
    { label: "Order blocks / FVG", color: C.ema50, on: showOBFVG, toggle: () => setShowOBFVG((v) => !v), title: "Order blocks and fair value gaps" },
    { label: "Liquidity", color: C.accent, on: showLiq, toggle: () => setShowLiq((v) => !v), title: "Liquidity pools" },
  ];

  const freshDot =
    freshnessStatus === "LIVE"
      ? "bg-gain"
      : freshnessStatus === "DELAYED"
        ? "bg-warn"
        : freshnessStatus === "HISTORICAL_EOD"
          ? "bg-accent"
          : "bg-loss";

  return (
    <section className="overflow-hidden rounded-xl border border-line bg-panel">
      {/* Title + live price */}
      <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-2 px-4 pb-2 pt-3.5">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h2 className="num text-lg font-semibold tracking-tight text-ink">{symbol}</h2>
          <span className="num rounded bg-raised px-1.5 py-px text-xs text-ink-2">{timeframe}</span>
          {displayPrice !== null && (
            <span className="flex items-baseline gap-2">
              <span className="num text-xl font-semibold text-ink">{fmtPrice(displayPrice)}</span>
              {chgPct !== null && (
                <span className={`num text-sm font-medium ${toneText[toneOf(chgPct)]}`}>{fmtPct(chgPct)}</span>
              )}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 text-xs text-ink-2">
          <span className={`h-2 w-2 rounded-full ${freshDot}`} />
          {FRESHNESS_LABEL[freshnessStatus] ?? freshnessStatus}
          <span className="text-ink-3">via {dataSource}</span>
          {loading && <span className="text-accent">Syncing…</span>}
        </div>
      </div>

      {/* Crosshair legend */}
      <div className="num flex min-h-5 flex-wrap gap-x-4 gap-y-0.5 px-4 pb-2 text-xs">
        {legend ? (
          <>
            <span><span className="text-ink-3">O </span><span className="text-ink-2">{legend.o.toFixed(2)}</span></span>
            <span><span className="text-ink-3">H </span><span className="text-ink-2">{legend.h.toFixed(2)}</span></span>
            <span><span className="text-ink-3">L </span><span className="text-ink-2">{legend.l.toFixed(2)}</span></span>
            <span><span className="text-ink-3">C </span><span className="text-ink-2">{legend.c.toFixed(2)}</span></span>
            <span><span className="text-ink-3">Vol </span><span className="text-ink-2">{fmtVol(legend.v)}</span></span>
          </>
        ) : (
          <span className="text-ink-3">&nbsp;</span>
        )}
      </div>

      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-y border-line px-4 py-2">
        <div role="group" aria-label="Chart overlays" className="flex flex-wrap items-center gap-1.5">
          {overlayToggles.map((btn) => (
            <button
              key={btn.label}
              type="button"
              title={btn.title}
              aria-pressed={btn.on}
              onClick={btn.toggle}
              className={`flex items-center gap-1.5 rounded-md px-2 py-1 text-xs transition-colors ${
                btn.on ? "bg-raised text-ink" : "text-ink-3 hover:text-ink-2"
              }`}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: btn.on ? btn.color : "transparent", boxShadow: `inset 0 0 0 1.5px ${btn.color}` }}
              />
              {btn.label}
            </button>
          ))}
        </div>
        <div role="group" aria-label="Indicator pane" className="flex items-center rounded-lg bg-canvas p-0.5">
          {(["RSI", "MACD", "ADX", "ATR", "NONE"] as const).map((pane) => (
            <button
              key={pane}
              type="button"
              aria-pressed={subPane === pane}
              onClick={() => setSubPane(pane)}
              className={`rounded-md px-2 py-0.5 text-xs transition-colors ${
                subPane === pane ? "bg-raised font-medium text-ink" : "text-ink-3 hover:text-ink-2"
              }`}
            >
              {pane === "NONE" ? "Off" : pane}
            </button>
          ))}
        </div>
      </div>

      {quality?.is_stale && (
        <div role="alert" className="border-b border-loss/30 bg-loss/10 px-4 py-2 text-[13px] text-loss">
          <strong className="font-semibold">This data is stale.</strong>{" "}
          {quality.stale_reason || "New directional signals are blocked until the feed recovers."}
        </div>
      )}

      <div className="relative">
        <div
          ref={containerRef}
          role="img"
          aria-label={`${symbol} ${timeframe} candlestick chart${
            latestBar
              ? `, ${candles.length} bars, latest close ${latestBar.close.toFixed(2)}, high ${latestBar.high.toFixed(2)}, low ${latestBar.low.toFixed(2)}`
              : ""
          }`}
          className="h-[360px] w-full md:h-[460px]"
        />
        <p className="sr-only">
          {candles.length > 0 && latestBar
            ? `${symbol} (${timeframe}) price chart with ${candles.length} bars. Latest bar: open ${latestBar.open.toFixed(2)}, high ${latestBar.high.toFixed(2)}, low ${latestBar.low.toFixed(2)}, close ${latestBar.close.toFixed(2)}, volume ${latestBar.volume}.`
            : `No price bars loaded for ${symbol} on ${timeframe}.`}
        </p>
        {subPane !== "NONE" && candles.length > 0 && (
          <div className="border-t border-line">
            <div ref={subContainerRef} className="h-[140px] w-full" />
          </div>
        )}
        {candles.length === 0 && !loading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-1 text-center">
            <p className="text-sm font-medium text-ink">No candles for {symbol} on the {timeframe} timeframe</p>
            <p className="text-[13px] text-ink-3">Try another timeframe, or use Refresh to pull the latest bars.</p>
          </div>
        )}
        {candles.length === 0 && loading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-center">
            <div className="h-8 w-8 animate-spin rounded-full border-2 border-line border-t-accent" />
            <p className="text-[13px] text-ink-3">Loading {symbol} candles on the {timeframe} timeframe…</p>
          </div>
        )}
        {loading && candles.length > 0 && (
          <div className="pointer-events-none absolute inset-x-0 top-0 h-0.5 overflow-hidden bg-raised">
            <div className="h-full w-1/3 animate-pulse bg-accent" />
          </div>
        )}
      </div>
    </section>
  );
}
