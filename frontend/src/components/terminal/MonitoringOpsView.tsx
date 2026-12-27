"use client";

import { useCallback, useEffect, useState } from "react";
import { HelpTip } from "./HelpTip";
import { fmtDateTime, friendlyRegime, sanitizeUiError } from "@/lib/format";
import { quantApi } from "@/lib/api";
import type {
  AlertPreferences,
  HorizonType,
  MLOpsSummaryResponse,
  MonitoringAlertItem,
  MonitoringStatusResponse,
  TrackedSignalItem,
} from "@/types/market";

interface MonitoringOpsViewProps {
  status: MonitoringStatusResponse | null;
  alerts: MonitoringAlertItem[];
  trackedSignals?: TrackedSignalItem[];
  compliance?: Record<string, unknown> | null;
  preferences: AlertPreferences | null;
  mlops: MLOpsSummaryResponse | null;
  symbol: string;
  horizon: HorizonType;
  loading: boolean;
  onReloadAll: () => Promise<void> | void;
  onToggleAutomation: (enabled: boolean) => Promise<void> | void;
  onToggleInterval: (interval: string, enabled: boolean) => Promise<void> | void;
  onToggleHalt: (active: boolean) => Promise<void> | void;
  onRunScanNow: (interval: string, bypassHours: boolean) => Promise<void> | void;
  onAcknowledgeAlert: (alertId: string) => Promise<void> | void;
  onSavePreferences: (patch: Partial<AlertPreferences>) => Promise<void> | void;
  onSendTestAlert: () => Promise<void> | void;
  onRunLearningCycle: (forceRetrain: boolean) => Promise<void> | void;
  onRollbackVersion: (version: string) => Promise<void> | void;
}

function fmtTs(ts: string | null | undefined): string {
  return ts ? fmtDateTime(ts) : "Never";
}

export function MonitoringOpsView({
  status,
  alerts,
  trackedSignals = [],
  compliance = null,
  preferences,
  mlops,
  symbol,
  horizon,
  loading,
  onReloadAll,
  onToggleAutomation,
  onToggleInterval,
  onToggleHalt,
  onRunScanNow,
  onAcknowledgeAlert,
  onSavePreferences,
  onSendTestAlert,
  onRunLearningCycle,
  onRollbackVersion,
}: MonitoringOpsViewProps) {
  const [bypassHours, setBypassHours] = useState(false);
  const [forceRetrain, setForceRetrain] = useState(false);
  const [savingPrefs, setSavingPrefs] = useState(false);
  const [pushPerm, setPushPerm] = useState<string>(
    typeof window !== "undefined" && "Notification" in window ? Notification.permission : "unsupported"
  );

  const [prefDraft, setPrefDraft] = useState<Partial<AlertPreferences>>({});
  const effectivePrefs: Partial<AlertPreferences> = { ...preferences, ...prefDraft };

  const [strategyHealth, setStrategyHealth] = useState<Record<string, unknown> | null>(null);
  const [forwardTest, setForwardTest] = useState<Record<string, unknown> | null>(null);
  const [healthBusy, setHealthBusy] = useState<string | null>(null);
  const [maintMsg, setMaintMsg] = useState<string | null>(null);
  const [trainArch, setTrainArch] = useState("lstm");
  const [archs, setArchs] = useState<string[]>(["lstm", "gru", "tcn", "cnn_lstm", "transformer", "tft"]);

  const loadStrategyHealth = useCallback(async () => {
    try {
      setStrategyHealth(await quantApi.getStrategyHealth());
    } catch {
      setStrategyHealth(null);
    }
    try {
      setForwardTest(await quantApi.getForwardTestDashboard());
    } catch {
      setForwardTest(null);
    }
  }, []);

  useEffect(() => {
    void loadStrategyHealth();
    quantApi
      .getMlArchitectures()
      .then((res) => {
        if (res.sequence_architectures?.length) setArchs(res.sequence_architectures);
      })
      .catch(() => {});
  }, [loadStrategyHealth]);

  const runTool = async (key: string, label: string, fn: () => Promise<unknown>) => {
    setHealthBusy(key);
    setMaintMsg(null);
    try {
      await fn();
      setMaintMsg(`${label} finished.`);
      await Promise.all([loadStrategyHealth(), Promise.resolve(onReloadAll())]);
    } catch (err) {
      setMaintMsg(`${label} failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setHealthBusy(null);
    }
  };

  const requestWebPush = async () => {
    if (typeof window === "undefined" || !("Notification" in window)) return;
    const perm = await Notification.requestPermission();
    setPushPerm(perm);
  };

  if (loading && !status) {
    return (
      <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-8 text-center text-xs text-slate-400">
        Loading continuous scanner, calendar state, alerts &amp; MLOps monitoring telemetry...
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* H + I. Safety Policy Banner & Status Indicators */}
      {status && (
        <div className="space-y-3 rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                Real-Time Monitoring, Refresh Telemetry &amp; Safety Controls
              </h2>
              <p className="text-[11px] text-amber-300">{status.safety_policy}</p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`rounded border px-2 py-0.5 font-mono text-[10px] font-bold ${
                  status.auto_trading_enabled
                    ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                    : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                }`}
              >
                {status.auto_trading_enabled
                  ? "AUTO-TRADING: ENABLED"
                  : "AUTO-TRADING: DISABLED (SAFE MODE)"}
              </span>
              <button
                type="button"
                onClick={onReloadAll}
                className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:border-sky-500/50"
              >
                Sync Telemetry
              </button>
            </div>
          </div>

          {/* 9 Required Status Indicators */}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[9px] uppercase text-slate-500">Market Calendar Status</div>
              <div
                className={`mt-0.5 font-mono text-xs font-bold ${
                  status.calendar.is_market_open ? "text-emerald-400" : "text-amber-300"
                }`}
              >
                {status.calendar.session_status}
              </div>
              <div className="text-[10px] text-slate-500">
                {status.calendar.special_session_name ||
                  status.calendar.holiday_name ||
                  (status.calendar.intraday_scanning_allowed ? "Intraday scans active" : "Intraday paused (closed)")}
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[9px] uppercase text-slate-500">Last Data Refresh</div>
              <div className="mt-0.5 font-mono text-[11px] text-slate-100">
                {fmtTs(status.last_data_refresh)}
              </div>
              <div className="text-[10px] text-slate-500">
                Delay: {status.data_delay_status} ({status.data_source})
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[9px] uppercase text-slate-500">Last Successful Scan</div>
              <div className="mt-0.5 font-mono text-[11px] text-slate-100">
                {fmtTs(status.last_successful_scan)}
              </div>
              <div className="text-[10px] text-slate-500">
                Active Signals: {status.active_signals_count} · Failed Jobs: {status.failed_jobs_count}
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[9px] uppercase text-slate-500">Last Model Prediction</div>
              <div className="mt-0.5 font-mono text-[11px] text-slate-100">
                {fmtTs(status.last_model_prediction)}
              </div>
              <div className="text-[10px] text-slate-500">
                Providers: {status.provider_connection_status}
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[9px] uppercase text-slate-500">Last Successful Training</div>
              <div className="mt-0.5 font-mono text-[11px] text-slate-100">
                {fmtTs(status.last_successful_training)}
              </div>
              <div className="text-[10px] text-slate-500">
                Feeds: {status.active_providers.join(", ")}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Strategy health & maintenance tools */}
      <div className="card-soft space-y-3 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-2.5">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-accent">
              Strategy health &amp; data tools
            </h3>
            <p className="text-xs text-ink-3">
              Check if any past strategy did poorly and see which ideas the rules skipped.
            </p>
          </div>
          <button
            type="button"
            disabled={healthBusy === "health"}
            onClick={() => void runTool("health", "Strategy health check", () => quantApi.runStrategyHealthCheck())}
            className="rounded-lg border border-accent/40 bg-accent/15 px-3 py-1.5 text-xs font-medium text-accent transition hover:bg-accent/25 disabled:opacity-40"
          >
            {healthBusy === "health" ? "Checking…" : "Run health check now"}
          </button>
        </div>

        {strategyHealth && (() => {
          const total = Number(strategyHealth.total_ledger_entries ?? 0);
          const arb = (strategyHealth.arbitration ?? {}) as Record<string, unknown>;
          const disabled = (strategyHealth.disabled_strategies ?? {}) as Record<string, unknown>;
          const lastCheck = strategyHealth.last_health_check_at ? fmtTs(String(strategyHealth.last_health_check_at)) : "Never";
          return (
            <div className="grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-3 lg:grid-cols-6">
              <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
                <div className="text-[10px] text-ink-3">Decisions recorded</div>
                <div className="num mt-0.5 text-sm font-semibold text-ink">{total.toLocaleString("en-IN")}</div>
              </div>
              <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
                <div className="text-[10px] text-ink-3">Clear ideas sent</div>
                <div className="num mt-0.5 text-sm font-semibold text-gain">{String(arb.delivered_directional ?? 0)}</div>
              </div>
              <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
                <div className="text-[10px] text-ink-3">Wait decisions</div>
                <div className="num mt-0.5 text-sm font-semibold text-warn">{String(arb.wait_decisions ?? 0)}</div>
              </div>
              <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
                <div className="text-[10px] text-ink-3">Share of clear ideas</div>
                <div className="num mt-0.5 text-sm font-semibold text-ink">{String(arb.delivery_rate_pct ?? "—")}%</div>
              </div>
              <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
                <div className="text-[10px] text-ink-3">Paused strategies</div>
                <div className="num mt-0.5 text-sm font-semibold text-ink">{Object.keys(disabled).length}</div>
              </div>
              <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
                <div className="text-[10px] text-ink-3">Last check</div>
                <div className="mt-0.5 text-xs font-semibold text-ink-2">{lastCheck}</div>
              </div>
            </div>
          );
        })()}

        {maintMsg && (
          <div className="rounded border border-line bg-raised/60 px-2.5 py-1.5 text-xs text-ink-2">{maintMsg}</div>
        )}

        <details className="group rounded-lg border border-line bg-canvas/40">
          <summary className="flex cursor-pointer list-none items-center justify-between px-3 py-2 text-xs [&::-webkit-details-marker]:hidden">
            <span className="font-medium text-ink">Data and AI tools</span>
            <span className="text-ink-3 group-open:hidden">Show</span>
            <span className="hidden text-ink-3 group-open:inline">Hide</span>
          </summary>
          <div className="flex flex-wrap items-center gap-2 border-t border-line p-3">
            <button
              type="button"
              disabled={healthBusy !== null}
              onClick={() => void runTool("bhav", "End-of-day data sync", () => quantApi.syncBhavcopy(30))}
              className="rounded-md border border-line bg-raised/60 px-2.5 py-1 text-xs text-ink-2 hover:text-ink disabled:opacity-40"
            >
              {healthBusy === "bhav" ? "Syncing…" : "Sync NSE end-of-day data"}
            </button>
            <button
              type="button"
              disabled={healthBusy !== null}
              onClick={() => void runTool("label", "Label finished predictions", () => quantApi.triggerMatureLabeling())}
              className="rounded-md border border-line bg-raised/60 px-2.5 py-1 text-xs text-ink-2 hover:text-ink disabled:opacity-40"
            >
              {healthBusy === "label" ? "Labeling…" : "Label finished predictions"}
            </button>
            <button
              type="button"
              disabled={healthBusy !== null}
              onClick={() => void runTool("universe", "Universe AI check", () => quantApi.runUniverseLearningCycle(false))}
              className="rounded-md border border-line bg-raised/60 px-2.5 py-1 text-xs text-ink-2 hover:text-ink disabled:opacity-40"
            >
              {healthBusy === "universe" ? "Running…" : "Run universe AI check"}
            </button>
            <span className="flex items-center gap-1.5">
              <select
                aria-label="Model type"
                value={trainArch}
                onChange={(e) => setTrainArch(e.target.value)}
                className="h-7 rounded-md border border-line bg-raised/60 px-1.5 text-xs text-ink-2"
              >
                {archs.map((a) => (
                  <option key={a} value={a}>
                    {a}
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={healthBusy !== null}
                onClick={() =>
                  void runTool("train", `Train ${symbol} model`, () =>
                    quantApi.trainModel(symbol, horizon, "NSE", trainArch)
                  )
                }
                className="rounded-md border border-line bg-raised/60 px-2.5 py-1 text-xs text-ink-2 hover:text-ink disabled:opacity-40"
              >
                {healthBusy === "train" ? "Training…" : `Train model for ${symbol}`}
              </button>
            </span>
          </div>
        </details>
      </div>

      {/* A & G. Configurable Scanning Intervals + Calendar Controls */}
      {status && (
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-sky-300">
                Configurable Background Scanning Intervals (1m · 3m · 5m · 15m · 30m · Daily · Weekly)
              </h3>
              <p className="text-[10px] text-slate-500">
                Continuous asyncio scheduler respects NSE/BSE holidays, pre-open, special sessions &amp; trading halts without backend restarts.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
                <input
                  type="checkbox"
                  checked={status.automation_enabled}
                  onChange={(e) => onToggleAutomation(e.target.checked)}
                />
                Background Scheduler Active
              </label>
              <button
                type="button"
                onClick={() => onToggleHalt(!status.calendar.trading_halt_active)}
                className={`rounded border px-2 py-1 text-[10px] font-medium ${
                  status.calendar.trading_halt_active
                    ? "border-rose-500/40 bg-rose-500/20 text-rose-300"
                    : "border-slate-700 bg-slate-900 text-slate-300"
                }`}
              >
                {status.calendar.trading_halt_active ? "Clear Trading Halt" : "Simulate Trading Halt"}
              </button>
              <label className="flex items-center gap-1 text-[10px] text-slate-400">
                <input
                  type="checkbox"
                  checked={bypassHours}
                  onChange={(e) => setBypassHours(e.target.checked)}
                />
                Manual Off-Hours Scan
              </label>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
            {Object.entries(status.scan_intervals).map(([iv, cfg]) => (
              <div key={iv} className="rounded border border-slate-800 bg-[#0b0f17] p-2.5 text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="font-mono font-bold text-slate-100">{iv}</span>
                  <input
                    type="checkbox"
                    checked={cfg.enabled}
                    onChange={(e) => onToggleInterval(iv, e.target.checked)}
                  />
                </div>
                <div className="mt-1 font-mono text-[10px] text-slate-400">{cfg.horizon}</div>
                <div className="mt-1 truncate text-[10px] text-slate-500" title={cfg.last_status}>
                  {cfg.last_status}
                </div>
                <button
                  type="button"
                  onClick={() => onRunScanNow(iv, bypassHours)}
                  className="mt-2 w-full rounded border border-sky-500/30 bg-sky-500/10 py-0.5 text-[10px] text-sky-300 hover:bg-sky-500/20"
                >
                  Scan Now
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* C & D. Multi-Channel Alert Feed & Alert Preferences */}
      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
        {/* Alert Feed */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
          <div className="mb-2 flex items-center justify-between border-b border-slate-800 pb-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
                Live Signal &amp; Regime Monitoring Alerts ({alerts.length})
              </h3>
              <p className="text-[10px] text-slate-500">
                12 tracked events: Setups, Breakouts, Sweeps, OB/FVG, VWAP, SL/Target hits, Invalidations, Regime &amp; Volatility
              </p>
            </div>
            <button
              type="button"
              onClick={onSendTestAlert}
              className="rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-[10px] text-sky-300"
            >
              Test Alerts
            </button>
          </div>
          <div className="max-h-72 space-y-2 overflow-y-auto">
            {alerts.length === 0 ? (
              <div className="py-6 text-center text-xs text-slate-500">
                No monitoring events recorded yet. Trigger a scan or click Test Alerts.
              </div>
            ) : (
              alerts.map((al) => (
                <div
                  key={al.alert_id}
                  className={`rounded border p-2.5 text-xs ${
                    al.acknowledged
                      ? "border-slate-800 bg-[#0b0f17]/60 opacity-65"
                      : "border-slate-700 bg-[#0b0f17]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold ${
                          al.severity === "CRITICAL"
                            ? "bg-rose-500/20 text-rose-300"
                            : al.severity === "WARNING"
                              ? "bg-amber-500/20 text-amber-300"
                              : "bg-sky-500/20 text-sky-300"
                        }`}
                      >
                        {al.event_type}
                      </span>
                      <span className="font-semibold text-slate-100">{al.title}</span>
                    </div>
                    {!al.acknowledged && (
                      <button
                        type="button"
                        onClick={() => onAcknowledgeAlert(al.alert_id)}
                        className="rounded border border-slate-700 px-1.5 py-0.5 text-[10px] text-slate-300 hover:text-white"
                      >
                        Ack
                      </button>
                    )}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-400">{al.message}</p>
                  <div className="mt-1 font-mono text-[9px] text-slate-500">{fmtTs(al.created_at)}</div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Alert Preferences */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
          <div className="mb-2 flex items-center justify-between border-b border-slate-800 pb-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Notification Channel Preferences
            </h3>
            <button
              type="button"
              onClick={requestWebPush}
              className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300"
            >
              Browser Push: {pushPerm}
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2 text-[11px] text-slate-300">
            <label className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={Boolean(effectivePrefs.in_app_enabled)}
                onChange={(e) => setPrefDraft((p) => ({ ...p, in_app_enabled: e.target.checked }))}
              />
              In-App Alerts
            </label>
            <label className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={Boolean(effectivePrefs.web_push_enabled)}
                onChange={(e) => setPrefDraft((p) => ({ ...p, web_push_enabled: e.target.checked }))}
              />
              Web Push Alerts
            </label>
            <label className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={Boolean(effectivePrefs.telegram_enabled)}
                onChange={(e) => setPrefDraft((p) => ({ ...p, telegram_enabled: e.target.checked }))}
              />
              Telegram Bot
            </label>
            <label className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={Boolean(effectivePrefs.email_enabled)}
                onChange={(e) => setPrefDraft((p) => ({ ...p, email_enabled: e.target.checked }))}
              />
              Email (SMTP)
            </label>

            <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
              Telegram Chat ID
              <input
                type="text"
                value={effectivePrefs.telegram_chat_id || ""}
                onChange={(e) => setPrefDraft((p) => ({ ...p, telegram_chat_id: e.target.value }))}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
              Telegram Bot Token
              <input
                type="password"
                value={effectivePrefs.telegram_bot_token || ""}
                onChange={(e) => setPrefDraft((p) => ({ ...p, telegram_bot_token: e.target.value }))}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
              Email Recipient
              <input
                type="email"
                value={effectivePrefs.email_to || ""}
                onChange={(e) => setPrefDraft((p) => ({ ...p, email_to: e.target.value }))}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
              SMTP Host
              <input
                type="text"
                value={effectivePrefs.smtp_host || ""}
                onChange={(e) => setPrefDraft((p) => ({ ...p, smtp_host: e.target.value }))}
                placeholder="smtp.gmail.com"
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
              SMTP Port
              <input
                type="number"
                value={effectivePrefs.smtp_port ?? 587}
                onChange={(e) => setPrefDraft((p) => ({ ...p, smtp_port: Number(e.target.value) || 587 }))}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
              SMTP Username
              <input
                type="text"
                value={effectivePrefs.smtp_user || ""}
                onChange={(e) => setPrefDraft((p) => ({ ...p, smtp_user: e.target.value }))}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
              SMTP App Password
              <input
                type="password"
                value={effectivePrefs.smtp_password || ""}
                onChange={(e) => setPrefDraft((p) => ({ ...p, smtp_password: e.target.value }))}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
              Min Alert Confidence (%)
              <input
                type="number"
                min={0}
                max={100}
                value={effectivePrefs.min_confidence ?? 65}
                onChange={(e) => setPrefDraft((p) => ({ ...p, min_confidence: Number(e.target.value) || 65 }))}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="col-span-2 flex flex-col gap-0.5 text-[10px] text-slate-400">
              Web Push Webhook URL (HTTPS)
              <input
                type="url"
                value={effectivePrefs.web_push_webhook_url || ""}
                onChange={(e) => setPrefDraft((p) => ({ ...p, web_push_webhook_url: e.target.value }))}
                placeholder="https://hooks.example.com/alerts"
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
          </div>
          <button
            type="button"
            disabled={savingPrefs || Object.keys(prefDraft).length === 0}
            onClick={async () => {
              setSavingPrefs(true);
              try {
                await onSavePreferences(prefDraft);
                setPrefDraft({});
              } finally {
                setSavingPrefs(false);
              }
            }}
            className="mt-3 w-full rounded bg-sky-600 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-40"
          >
            {savingPrefs ? "Saving Preferences..." : "Save Alert Preferences"}
          </button>
        </div>
      </div>

      {/* E & F. AI Learning Health & Accuracy */}
      {mlops && (
        <div className="card-soft space-y-3 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-2.5">
            <div>
              <h3 className="text-sm font-semibold text-ink">
                AI Learning &amp; Accuracy Check ({mlops.symbol} · {mlops.horizon.replace(/_/g, " ")})
              </h3>
              <p className="text-xs text-ink-3">
                Tracks how often past guesses were right after enough trading days passed. Active version:{" "}
                <span className="num text-ink-2">{mlops.registry.active_version || "None yet"}</span>
              </p>
            </div>
            <div className="flex items-center gap-2">
              <label className="flex items-center gap-1.5 text-xs text-ink-2">
                <input
                  type="checkbox"
                  checked={forceRetrain}
                  onChange={(e) => setForceRetrain(e.target.checked)}
                />
                Force re-check
              </label>
              <button
                type="button"
                onClick={() => onRunLearningCycle(forceRetrain)}
                className="rounded-lg border border-accent/40 bg-accent/15 px-3 py-1.5 text-xs font-medium text-accent transition hover:bg-accent/25"
              >
                Run AI health check
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-4 lg:grid-cols-8">
            <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-ink-3">
                Hit rate
                <HelpTip text="Percent of past guesses where the price actually moved the predicted way." />
              </div>
              <div className="num mt-0.5 text-sm font-semibold text-ink">
                {mlops.performance_metrics.prediction_accuracy !== null
                  ? `${(mlops.performance_metrics.prediction_accuracy * 100).toFixed(1)}%`
                  : "Waiting"}
              </div>
            </div>
            <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-ink-3">
                Confidence gap
                <HelpTip text="How close the AI's % confidence is to real outcomes. Lower is better." />
              </div>
              <div className="num mt-0.5 text-sm font-semibold text-ink">
                {mlops.performance_metrics.calibration_error_ece !== null
                  ? mlops.performance_metrics.calibration_error_ece.toFixed(3)
                  : "Waiting"}
              </div>
            </div>
            <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-ink-3">
                Guess error
                <HelpTip text="Overall prediction error score (Brier). 0.00 is perfect, 0.25 is like a coin flip. Lower is better." />
              </div>
              <div className="num mt-0.5 text-sm font-semibold text-ink">
                {mlops.performance_metrics.brier_score !== null
                  ? mlops.performance_metrics.brier_score.toFixed(3)
                  : "Waiting"}
              </div>
            </div>
            <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-ink-3">
                Right / caught
                <HelpTip text="Precision / Recall: when it calls an UP move, how often it's right vs how many UP moves it caught." />
              </div>
              <div className="num mt-0.5 text-sm font-semibold text-ink">
                {mlops.performance_metrics.precision !== null
                  ? `${mlops.performance_metrics.precision.toFixed(2)} / ${mlops.performance_metrics.recall?.toFixed(2)}`
                  : "Waiting"}
              </div>
            </div>
            <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-ink-3">
                Team agreement
                <HelpTip text="How much the AI sub-models agree with each other on the direction." />
              </div>
              <div className="num mt-0.5 text-sm font-semibold text-accent">
                {(mlops.performance_metrics.model_agreement * 100).toFixed(0)}%
              </div>
            </div>
            <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-ink-3">
                Market shift
                <HelpTip text="Checks if today's market looks very different from when the AI was trained (PSI). Healthy means still fresh." />
              </div>
              <div className={`mt-0.5 text-xs font-semibold ${mlops.feature_drift.status === "HEALTHY" ? "text-gain" : "text-warn"}`}>
                {mlops.feature_drift.status === "HEALTHY"
                  ? "Healthy"
                  : mlops.feature_drift.status === "WATCH"
                    ? "Shifting slightly"
                    : mlops.feature_drift.status === "RETRAIN_RECOMMENDED"
                      ? "Needs refresh"
                      : "No baseline"}
                <span className="num ml-1 text-[10px] text-ink-3">({mlops.feature_drift.max_psi.toFixed(2)})</span>
              </div>
            </div>
            <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-ink-3">
                Checked results
                <HelpTip text="Past guesses where enough days passed to know the real outcome." />
              </div>
              <div className="num mt-0.5 text-sm font-semibold text-gain">{mlops.verified_outcomes_count}</div>
            </div>
            <div className="rounded-lg border border-line/70 bg-canvas/70 p-2.5">
              <div className="flex items-center gap-1 text-[10px] text-ink-3">
                Still waiting
                <HelpTip text="Recent guesses whose waiting window hasn't finished yet." />
              </div>
              <div className="num mt-0.5 text-sm font-semibold text-ink-2">{mlops.pending_outcomes_count}</div>
            </div>
          </div>

          {/* Model Versions & Rollback + Recent Controlled Cycles */}
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            <div className="rounded border border-slate-800 bg-[#0b0f17] p-3">
              <div className="mb-1.5 text-[10px] font-semibold uppercase text-slate-300">
                Model Versions &amp; Rollback ({mlops.registry.versions.length})
              </div>
              {mlops.registry.versions.length === 0 ? (
                <div className="py-3 text-xs text-slate-500">No persisted versions yet; run learning cycle.</div>
              ) : (
                <div className="space-y-1.5 font-mono text-[11px]">
                  {mlops.registry.versions.map((v) => {
                    const isActive = v.version === mlops.registry.active_version;
                    return (
                      <div key={v.version} className="flex items-center justify-between rounded bg-slate-900 px-2 py-1">
                        <div>
                          <span className="font-bold text-slate-100">{v.version}</span>{" "}
                          <span className="text-slate-400">
                            AUC={Number(v.metrics.validation_roc_auc ?? 0).toFixed(3)} · Brier=
                            {Number(v.metrics.brier_score ?? 0.25).toFixed(3)}
                          </span>
                        </div>
                        {isActive ? (
                          <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[9px] text-emerald-300">
                            ACTIVE
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => onRollbackVersion(v.version)}
                            className="rounded border border-slate-700 px-1.5 py-0.5 text-[9px] text-sky-300 hover:border-sky-500"
                          >
                            Rollback
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            <div className="rounded border border-slate-800 bg-[#0b0f17] p-3">
              <div className="mb-1.5 text-[10px] font-semibold uppercase text-slate-300">
                Controlled Continuous Learning Audit
              </div>
              {mlops.recent_cycles.length === 0 ? (
                <div className="py-3 text-xs text-slate-500">No learning cycles executed yet.</div>
              ) : (
                <div className="max-h-40 space-y-2 overflow-y-auto text-[11px]">
                  {mlops.recent_cycles.map((c, idx) => (
                    <div key={idx} className="rounded bg-slate-900 p-2">
                      <div className="flex items-center justify-between font-mono text-[10px]">
                        <span className="text-slate-200">
                          {c.symbol} · {c.candidate_version || "NoRetrain"}
                        </span>
                        <span className={c.deployed ? "text-emerald-400" : "text-amber-300"}>
                          {c.deployed ? "UPDATED" : "KEPT SAFER MODEL"}
                        </span>
                      </div>
                      <div className="mt-1 text-slate-400">{c.decision_reason}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Universe Coverage, Pooled Model, Paper Trades & Breakdowns */}
          <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-3">
            <div className="rounded border border-slate-800 bg-[#0b0f17] p-3 text-[11px]">
              <div className="mb-1.5 text-[10px] font-semibold uppercase text-slate-300">
                Universe Coverage &amp; Labels
              </div>
              <div className="grid grid-cols-2 gap-1.5 font-mono text-[10px]">
                <div className="text-slate-400">Symbols covered</div>
                <div className="text-right text-slate-100">{mlops.coverage?.unique_symbols ?? 0}</div>
                <div className="text-slate-400">Mature labels</div>
                <div className="text-right text-emerald-400">{mlops.coverage?.mature_count ?? mlops.verified_outcomes_count}</div>
                <div className="text-slate-400">Pending labels</div>
                <div className="text-right text-amber-300">{mlops.coverage?.pending_count ?? mlops.pending_outcomes_count}</div>
                <div className="text-slate-400">IDEA / WAIT rows</div>
                <div className="text-right text-slate-200">{mlops.coverage?.idea_or_wait_count ?? 0}</div>
                <div className="text-slate-400">Unavailable model</div>
                <div className="text-right text-slate-400">{mlops.coverage?.unavailable_model_count ?? 0}</div>
                <div className="text-slate-400">Pooled active</div>
                <div className="text-right text-sky-300">{mlops.pooled_registry?.active_version || "None yet"}</div>
                <div className="text-slate-400">Last training</div>
                <div className="text-right text-slate-300">{fmtTs(mlops.last_successful_training_at)}</div>
                <div className="text-slate-400">Last labeling</div>
                <div className="text-right text-slate-300">{fmtTs(mlops.last_labeling_at)}</div>
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-[#0b0f17] p-3 text-[11px]">
              <div className="mb-1.5 text-[10px] font-semibold uppercase text-slate-300">
                Performance by Regime (Net of Costs)
              </div>
              {Object.keys(mlops.breakdown_by_regime || {}).length === 0 ? (
                <div className="py-2 text-xs text-slate-500">No durable predictions recorded yet.</div>
              ) : (
                <div className="max-h-36 space-y-1 overflow-y-auto font-mono text-[10px]">
                  {Object.entries(mlops.breakdown_by_regime || {}).map(([reg, row]) => (
                    <div key={reg} className="flex items-center justify-between rounded bg-slate-900 px-2 py-1">
                      <span className="truncate text-slate-300">{friendlyRegime(reg)}</span>
                      <span className="text-slate-400">
                        {row.mature}/{row.total} checked ·{" "}
                        {row.avg_net_return_pct !== null ? `${row.avg_net_return_pct >= 0 ? "+" : ""}${row.avg_net_return_pct.toFixed(2)}%` : "—"}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="rounded border border-slate-800 bg-[#0b0f17] p-3 text-[11px]">
              <div className="mb-1.5 text-[10px] font-semibold uppercase text-slate-300">
                Paper-Trade Outcomes (Separate Ledger)
              </div>
              <p className="mb-1.5 text-[10px] text-slate-500">
                {mlops.paper_trade_summary?.separation_note ||
                  "Paper-trade fills & P&L are kept separate from market-prediction outcome labels."}
              </p>
              {mlops.paper_trade_summary?.available ? (
                <div className="grid grid-cols-2 gap-1 font-mono text-[10px]">
                  <div className="text-slate-400">Closed trades</div>
                  <div className="text-right text-slate-100">{mlops.paper_trade_summary.total_closed_trades ?? 0}</div>
                  <div className="text-slate-400">Win rate</div>
                  <div className="text-right text-slate-100">{(mlops.paper_trade_summary.win_rate_pct ?? 0).toFixed(1)}%</div>
                  <div className="text-slate-400">Net P&amp;L (INR)</div>
                  <div className="text-right text-emerald-400">{(mlops.paper_trade_summary.total_net_pnl_inr ?? 0).toFixed(2)}</div>
                  <div className="text-slate-400">Profit factor</div>
                  <div className="text-right text-slate-100">{(mlops.paper_trade_summary.profit_factor ?? 0).toFixed(2)}</div>
                </div>
              ) : (
                <div className="text-[10px] text-amber-300">
                  {mlops.paper_trade_summary?.error || "Unavailable"}
                </div>
              )}
            </div>
          </div>

          {mlops.shadow_candidates && mlops.shadow_candidates.length > 0 && (
            <div className="mt-3 rounded border border-slate-800 bg-[#0b0f17] p-3 text-[11px]">
              <div className="mb-1.5 text-[10px] font-semibold uppercase text-slate-300">
                Shadow Candidates &amp; Promotion Decisions
              </div>
              <div className="max-h-32 space-y-1 overflow-y-auto font-mono text-[10px]">
                {mlops.shadow_candidates.slice(0, 6).map((sc, idx) => (
                  <div key={idx} className="flex flex-wrap items-center justify-between gap-2 rounded bg-slate-900 px-2 py-1">
                    <span className="text-slate-200">
                      {sc.horizon} · {sc.version}
                    </span>
                    <span className={sc.deployed ? "text-emerald-400" : "text-amber-300"}>
                      {sc.deployed ? "PROMOTED" : "NOT PROMOTED"}
                    </span>
                    <span className="w-full text-slate-400">{sc.reason}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {mlops.last_errors && mlops.last_errors.length > 0 && (
            <div className="mt-3 rounded border border-rose-500/30 bg-rose-950/20 p-3 text-[11px]">
              <div className="mb-1 text-[10px] font-semibold uppercase text-rose-300">
                Recent MLOps Pipeline Errors ({mlops.last_errors.length})
              </div>
              <div className="max-h-24 space-y-1 overflow-y-auto font-mono text-[10px] text-rose-200">
                {mlops.last_errors.slice(0, 5).map((err, idx) => (
                  <div key={idx}>
                    [{err.operation}] {sanitizeUiError(err.error)}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Active tracked signals + regulatory posture (previously not shown) */}
      <div className="grid grid-cols-1 items-start gap-3 xl:grid-cols-3">
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4 xl:col-span-2">
          <div className="mb-2 flex items-center justify-between gap-2 border-b border-slate-800 pb-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                Tracked Signals ({trackedSignals.length})
              </h3>
              <p className="text-[11px] text-slate-500">
                Signals under duplicate control: active, expired or invalidated.
              </p>
            </div>
          </div>
          {trackedSignals.length === 0 ? (
            <div className="py-4 text-center text-xs text-slate-500">No tracked signals yet.</div>
          ) : (
            <div className="max-h-64 overflow-auto">
              <table className="w-full text-left font-mono text-[11px] tabular-nums">
                <thead className="sticky top-0 bg-[#0f1623] text-[10px] text-slate-500">
                  <tr>
                    <th className="py-1.5 pr-3">Symbol</th>
                    <th className="py-1.5 pr-3">Direction</th>
                    <th className="py-1.5 pr-3 text-right">Entry</th>
                    <th className="py-1.5 pr-3 text-right">Stop</th>
                    <th className="py-1.5 pr-3">Status</th>
                    <th className="py-1.5 pr-3">Created</th>
                    <th className="py-1.5">Expires</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {trackedSignals.slice(0, 20).map((s) => (
                    <tr key={s.signal_id}>
                      <td className="py-1.5 pr-3 font-semibold text-slate-100">{s.symbol}</td>
                      <td
                        className={`py-1.5 pr-3 ${
                          s.direction === "BUY"
                            ? "text-emerald-400"
                            : s.direction === "SELL"
                              ? "text-rose-400"
                              : "text-amber-300"
                        }`}
                      >
                        {s.direction || "—"}
                      </td>
                      <td className="py-1.5 pr-3 text-right text-slate-200">
                        {s.entry_price !== null ? s.entry_price.toFixed(2) : "—"}
                      </td>
                      <td className="py-1.5 pr-3 text-right text-rose-400">
                        {s.stop_loss !== null ? s.stop_loss.toFixed(2) : "—"}
                      </td>
                      <td className="py-1.5 pr-3 text-slate-300">{s.status}</td>
                      <td className="py-1.5 pr-3 text-slate-400">{fmtTs(s.created_at)}</td>
                      <td className="py-1.5 text-slate-400">{fmtTs(s.expires_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
          <h3 className="mb-2 border-b border-slate-800 pb-2 text-xs font-semibold uppercase tracking-wider text-slate-200">
            Regulatory Posture
          </h3>
          {!compliance ? (
            <div className="py-4 text-center text-xs text-slate-500">Compliance data unavailable.</div>
          ) : (
            <div className="space-y-2 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-500">Auto trading</span>
                <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                  {compliance.auto_trading_enabled ? "ENABLED" : "DISABLED"}
                </span>
              </div>
              <div>
                <div className="text-slate-500">Advisory status</div>
                <div className="mt-0.5 font-mono text-[10px] text-slate-200">
                  {String(compliance.advisory_status ?? "—")}
                </div>
              </div>
              <p className="rounded border border-amber-500/25 bg-amber-500/10 p-2 text-[10px] leading-relaxed text-amber-300">
                {String(compliance.sebi_notice ?? "")}
              </p>
              {typeof compliance.exchange_data_licensing === "object" &&
                compliance.exchange_data_licensing !== null &&
                Object.entries(compliance.exchange_data_licensing as Record<string, unknown>)
                  .slice(0, 4)
                  .map(([key, value]) => (
                    <div key={key}>
                      <div className="text-slate-500 capitalize">{key.replace(/_/g, " ")}</div>
                      <div className="text-slate-300">{String(value)}</div>
                    </div>
                  ))}
            </div>
          )}
        </div>
      </div>

      {/* Phase 5 Forward Paper-Test (R_XSEC_RS_MONTHLY_V3 — PROVISIONAL) */}
      {forwardTest && (
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
            <div className="flex items-center gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                Phase 5 Forward Paper-Test ({String((forwardTest.frozen_config as Record<string, unknown> | undefined)?.strategy_id ?? "R_XSEC_RS_MONTHLY_V3")})
              </h3>
              <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-300">
                {String(forwardTest.status ?? "PROVISIONAL")}
              </span>
            </div>
            <div className="flex flex-wrap gap-2 font-mono text-[10px] text-slate-400">
              <span>Signals: {String(forwardTest.total_signals ?? 0)}</span>
              <span>Open: {String(forwardTest.open_positions_count ?? 0)}</span>
              <span>Closed: {String(forwardTest.completed_trades ?? 0)}</span>
              <span>Blocked Splits: {String(forwardTest.blocked_split_signals_count ?? 0)}</span>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {[
              {
                title: "OOS Combined (Val + Test)",
                data: (forwardTest.backtest_expectations_oos as Record<string, unknown> | undefined) ?? {},
              },
              {
                title: "Test period (previously seen in Phase 3)",
                data: (forwardTest.backtest_expectations_test as Record<string, unknown> | undefined) ?? {},
              },
            ].map(({ title, data }) => (
              <div key={title} className="rounded border border-slate-800/80 bg-slate-950/50 p-3 text-[11px]">
                <div className="mb-2 flex items-center justify-between border-b border-slate-800/70 pb-1">
                  <span className="font-semibold text-slate-200">{title}</span>
                  <span className="font-mono text-[10px] text-slate-400">{String(data.window ?? "—")}</span>
                </div>
                <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[11px]">
                  <span className="text-slate-400">Trades: <strong className="text-slate-200">{String(data.trades ?? "—")}</strong></span>
                  <span className="text-slate-400">Win Rate: <strong className="text-slate-200">{data.win_rate_pct != null ? `${data.win_rate_pct}%` : "—"}</strong></span>
                  <span className="text-slate-400">Profit Factor: <strong className="text-slate-200">{String(data.profit_factor ?? "—")}</strong></span>
                  <span className="text-slate-400">Expectancy: <strong className="text-slate-200">{data.net_expectancy_pct != null ? `${data.net_expectancy_pct}%` : "—"}</strong></span>
                  <span className="text-slate-400">Net Return: <strong className="text-slate-200">{data.net_return_pct != null ? `${data.net_return_pct}%` : "—"}</strong></span>
                  <span className="text-slate-400">
                    {data.daily_mtm_max_drawdown_pct != null ? "MTM Max DD: " : "Max DD: "}
                    <strong className="text-slate-200">
                      {data.daily_mtm_max_drawdown_pct != null
                        ? `${data.daily_mtm_max_drawdown_pct}%`
                        : data.max_drawdown_pct != null
                        ? `${data.max_drawdown_pct}%`
                        : "—"}
                    </strong>
                  </span>
                  {data.avg_capital_invested_pct != null && (
                    <span className="text-slate-400">Avg Invested: <strong className="text-slate-200">{String(data.avg_capital_invested_pct)}%</strong></span>
                  )}
                  <span className="text-slate-400">Sharpe: <strong className="text-slate-200">{String(data.sharpe_ratio ?? "—")}</strong></span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Complete Worker & Refresh Execution Logs */}
      {status && (
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
          <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
            Background Automation &amp; Job Logs ({status.logs.length})
          </div>
          <div className="max-h-48 overflow-y-auto font-mono text-[11px]">
            {status.logs.length === 0 ? (
              <div className="py-4 text-center font-sans text-xs text-slate-500">No background events logged yet.</div>
            ) : (
              status.logs.map((lg) => (
                <div key={lg.log_id} className="flex gap-3 border-b border-slate-800/50 py-1">
                  <span className="shrink-0 text-slate-500">{fmtTs(lg.timestamp)}</span>
                  <span className={lg.level === "ERROR" ? "text-rose-400" : "text-sky-400"}>[{lg.job}]</span>
                  <span className="text-slate-300">{lg.message}</span>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}
