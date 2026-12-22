"use client";

import type { ReactNode } from "react";
import { friendlyAction } from "@/lib/format";

export function actionBadgeClass(action: string | null | undefined): string {
  const a = (action || "").toUpperCase();
  if (a === "BUY") return "bg-gain/10 text-gain border-gain/25";
  if (a === "SELL") return "bg-loss/10 text-loss border-loss/25";
  return "bg-canvas text-ink-3 border-line";
}

export function ActionBadge({
  action,
  className = "",
  label,
}: {
  action: string | null | undefined;
  className?: string;
  label?: string;
}) {
  return (
    <span
      className={`inline-block rounded border px-1.5 py-0.5 text-[10px] font-semibold ${actionBadgeClass(action)} ${className}`}
    >
      {label ?? friendlyAction(action)}
    </span>
  );
}

export function StatCard({
  label,
  value,
  hint,
  tone,
}: {
  label: string;
  value: string | number;
  hint?: string;
  tone?: "gain" | "loss" | "warn";
}) {
  const toneCls =
    tone === "gain"
      ? "text-gain"
      : tone === "loss"
        ? "text-loss"
        : tone === "warn"
          ? "text-warn"
          : "text-ink";
  return (
    <div className="rounded-lg border border-line bg-panel px-3 py-2.5">
      <div className="text-[11px] font-medium text-ink-3">{label}</div>
      <div className={`mt-1 text-base font-semibold tabular-nums ${toneCls}`}>{value}</div>
      {hint && <div className="mt-0.5 text-[11px] text-ink-3">{hint}</div>}
    </div>
  );
}

export function SkeletonRows({ rows = 5, className = "h-10" }: { rows?: number; className?: string }) {
  return (
    <div className="space-y-1.5 py-2">
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className={`${className} animate-pulse rounded bg-raised`} />
      ))}
    </div>
  );
}

export function Panel({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-lg border border-line bg-panel ${className}`}>
      {children}
    </section>
  );
}
