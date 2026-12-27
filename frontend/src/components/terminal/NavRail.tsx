"use client";

import {
  ClipboardCheck,
  Home,
  LineChart,
  SlidersHorizontal,
  Sparkles,
  type LucideIcon,
} from "lucide-react";
import type { TerminalTab } from "@/types/market";

export interface PrimaryNavItem {
  id: TerminalTab;
  key: "home" | "ideas" | "stock" | "paper_test" | "advanced";
  label: string;
  hint: string;
  icon: LucideIcon;
  matches: TerminalTab[];
}

export const NAV_ITEMS: PrimaryNavItem[] = [
  {
    id: "dashboard",
    key: "home",
    label: "Home",
    hint: "Market trend, data update time, paper-test status, and what needs your attention",
    icon: Home,
    matches: ["dashboard"],
  },
  {
    id: "screener",
    key: "ideas",
    label: "Ideas",
    hint: "Stock ideas as simple cards with plain-English filters",
    icon: Sparkles,
    matches: ["screener"],
  },
  {
    id: "research",
    key: "stock",
    label: "Stock",
    hint: "Search any stock, view its chart, and see why it was or wasn't picked",
    icon: LineChart,
    matches: ["research"],
  },
  {
    id: "portfolio",
    key: "paper_test",
    label: "Paper Test",
    hint: "Practice trades, watchlists, profit or loss, and drawdown — no real money",
    icon: ClipboardCheck,
    matches: ["portfolio"],
  },
  {
    id: "performance",
    key: "advanced",
    label: "Advanced",
    hint: "Backtests, ML health, research lab, alerts, and monitoring",
    icon: SlidersHorizontal,
    matches: ["performance", "research_lab", "monitoring"],
  },
];

export const ADVANCED_SUB_ITEMS: { id: TerminalTab; label: string; hint: string }[] = [
  {
    id: "performance",
    label: "Backtests & track record",
    hint: "Past test results and rule comparisons",
  },
  {
    id: "research_lab",
    label: "Research lab",
    hint: "Hypotheses, experiments, and strategy governance",
  },
  {
    id: "monitoring",
    label: "Monitoring & alerts",
    hint: "Alerts, scan schedule, ML health, and safety controls",
  },
];

export function findPrimaryNav(tab: TerminalTab): PrimaryNavItem {
  return NAV_ITEMS.find((item) => item.matches.includes(tab)) ?? NAV_ITEMS[0];
}

interface NavProps {
  activeTab: TerminalTab;
  unackAlertsCount?: number;
  onTabChange: (tab: TerminalTab) => void;
}

function Logomark() {
  return (
    <svg viewBox="0 0 32 32" className="h-8 w-8 shrink-0" aria-hidden="true">
      <rect width="32" height="32" rx="9" className="fill-raised" />
      <path d="M11 7v3M11 20v4" className="stroke-loss" strokeWidth="1.6" strokeLinecap="round" />
      <rect x="8.5" y="10" width="5" height="10" rx="1" className="fill-loss" />
      <path d="M21 5v5M21 22v5" className="stroke-gain" strokeWidth="1.6" strokeLinecap="round" />
      <rect x="18.5" y="10" width="5" height="12" rx="1" className="fill-gain" />
    </svg>
  );
}

function AlertBadge({ count }: { count: number }) {
  if (count <= 0) return null;
  return (
    <span
      aria-label={`${count} unread alerts`}
      className="num rounded-full bg-warn/15 px-1.5 py-px text-[10px] font-semibold text-warn"
    >
      {count > 99 ? "99+" : count}
    </span>
  );
}

/** Desktop left sidebar with exactly 5 primary destinations. */
export function NavRail({ activeTab, unackAlertsCount = 0, onTabChange }: NavProps) {
  return (
    <aside className="sticky top-0 hidden h-screen w-[72px] shrink-0 flex-col border-r border-line bg-panel lg:flex xl:w-[228px]">
      <div className="flex items-center gap-2.5 px-4 py-4">
        <Logomark />
        <div className="hidden min-w-0 xl:block">
          <div className="text-[15px] font-semibold tracking-tight text-ink">bitStockz</div>
          <div className="text-[11px] text-ink-3">Personal research</div>
        </div>
      </div>

      <nav aria-label="Primary navigation" className="flex-1 space-y-1 px-2.5 py-2">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = item.matches.includes(activeTab);
          return (
            <button
              key={item.key}
              type="button"
              title={item.label}
              aria-current={active ? "page" : undefined}
              onClick={() => onTabChange(item.id)}
              className={`group relative flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-[13px] transition-colors ${
                active
                  ? "bg-raised font-semibold text-ink"
                  : "text-ink-2 hover:bg-raised/70 hover:text-ink"
              }`}
            >
              {active && (
                <span className="absolute -left-2.5 bottom-2 top-2 w-[3px] rounded-r bg-accent" />
              )}
              <Icon
                className={`h-[18px] w-[18px] shrink-0 ${active ? "text-accent" : "text-ink-3 group-hover:text-ink"}`}
                aria-hidden="true"
              />
              <span className="hidden flex-1 xl:inline">{item.label}</span>
              {item.key === "advanced" && (
                <span className="hidden xl:inline">
                  <AlertBadge count={unackAlertsCount} />
                </span>
              )}
              {item.key === "advanced" && unackAlertsCount > 0 && (
                <span className="absolute right-2 top-2 h-2 w-2 rounded-full bg-warn xl:hidden" />
              )}
            </button>
          );
        })}
      </nav>

      <div className="hidden border-t border-line px-4 py-3.5 text-[11px] leading-snug text-ink-3 xl:block">
        <div className="font-medium text-ink-2">No real trading</div>
        <div>Auto-trading is OFF. For personal learning &amp; research only.</div>
      </div>
    </aside>
  );
}

/** Mobile / tablet fixed bottom navigation bar: all 5 items always visible. */
export function MobileNav({ activeTab, unackAlertsCount = 0, onTabChange }: NavProps) {
  return (
    <nav
      aria-label="Primary navigation"
      className="fixed bottom-0 left-0 right-0 z-40 grid grid-cols-5 border-t border-line bg-panel/95 pb-[env(safe-area-inset-bottom)] backdrop-blur lg:hidden"
    >
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        const active = item.matches.includes(activeTab);
        return (
          <button
            key={item.key}
            type="button"
            aria-current={active ? "page" : undefined}
            onClick={() => onTabChange(item.id)}
            className={`relative flex flex-col items-center justify-center gap-1 py-2 text-[11px] transition-colors ${
              active ? "font-semibold text-accent" : "text-ink-3 hover:text-ink"
            }`}
          >
            {active && <span className="absolute left-3 right-3 top-0 h-[2px] rounded-b bg-accent" />}
            <span className="relative">
              <Icon className="h-[18px] w-[18px]" aria-hidden="true" />
              {item.key === "advanced" && unackAlertsCount > 0 && (
                <span className="absolute -right-1 -top-0.5 h-2 w-2 rounded-full bg-warn" />
              )}
            </span>
            <span className="truncate">{item.label}</span>
          </button>
        );
      })}
    </nav>
  );
}
