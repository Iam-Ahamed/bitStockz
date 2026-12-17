"use client";

import {
  Activity,
  BookOpen,
  Briefcase,
  FlaskConical,
  LayoutDashboard,
  Radar,
  TrendingUp,
  type LucideIcon,
} from "lucide-react";
import type { TerminalTab } from "@/types/market";

export const NAV_ITEMS: {
  id: TerminalTab;
  label: string;
  hint: string;
  icon: LucideIcon;
  group: "main" | "advanced";
}[] = [
  {
    id: "dashboard",
    label: "Dashboard",
    hint: "Today's market mood and top stock ideas",
    icon: LayoutDashboard,
    group: "main",
  },
  {
    id: "screener",
    label: "Stock ideas",
    hint: "Find stocks that match a simple scan",
    icon: Radar,
    group: "main",
  },
  {
    id: "research",
    label: "Check a stock",
    hint: "See the chart, trade plan and reasons for one stock",
    icon: BookOpen,
    group: "main",
  },
  {
    id: "portfolio",
    label: "Watchlist",
    hint: "Your saved stocks and practice trades",
    icon: Briefcase,
    group: "main",
  },
  {
    id: "research_lab",
    label: "Test an idea",
    hint: "Try trading ideas on past data (advanced)",
    icon: FlaskConical,
    group: "advanced",
  },
  {
    id: "performance",
    label: "Track record",
    hint: "How past ideas played out (advanced)",
    icon: TrendingUp,
    group: "advanced",
  },
  {
    id: "monitoring",
    label: "Alerts & AI",
    hint: "Alerts, auto-scans and AI health (advanced)",
    icon: Activity,
    group: "advanced",
  },
];

interface NavProps {
  activeTab: TerminalTab;
  unackAlertsCount?: number;
  onTabChange: (tab: TerminalTab) => void;
}

function Logomark() {
  return (
    <svg viewBox="0 0 32 32" className="h-8 w-8 shrink-0" aria-hidden="true">
      <rect width="32" height="32" rx="8" className="fill-raised" />
      {/* two candles: one down, one up */}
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
    <span className="num rounded-full bg-warn/20 px-1.5 text-[11px] font-medium text-warn">
      {count > 99 ? "99+" : count}
    </span>
  );
}

function NavButton({
  id,
  label,
  icon: Icon,
  active,
  unackAlertsCount,
  compact,
  onTabChange,
}: {
  id: TerminalTab;
  label: string;
  icon: LucideIcon;
  active: boolean;
  unackAlertsCount: number;
  compact?: boolean;
  onTabChange: (tab: TerminalTab) => void;
}) {
  if (compact) {
    return (
      <button
        type="button"
        aria-current={active ? "page" : undefined}
        onClick={() => onTabChange(id)}
        className={`flex shrink-0 items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] ${
          active ? "bg-raised font-medium text-ink" : "text-ink-2"
        }`}
      >
        <Icon className={`h-4 w-4 ${active ? "text-accent" : ""}`} />
        {label}
        {id === "monitoring" && <AlertBadge count={unackAlertsCount} />}
      </button>
    );
  }

  return (
    <button
      type="button"
      title={label}
      aria-current={active ? "page" : undefined}
      onClick={() => onTabChange(id)}
      className={`group relative flex w-full items-center gap-3 rounded-md px-3 py-2 text-left text-[13px] transition-colors ${
        active ? "bg-raised font-medium text-ink" : "text-ink-2 hover:bg-raised/60 hover:text-ink"
      }`}
    >
      {active && <span className="absolute -left-2 top-1.5 bottom-1.5 w-[3px] rounded-r bg-accent" />}
      <Icon className={`h-[18px] w-[18px] shrink-0 ${active ? "text-accent" : ""}`} />
      <span className="hidden flex-1 xl:inline">{label}</span>
      {id === "monitoring" && (
        <span className="hidden xl:inline">
          <AlertBadge count={unackAlertsCount} />
        </span>
      )}
      {id === "monitoring" && unackAlertsCount > 0 && (
        <span className="absolute right-2 top-2 h-2 w-2 rounded-full bg-warn xl:hidden" />
      )}
    </button>
  );
}

/** Desktop: vertical rail. Icons only at lg, icons + labels at xl. */
export function NavRail({ activeTab, unackAlertsCount = 0, onTabChange }: NavProps) {
  const mainItems = NAV_ITEMS.filter((item) => item.group === "main");
  const advancedItems = NAV_ITEMS.filter((item) => item.group === "advanced");

  return (
    <aside className="sticky top-0 hidden h-screen w-[64px] shrink-0 flex-col border-r border-line bg-panel lg:flex xl:w-[216px]">
      <div className="flex items-center gap-2.5 px-4 py-4">
        <Logomark />
        <span className="hidden text-[15px] font-semibold tracking-tight text-ink xl:inline">
          bitStockz
        </span>
      </div>

      <nav aria-label="Primary" className="flex-1 space-y-0.5 overflow-y-auto px-2 py-2">
        {mainItems.map((item) => (
          <NavButton
            key={item.id}
            {...item}
            active={activeTab === item.id}
            unackAlertsCount={unackAlertsCount}
            onTabChange={onTabChange}
          />
        ))}

        <div className="my-3 border-t border-line px-3 pt-2">
          <span className="hidden text-[10px] font-semibold uppercase tracking-wider text-ink-3 xl:inline">
            Advanced
          </span>
        </div>

        {advancedItems.map((item) => (
          <NavButton
            key={item.id}
            {...item}
            active={activeTab === item.id}
            unackAlertsCount={unackAlertsCount}
            onTabChange={onTabChange}
          />
        ))}
      </nav>

      <p className="hidden px-4 pb-4 text-xs leading-snug text-ink-3 xl:block">
        Research tool only. Not investment advice.
      </p>
    </aside>
  );
}

/** Mobile / tablet: horizontally scrollable tab strip. */
export function MobileNav({ activeTab, unackAlertsCount = 0, onTabChange }: NavProps) {
  return (
    <nav
      aria-label="Primary"
      className="no-scrollbar flex gap-1 overflow-x-auto border-b border-line bg-panel px-3 py-2 lg:hidden"
    >
      {NAV_ITEMS.map((item) => (
        <NavButton
          key={item.id}
          {...item}
          compact
          active={activeTab === item.id}
          unackAlertsCount={unackAlertsCount}
          onTabChange={onTabChange}
        />
      ))}
    </nav>
  );
}
