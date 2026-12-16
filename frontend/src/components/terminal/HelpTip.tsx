"use client";

import { useId } from "react";
import { HelpCircle } from "lucide-react";

interface HelpTipProps {
  text: string;
  className?: string;
}

/** Subtle inline "?" icon showing a plain-English explanation on hover or focus. */
export function HelpTip({ text, className = "" }: HelpTipProps) {
  const tooltipId = useId();
  return (
    <span
      className={`group relative inline-flex shrink-0 items-center align-middle ${className}`}
      tabIndex={0}
      aria-label={text}
      aria-describedby={tooltipId}
    >
      <HelpCircle className="h-3.5 w-3.5 text-ink-3 transition-colors group-hover:text-accent group-focus:text-accent" />
      <span
        id={tooltipId}
        role="tooltip"
        className="pointer-events-none invisible absolute bottom-full left-1/2 z-50 mb-1.5 w-56 -translate-x-1/2 rounded-lg border border-line bg-raised px-2.5 py-2 text-[11px] font-normal leading-snug text-ink shadow-xl opacity-0 transition-opacity duration-150 group-hover:visible group-hover:opacity-100 group-focus:visible group-focus:opacity-100"
      >
        {text}
      </span>
    </span>
  );
}
