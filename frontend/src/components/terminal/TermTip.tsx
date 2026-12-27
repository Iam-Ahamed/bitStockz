"use client";

import { useEffect, useId, useRef, useState } from "react";
import { HelpCircle } from "lucide-react";

interface TermTipProps {
  term?: string;
  text: string;
  className?: string;
}

/**
 * Mobile- and keyboard-friendly plain-English explanation.
 * Works on hover, keyboard focus, and tap/click (closes on Escape or outside click).
 */
export function TermTip({ term, text, className = "" }: TermTipProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLSpanElement>(null);
  const tooltipId = useId();

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: MouseEvent | TouchEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("touchstart", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("touchstart", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  return (
    <span
      ref={rootRef}
      className={`group relative inline-flex shrink-0 items-center align-middle ${className}`}
    >
      <button
        type="button"
        aria-label={term ? `Explain ${term}` : text}
        aria-expanded={open}
        aria-describedby={tooltipId}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((prev) => !prev);
        }}
        className="inline-flex h-4 w-4 items-center justify-center rounded-full text-ink-3 transition-colors hover:text-accent focus-visible:text-accent"
      >
        <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
      </button>
      <span
        id={tooltipId}
        role="tooltip"
        className={`absolute bottom-full left-1/2 z-50 mb-2 w-60 -translate-x-1/2 rounded-lg border border-line bg-raised px-3 py-2 text-left text-xs font-normal leading-snug text-ink shadow-xl transition-opacity duration-150 ${
          open
            ? "pointer-events-auto visible opacity-100"
            : "pointer-events-none invisible opacity-0 group-hover:visible group-hover:opacity-100 group-focus-within:visible group-focus-within:opacity-100"
        }`}
      >
        {term && <span className="mb-0.5 block font-semibold text-ink">{term}</span>}
        <span className="text-ink-2">{text}</span>
      </span>
    </span>
  );
}
