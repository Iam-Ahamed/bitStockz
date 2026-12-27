"use client";

import { AlertCircle, X } from "lucide-react";
import { sanitizeUiError } from "@/lib/format";

interface NoticesProps {
  errorMsg: string | null;
  toastMsg: string | null;
  onDismissError: () => void;
}

/**
 * Floating status messages. Sanitizes raw DB/network errors and sits above the
 * mobile bottom navigation bar so controls stay reachable.
 */
export function Notices({ errorMsg, toastMsg, onDismissError }: NoticesProps) {
  if (!errorMsg && !toastMsg) return null;
  const safeError = errorMsg ? sanitizeUiError(errorMsg) : null;

  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed bottom-20 left-3 right-3 z-50 flex flex-col gap-2 sm:left-auto sm:right-4 sm:w-[24rem] lg:bottom-4"
    >
      {safeError && (
        <div
          role="alert"
          className="pointer-events-auto flex items-start gap-2.5 rounded-xl border border-loss/40 bg-panel p-3 shadow-lg"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-loss" aria-hidden="true" />
          <div className="min-w-0 flex-1">
            <p className="text-xs font-semibold text-ink">Couldn&apos;t load some data</p>
            <p className="mt-0.5 text-xs leading-relaxed text-ink-2">{safeError}</p>
          </div>
          <button
            type="button"
            onClick={onDismissError}
            aria-label="Dismiss message"
            className="rounded-md p-1 text-ink-3 transition-colors hover:bg-raised hover:text-ink"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}
      {toastMsg && (
        <div className="pointer-events-auto rounded-xl border border-line bg-panel px-3 py-2.5 text-xs text-ink shadow-lg">
          {toastMsg}
        </div>
      )}
    </div>
  );
}
