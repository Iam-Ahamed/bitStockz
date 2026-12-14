"use client";

interface NoticesProps {
  errorMsg: string | null;
  toastMsg: string | null;
  onDismissError: () => void;
}

/** Floating error and confirmation messages. They no longer push the page layout down. */
export function Notices({ errorMsg, toastMsg, onDismissError }: NoticesProps) {
  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-[min(26rem,calc(100vw-2rem))] flex-col gap-2"
    >
      {errorMsg && (
        <div
          role="alert"
          className="pointer-events-auto rounded-lg border border-loss/40 bg-raised p-3 shadow-xl shadow-black/40"
        >
          <p className="text-sm font-medium text-ink">Something didn&apos;t load</p>
          <p className="mt-0.5 text-[13px] text-ink-2">{errorMsg}</p>
          <button
            type="button"
            onClick={onDismissError}
            className="mt-2 text-xs font-medium text-accent hover:underline"
          >
            Dismiss
          </button>
        </div>
      )}
      {toastMsg && (
        <div className="pointer-events-auto rounded-lg border border-line bg-raised px-3 py-2.5 text-[13px] text-ink shadow-xl shadow-black/40">
          {toastMsg}
        </div>
      )}
    </div>
  );
}
