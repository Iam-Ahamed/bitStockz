"use client";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="flex min-h-screen items-center justify-center bg-canvas p-6">
      <div role="alert" className="w-full max-w-md rounded-xl border border-line bg-panel p-6">
        <h2 className="text-base font-semibold text-ink">This view couldn&apos;t be drawn</h2>
        <p className="mt-2 text-[13px] leading-relaxed text-ink-2">
          {error?.message || "An unexpected error stopped the page from rendering."}
        </p>
        {error?.digest && (
          <p className="num mt-2 text-xs text-ink-3">Reference: {error.digest}</p>
        )}
        <button
          type="button"
          onClick={() => reset()}
          className="mt-5 rounded-lg bg-accent px-4 py-2 text-[13px] font-semibold text-canvas transition hover:brightness-110"
        >
          Reload this view
        </button>
      </div>
    </div>
  );
}
