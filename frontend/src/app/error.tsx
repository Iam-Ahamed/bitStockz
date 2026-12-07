"use client";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-[#0b0f17] p-6 text-slate-200">
      <div className="max-w-md rounded-lg border border-rose-500/40 bg-[#0f1623] p-6 text-center shadow-lg">
        <h2 className="text-sm font-bold uppercase tracking-wider text-rose-400">
          Terminal View Error Recovered
        </h2>
        <p className="mt-2 text-xs text-slate-300">
          {error?.message || "An unexpected client rendering error occurred."}
        </p>
        <button
          type="button"
          onClick={() => reset()}
          className="mt-4 rounded bg-sky-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
        >
          Reload Terminal Workspace
        </button>
      </div>
    </div>
  );
}
