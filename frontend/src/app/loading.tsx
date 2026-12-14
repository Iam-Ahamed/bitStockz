export default function LoadingTerminal() {
  return (
    <div className="flex min-h-screen bg-canvas" aria-busy="true" aria-label="Loading terminal">
      <div className="hidden w-[64px] shrink-0 border-r border-line bg-panel lg:block xl:w-[216px]" />
      <div className="flex-1">
        <div className="flex h-[58px] items-center justify-between border-b border-line px-5">
          <div className="h-4 w-28 animate-pulse rounded bg-raised" />
          <div className="h-7 w-72 animate-pulse rounded-lg bg-raised" />
        </div>
        <div className="h-10 border-b border-line bg-panel" />
        <div className="space-y-4 p-5">
          <div className="h-[196px] animate-pulse rounded-xl border border-line bg-panel" />
          <div className="grid gap-4 xl:grid-cols-12">
            <div className="h-80 animate-pulse rounded-xl border border-line bg-panel xl:col-span-8" />
            <div className="h-80 animate-pulse rounded-xl border border-line bg-panel xl:col-span-4" />
          </div>
        </div>
      </div>
    </div>
  );
}
