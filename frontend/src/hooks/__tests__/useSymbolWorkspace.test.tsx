import { renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useSymbolWorkspace } from "../useSymbolWorkspace";
import { quantApi } from "@/lib/api";

vi.mock("@/lib/api", () => ({
  quantApi: {
    getOHLCV: vi.fn(),
    getAnalysis: vi.fn(),
    getSignalHistory: vi.fn(),
  },
}));

describe("useSymbolWorkspace", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("retries once on transient failure and populates workspace state", async () => {
    const getOHLCV = vi.mocked(quantApi.getOHLCV);
    const getAnalysis = vi.mocked(quantApi.getAnalysis);
    const getSignalHistory = vi.mocked(quantApi.getSignalHistory);

    getOHLCV
      .mockRejectedValueOnce(new Error("transient"))
      .mockResolvedValueOnce({
        symbol: "RELIANCE",
        exchange: "NSE",
        timeframe: "1d",
        candles: [],
        freshness_status: "LIVE",
        data_source: "kite",
        last_successful_update: "2026-01-01T00:00:00Z",
      } as never);
    getAnalysis.mockResolvedValue({ symbol: "RELIANCE" } as never);
    getSignalHistory.mockResolvedValue([]);

    const { result } = renderHook(() => useSymbolWorkspace("RELIANCE", "NSE", "short_term", "1d"));

    await waitFor(() => expect(result.current.loadingSymbol).toBe(false));
    expect(result.current.freshnessStatus).toBe("LIVE");
    expect(result.current.dataSource).toBe("kite");
    expect(result.current.errorMsg).toBeNull();
    expect(getOHLCV).toHaveBeenCalledTimes(2);
  });

  it("clears previous symbol analysis immediately when symbol changes", async () => {
    const getOHLCV = vi.mocked(quantApi.getOHLCV);
    const getAnalysis = vi.mocked(quantApi.getAnalysis);
    const getSignalHistory = vi.mocked(quantApi.getSignalHistory);

    getOHLCV.mockResolvedValue({
      symbol: "RELIANCE",
      exchange: "NSE",
      timeframe: "1d",
      candles: [],
      freshness_status: "LIVE",
      data_source: "kite",
    } as never);
    getAnalysis.mockResolvedValueOnce({ signal: { symbol: "RELIANCE" } } as never);
    getSignalHistory.mockResolvedValue([]);

    const { result, rerender } = renderHook(
      ({ sym }) => useSymbolWorkspace(sym, "NSE", "short_term", "1d"),
      { initialProps: { sym: "RELIANCE" } }
    );

    await waitFor(() => expect(result.current.analysis).not.toBeNull());

    let resolveNext!: (v: unknown) => void;
    getAnalysis.mockImplementationOnce(() => new Promise((r) => { resolveNext = r; }) as never);

    rerender({ sym: "HDFCBANK" });
    expect(result.current.analysis).toBeNull();
    expect(result.current.loadingSymbol).toBe(true);

    resolveNext({ signal: { symbol: "HDFCBANK" } });
    await waitFor(() => expect(result.current.loadingSymbol).toBe(false));
  });
});
