import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { computeBackoffDelayMs, connectMarketStream, type WsConnectionState } from "../ws";

class MockWebSocket {
  static OPEN = 1;
  static instances: MockWebSocket[] = [];
  readyState = 0;
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((evt: { data: string }) => void) | null = null;

  constructor(public url: string) {
    MockWebSocket.instances.push(this);
  }

  close() {
    this.readyState = 3;
    this.onclose?.();
  }
}

describe("connectMarketStream", () => {
  beforeEach(() => {
    MockWebSocket.instances = [];
    vi.useFakeTimers();
    vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        json: async () => ({ ticket: "ws-ticket-1", expires_in_seconds: 30 }),
      }))
    );
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("computes bounded exponential backoff with jitter", () => {
    const d0 = computeBackoffDelayMs(0, 1000, 30000);
    const d2 = computeBackoffDelayMs(2, 1000, 30000);
    expect(d0).toBeGreaterThanOrEqual(1000);
    expect(d0).toBeLessThanOrEqual(1500);
    expect(d2).toBeGreaterThanOrEqual(4000);
    expect(d2).toBeLessThanOrEqual(4500);
  });

  it("reconnects with backoff and transitions to offline after maxRetries", async () => {
    const states: WsConnectionState[] = [];
    const disconnect = connectMarketStream("RELIANCE", "1d", () => {}, undefined, "NSE", {
      maxRetries: 2,
      baseDelayMs: 100,
      maxDelayMs: 1000,
      onStateChange: (s) => states.push(s),
    });

    await vi.waitFor(() => expect(MockWebSocket.instances).toHaveLength(1));
    expect(MockWebSocket.instances[0].url).toContain("ticket=ws-ticket-1");
    expect(MockWebSocket.instances[0].url).not.toContain("api_key=");
    MockWebSocket.instances[0].onopen?.();
    expect(states).toEqual(["connected"]);

    // Drop connection -> attempt 1
    MockWebSocket.instances[0].onclose?.();
    expect(states[states.length - 1]).toBe("reconnecting");

    vi.advanceTimersByTime(500);
    await vi.waitFor(() => expect(MockWebSocket.instances).toHaveLength(2));

    // Drop again -> attempt 2
    MockWebSocket.instances[1].onclose?.();
    expect(states[states.length - 1]).toBe("reconnecting");

    vi.advanceTimersByTime(1000);
    await vi.waitFor(() => expect(MockWebSocket.instances).toHaveLength(3));

    // Drop 3rd time -> maxRetries reached -> offline
    MockWebSocket.instances[2].onclose?.();
    expect(states[states.length - 1]).toBe("offline");

    disconnect();
  });
});
