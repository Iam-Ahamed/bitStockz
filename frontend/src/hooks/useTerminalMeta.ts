"use client";

import { useCallback, useState } from "react";
import { quantApi } from "@/lib/api";
import type {
  HealthResponse,
  InstrumentItem,
  MarketOverview,
  ProviderCapability,
} from "@/types/market";

/** Shared bootstrap metadata loader for terminal pages (health, instruments, overview, providers). */
export function useTerminalMeta() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<MarketOverview | null>(null);
  const [instruments, setInstruments] = useState<InstrumentItem[]>([]);
  const [providers, setProviders] = useState<ProviderCapability[]>([]);

  const loadMeta = useCallback(async (onOverview?: (ov: MarketOverview) => void) => {
    const [h, inst, ov, prov] = await Promise.allSettled([
      quantApi.getHealth(),
      quantApi.getInstruments(),
      quantApi.getOverview(),
      quantApi.getProviders(),
    ]);
    if (h.status === "fulfilled") setHealth(h.value);
    if (inst.status === "fulfilled") setInstruments(inst.value);
    if (ov.status === "fulfilled") {
      setOverview(ov.value);
      onOverview?.(ov.value);
    }
    if (prov.status === "fulfilled") setProviders(prov.value);
  }, []);

  return {
    health,
    overview,
    instruments,
    providers,
    setHealth,
    setOverview,
    setInstruments,
    setProviders,
    loadMeta,
  };
}
