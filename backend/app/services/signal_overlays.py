"""Confirmed TradingView chart overlay assembly for SignalService."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from app.schemas.signal import (
    ChartLevelOut,
    ChartMarkerOut,
    ChartOverlaysOut,
    ChartPointOut,
    ChartZoneOut,
)


def build_confirmed_overlays(
    enriched: pd.DataFrame,
    price_action: Dict[str, object],
    smc: Dict[str, object],
    allow_confirmed: bool,
) -> ChartOverlaysOut:
    """Assemble strictly confirmed TradingView chart overlay primitives."""
    if not allow_confirmed:
        return ChartOverlaysOut()

    markers = [
        ChartMarkerOut(
            time=int(ev["time"]),
            price=float(ev["price"]),
            label=f"{ev['type']} ({ev['scope'][:3]})",
            direction=str(ev["direction"]),
            confirmed=True,
        )
        for ev in price_action.get("structure_events", [])  # type: ignore[union-attr]
        if ev.get("confirmed")
    ]

    liq_zones: List[ChartLevelOut] = []
    for pool in (
        smc.get("buy_side_liquidity", [])  # type: ignore[operator]
        + smc.get("sell_side_liquidity", [])  # type: ignore[operator]
        + smc.get("equal_highs", [])  # type: ignore[operator]
        + smc.get("equal_lows", [])  # type: ignore[operator]
    ):
        if pool.get("confirmed"):
            liq_zones.append(
                ChartLevelOut(
                    price=float(pool["price"]),
                    label=str(pool.get("label", "LIQ")),
                    level_type="LIQUIDITY",
                    confirmed=True,
                )
            )

    fvg_zones = [
        ChartZoneOut(
            low=float(f["low"]),
            high=float(f["high"]),
            midpoint=float(f["consequent_encroachment"]),
            label=f"{f['direction'][:4]} FVG",
            direction=str(f["direction"]),
            time=int(f["time"]),
            confirmed=True,
        )
        for f in smc.get("fvgs", [])  # type: ignore[union-attr]
        if f.get("confirmed") and not f.get("mitigated")
    ]

    obs = [
        ChartZoneOut(
            low=float(ob["zone_low"]),
            high=float(ob["zone_high"]),
            midpoint=round((float(ob["zone_low"]) + float(ob["zone_high"])) / 2.0, 2),
            label=f"{ob['direction'][:4]} {ob['block_type'][:2]}",
            direction=str(ob["direction"]),
            time=int(ob["time"]),
            confirmed=True,
        )
        for ob in (smc.get("order_blocks", []) + smc.get("breaker_blocks", []))  # type: ignore[operator]
        if ob.get("confirmed")
    ]

    sr_levels = [
        ChartLevelOut(
            price=float(lvl["price"]),
            label=f"{lvl['level_type'][:3]} ({lvl['touches']}x)",
            level_type=str(lvl["level_type"]),
            touches=int(lvl.get("touches", 1)),
            role_reversal=bool(lvl.get("role_reversal", False)),
            confirmed=True,
        )
        for lvl in price_action.get("horizontal_levels", [])[:6]  # type: ignore[index]
        if lvl.get("confirmed")
    ]

    avwap_pts = [
        ChartPointOut(time=int(ts.timestamp()), value=round(float(val), 2))
        for ts, val in enriched["anchored_vwap"].tail(180).items()
        if pd.notna(val)
    ]

    return ChartOverlaysOut(
        bos_choch_markers=markers[-8:],
        liquidity_zones=liq_zones[:6],
        fvg_zones=fvg_zones[-4:],
        order_blocks=obs[-4:],
        support_resistance=sr_levels,
        anchored_vwap=avwap_pts,
    )
