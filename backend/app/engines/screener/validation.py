"""Post-scan data validation for screener rows.

Every value the terminal shows must be internally consistent: prices positive, the stop
and the target on the correct side of entry, probabilities inside [0, 1], a bar timestamp
that is not in the future, and no duplicate symbol. A scan returns this summary so a
1,300-stock run is validated before anyone acts on it.
"""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

MAX_REPORTED_ISSUES = 25
_DIRECTIONAL = ("BUY", "SELL")


def _action_value(row: Any) -> str:
    action = getattr(row, "action", None)
    return str(getattr(action, "value", action) or "")


def _parse_utc(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def validate_scan_rows(
    rows: Sequence[Any],
    *,
    scanned_count: int,
    eligible_count: int,
) -> Dict[str, Any]:
    """Check every scan row for self-consistency and return a summary dict."""
    issues: List[Dict[str, str]] = []
    checks_run = 0
    checks_passed = 0
    now = datetime.now(timezone.utc)
    seen: Dict[str, int] = {}

    def check(symbol: str, name: str, ok: bool, detail: str) -> None:
        nonlocal checks_run, checks_passed
        checks_run += 1
        if ok:
            checks_passed += 1
            return
        if len(issues) < MAX_REPORTED_ISSUES:
            issues.append({"symbol": symbol or "-", "check": name, "detail": detail})

    for row in rows:
        symbol = str(getattr(row, "symbol", "") or "").upper()
        action = _action_value(row)
        directional = action in _DIRECTIONAL
        last_price = float(getattr(row, "last_price", 0.0) or 0.0)
        entry_price = float(getattr(row, "entry_price", 0.0) or 0.0)
        stop_loss = getattr(row, "stop_loss", None)
        target_1 = getattr(row, "target_1", None)
        ml_prob = getattr(row, "calibrated_ml_probability", None)
        composite = float(getattr(row, "composite_score", 0.0) or 0.0)
        confidence = float(getattr(row, "confidence_score", 0.0) or 0.0)
        risk_reward = getattr(row, "risk_reward_ratio", None)
        change_pct = float(getattr(row, "change_pct", 0.0) or 0.0)
        bar_ts = _parse_utc(getattr(row, "last_data_update", None))

        seen[symbol] = seen.get(symbol, 0) + 1
        check(symbol, "SYMBOL", bool(symbol), "Symbol is empty.")
        check(symbol, "UNIQUE_SYMBOL", seen[symbol] == 1, f"Symbol appears {seen[symbol]} times in one scan.")
        check(symbol, "LAST_PRICE", last_price > 0, f"last_price={last_price} is not positive.")
        check(symbol, "ENTRY_PRICE", entry_price > 0, f"entry_price={entry_price} is not positive.")
        check(
            symbol,
            "CHANGE_PCT",
            abs(change_pct) <= 50.0,
            f"change_pct={change_pct} is outside +/-50%.",
        )
        check(
            symbol,
            "COMPOSITE_SCORE",
            -100.0 <= composite <= 100.0,
            f"composite_score={composite} is outside [-100, 100].",
        )
        check(
            symbol,
            "CONFIDENCE_SCORE",
            0.0 <= confidence <= 100.0,
            f"confidence_score={confidence} is outside [0, 100].",
        )
        check(
            symbol,
            "ML_PROBABILITY",
            ml_prob is None or 0.0 <= float(ml_prob) <= 1.0,
            f"calibrated_ml_probability={ml_prob} is outside [0, 1].",
        )
        check(
            symbol,
            "RISK_REWARD",
            risk_reward is None or float(risk_reward) >= 0.0,
            f"risk_reward_ratio={risk_reward} is negative.",
        )
        check(
            symbol,
            "BAR_TIMESTAMP",
            bar_ts is not None and bar_ts <= now + timedelta(days=1),
            f"last_data_update={getattr(row, 'last_data_update', None)} is missing or in the future.",
        )

        if directional and stop_loss is not None:
            stop_ok = (
                float(stop_loss) < entry_price if action == "BUY" else float(stop_loss) > entry_price
            )
            check(
                symbol,
                "STOP_SIDE",
                stop_ok,
                f"{action} stop_loss={stop_loss} is on the wrong side of entry_price={entry_price}.",
            )
        if directional and target_1 is not None:
            target_ok = (
                float(target_1) > entry_price if action == "BUY" else float(target_1) < entry_price
            )
            check(
                symbol,
                "TARGET_SIDE",
                target_ok,
                f"{action} target_1={target_1} is on the wrong side of entry_price={entry_price}.",
            )

    check("-", "SCAN_COUNT", scanned_count > 0, f"scanned_count={scanned_count} is not positive.")
    check(
        "-",
        "ELIGIBLE_WITHIN_SCAN",
        0 <= eligible_count <= scanned_count,
        f"eligible_count={eligible_count} is outside [0, {scanned_count}].",
    )

    checks_failed = checks_run - checks_passed
    status = "PASSED" if checks_run > 0 and checks_failed == 0 else "FAILED"
    return {
        "status": status,
        "items_checked": len(rows),
        "checks_run": checks_run,
        "checks_passed": checks_passed,
        "checks_failed": checks_failed,
        "issues": issues,
        "checked_at": now.isoformat(),
    }
