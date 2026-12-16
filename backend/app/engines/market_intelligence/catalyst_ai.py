"""Phase 4: Free News & Catalyst Sentiment AI Engine (LLM + Deterministic Fallback)."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_BULLISH_KEYWORDS = {
    "beat", "beats", "surge", "surges", "rally", "rallies", "order win", "wins order",
    "contract", "upgrade", "upgraded", "outperform", "buyback", "dividend", "bonus",
    "expansion", "record profit", "strong growth", "breakout", "approval", "approved",
    "acquisition", "partnership", "profit jumps", "revenue rises", "bullish",
}

_BEARISH_KEYWORDS = {
    "miss", "misses", "slump", "slumps", "plunge", "plunges", "downgrade", "downgraded",
    "underperform", "sebi", "probe", "investigation", "penalty", "fine", "fraud",
    "default", "resigns", "resignation", "loss widens", "net loss", "fall", "falls",
    "warning", "layoff", "recall", "ban", "bearish", "pledge", "insolvency",
}

_HIGH_EVENT_RISK_KEYWORDS = {
    "earnings", "results", "q1", "q2", "q3", "q4", "sebi", "probe", "fraud",
    "merger", "demerger", "buyback", "board meeting", "agm", "egm", "split", "bonus",
}

_CATALYST_SYSTEM_PROMPT = (
    "You are an Indian equity news & catalyst analyst. Given recent news headlines for an NSE/BSE stock, "
    "return ONLY a valid JSON object with keys: "
    '"sentiment_score" (float from -1.0 very bearish to +1.0 very bullish), '
    '"event_risk" ("LOW", "MEDIUM", or "HIGH"), '
    '"catalyst_summary" (1-2 concise sentences), and '
    '"key_catalysts" (list of up to 3 short strings). '
    "Do not invent facts not present in the headlines."
)


class CatalystAIEngine:
    """Fetches recent stock news and scores sentiment & event risk via free LLM or lexicon fallback."""

    CACHE_TTL_SECONDS = 7200  # 2 hours per symbol

    def __init__(self, settings: Optional[Any] = None) -> None:
        self.settings = settings or get_settings()
        self._cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def analyze(self, symbol: str, exchange: str = "NSE", use_llm: bool = True) -> Dict[str, Any]:
        """Return cached or fresh catalyst sentiment & event-risk assessment for ``symbol``."""
        key = f"{exchange.upper()}:{symbol.upper()}"
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached and (now - cached[0]) < self.CACHE_TTL_SECONDS:
            return dict(cached[1])

        headlines = self._fetch_headlines(symbol, exchange)
        result = self._score_headlines(symbol, headlines, use_llm=use_llm)
        if len(self._cache) >= 512:
            self._cache.pop(next(iter(self._cache)), None)
        self._cache[key] = (now, dict(result))
        return result

    @staticmethod
    def _fetch_headlines(symbol: str, exchange: str = "NSE", max_items: int = 8) -> List[Dict[str, str]]:
        """Fetch recent headlines via yfinance (free, no API key)."""
        suffix = ".BO" if exchange.upper() == "BSE" else ".NS"
        ticker_sym = f"{symbol.upper()}{suffix}"
        try:
            import yfinance as yf

            raw_news = yf.Ticker(ticker_sym).news or []
            out: List[Dict[str, str]] = []
            for item in raw_news[:max_items]:
                content = item.get("content") if isinstance(item.get("content"), dict) else item
                title = str(content.get("title") or "").strip()
                if not title:
                    continue
                pub = content.get("provider")
                publisher = (
                    str(pub.get("displayName") or "")
                    if isinstance(pub, dict)
                    else str(content.get("publisher") or "")
                )
                pub_date = str(content.get("pubDate") or content.get("providerPublishTime") or "")
                out.append({"title": title, "publisher": publisher, "published_at": pub_date})
            return out
        except Exception as exc:
            logger.debug("catalyst_news_fetch_failed", symbol=ticker_sym, error=str(exc))
            return []

    def _llm_enabled(self) -> bool:
        return bool(self.settings.RESEARCH_LLM_ENABLED) and (
            str(self.settings.RESEARCH_LLM_PROVIDER or "none").lower() not in ("", "none")
        )

    def _score_headlines(self, symbol: str, headlines: List[Dict[str, str]], use_llm: bool = True) -> Dict[str, Any]:
        if not headlines:
            return {
                "symbol": symbol.upper(),
                "sentiment_score": 0.0,
                "sentiment_label": "NEUTRAL",
                "event_risk": "LOW",
                "catalyst_summary": "No recent news headlines found; neutral catalyst posture.",
                "key_catalysts": [],
                "headlines": [],
                "source": "no_news",
            }

        if use_llm and self._llm_enabled():
            try:
                llm_res = self._call_llm(symbol, headlines)
                if llm_res is not None:
                    llm_res["headlines"] = headlines[:5]
                    return llm_res
            except Exception as exc:
                logger.warning("catalyst_llm_fallback", symbol=symbol, error=str(exc))

        return self._lexicon_score(symbol, headlines)

    @staticmethod
    def _lexicon_score(symbol: str, headlines: List[Dict[str, str]]) -> Dict[str, Any]:
        bull_hits = 0
        bear_hits = 0
        event_hits: List[str] = []
        for h in headlines:
            low = h["title"].lower()
            bull_hits += sum(1 for kw in _BULLISH_KEYWORDS if kw in low)
            bear_hits += sum(1 for kw in _BEARISH_KEYWORDS if kw in low)
            for ev in _HIGH_EVENT_RISK_KEYWORDS:
                if ev in low and ev not in event_hits:
                    event_hits.append(ev)

        total = bull_hits + bear_hits
        score = round(max(-1.0, min(1.0, (bull_hits - bear_hits) / max(2, total))), 3) if total > 0 else 0.0
        label = "BULLISH" if score >= 0.2 else ("BEARISH" if score <= -0.2 else "NEUTRAL")
        event_risk = "HIGH" if len(event_hits) >= 2 else ("MEDIUM" if len(event_hits) == 1 else "LOW")
        summary = (
            f"Scored {len(headlines)} recent headlines for {symbol.upper()} "
            f"({bull_hits} bullish, {bear_hits} bearish cues; event_risk={event_risk})."
        )
        return {
            "symbol": symbol.upper(),
            "sentiment_score": score,
            "sentiment_label": label,
            "event_risk": event_risk,
            "catalyst_summary": summary,
            "key_catalysts": event_hits[:3],
            "headlines": headlines[:5],
            "source": "lexicon_fallback",
        }

    def _call_llm(self, symbol: str, headlines: List[Dict[str, str]]) -> Optional[Dict[str, Any]]:
        lines = [f"- {h['title']} ({h.get('publisher') or 'News'})" for h in headlines[:8]]
        user_prompt = f"Stock: {symbol.upper()}\nRecent headlines:\n" + "\n".join(lines)
        provider = str(self.settings.RESEARCH_LLM_PROVIDER or "").lower()
        timeout = float(self.settings.RESEARCH_LLM_TIMEOUT_SECONDS)

        if provider == "ollama":
            url = f"{self.settings.RESEARCH_LLM_BASE_URL.rstrip('/')}/api/generate"
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    url,
                    json={
                        "model": self.settings.RESEARCH_LLM_MODEL,
                        "prompt": f"{_CATALYST_SYSTEM_PROMPT}\n\n{user_prompt}",
                        "stream": False,
                        "options": {"temperature": 0.1},
                    },
                )
                resp.raise_for_status()
                raw = str(resp.json().get("response", ""))
        else:
            base = self.settings.RESEARCH_LLM_BASE_URL.rstrip("/")
            url = f"{base}/chat/completions" if base.endswith("/v1") or base.endswith("/openai") else f"{base}/v1/chat/completions"
            headers: Dict[str, str] = {}
            api_key = str(getattr(self.settings, "RESEARCH_LLM_API_KEY", "") or "").strip()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    url,
                    headers=headers,
                    json={
                        "model": self.settings.RESEARCH_LLM_MODEL,
                        "messages": [
                            {"role": "system", "content": _CATALYST_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.1,
                    },
                )
                resp.raise_for_status()
                choices = resp.json().get("choices") or []
                raw = str(choices[0].get("message", {}).get("content", "")) if choices else ""

        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        score = round(max(-1.0, min(1.0, float(parsed.get("sentiment_score", 0.0)))), 3)
        label = "BULLISH" if score >= 0.2 else ("BEARISH" if score <= -0.2 else "NEUTRAL")
        ev_risk = str(parsed.get("event_risk", "LOW")).upper()
        if ev_risk not in ("LOW", "MEDIUM", "HIGH"):
            ev_risk = "LOW"
        return {
            "symbol": symbol.upper(),
            "sentiment_score": score,
            "sentiment_label": label,
            "event_risk": ev_risk,
            "catalyst_summary": str(parsed.get("catalyst_summary") or "").strip()[:300],
            "key_catalysts": [str(c)[:80] for c in (parsed.get("key_catalysts") or [])[:3]],
            "source": f"llm:{provider}",
        }

    def rank_screener_candidates(
        self,
        candidates: List[Dict[str, Any]],
        horizon: str,
        total_scanned: int,
    ) -> Dict[str, Any]:
        """Compare accumulated top screener setups side-by-side via a single batched LLM call."""
        if not candidates:
            return {"market_summary": None, "rankings": {}, "source": "empty"}

        if self._llm_enabled():
            try:
                system_msg = (
                    "You are a senior Indian equity portfolio strategist. You are given the top accumulated "
                    f"setups from a {total_scanned}-stock NSE scan ({horizon} horizon), including chart structure, "
                    "ML probabilities, MTF alignment, R:R, RSI, relative volume, and news catalysts. "
                    "Compare all candidates against each other and rank them from best to worst. "
                    "Return ONLY valid JSON with keys: "
                    '"market_summary" (2 concise sentences summarizing the overall scan & best opportunities) and '
                    '"rankings" (list of objects with "symbol", "ai_rank" (1..N), '
                    '"ai_conviction_score" (0-100 float), and "ai_pick_rationale" (1 concise sentence)). '
                    "Prioritize actionable BUY/SELL setups with strong ML probability, clean R:R, and supportive catalysts."
                )
                user_msg = json.dumps({"horizon": horizon, "total_scanned": total_scanned, "candidates": candidates}, default=str)
                provider = str(self.settings.RESEARCH_LLM_PROVIDER or "").lower()
                timeout = max(25.0, float(self.settings.RESEARCH_LLM_TIMEOUT_SECONDS))
                if provider == "ollama":
                    url = f"{self.settings.RESEARCH_LLM_BASE_URL.rstrip('/')}/api/generate"
                    with httpx.Client(timeout=timeout) as client:
                        resp = client.post(
                            url,
                            json={
                                "model": self.settings.RESEARCH_LLM_MODEL,
                                "prompt": f"{system_msg}\n\n{user_msg}",
                                "stream": False,
                                "options": {"temperature": 0.1},
                            },
                        )
                        resp.raise_for_status()
                        raw = str(resp.json().get("response", ""))
                else:
                    base = self.settings.RESEARCH_LLM_BASE_URL.rstrip("/")
                    url = f"{base}/chat/completions" if base.endswith("/v1") or base.endswith("/openai") else f"{base}/v1/chat/completions"
                    headers: Dict[str, str] = {}
                    api_key = str(getattr(self.settings, "RESEARCH_LLM_API_KEY", "") or "").strip()
                    if api_key:
                        headers["Authorization"] = f"Bearer {api_key}"
                    with httpx.Client(timeout=timeout) as client:
                        resp = client.post(
                            url,
                            headers=headers,
                            json={
                                "model": self.settings.RESEARCH_LLM_MODEL,
                                "messages": [
                                    {"role": "system", "content": system_msg},
                                    {"role": "user", "content": user_msg},
                                ],
                                "temperature": 0.1,
                            },
                        )
                        resp.raise_for_status()
                        choices = resp.json().get("choices") or []
                        raw = str(choices[0].get("message", {}).get("content", "")) if choices else ""

                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    rank_map: Dict[str, Dict[str, Any]] = {}
                    for idx, row in enumerate(parsed.get("rankings") or [], start=1):
                        sym = str(row.get("symbol") or "").upper().strip()
                        if not sym:
                            continue
                        rank_map[sym] = {
                            "ai_rank": int(row.get("ai_rank") or idx),
                            "ai_conviction_score": round(max(0.0, min(100.0, float(row.get("ai_conviction_score", 50.0)))), 1),
                            "ai_pick_rationale": str(row.get("ai_pick_rationale") or "").strip()[:240],
                        }
                    if rank_map:
                        return {
                            "market_summary": str(parsed.get("market_summary") or "").strip()[:400],
                            "rankings": rank_map,
                            "source": f"llm:{provider}",
                        }
            except Exception as exc:
                logger.warning("screener_llm_rank_fallback", error=str(exc))

        # Deterministic fallback ranking over accumulated candidates
        rank_map = {}
        for idx, c in enumerate(candidates, start=1):
            sym = str(c.get("symbol") or "").upper()
            rank_map[sym] = {
                "ai_rank": idx,
                "ai_conviction_score": round(float(c.get("ranking_score") or 50.0), 1),
                "ai_pick_rationale": f"{c.get('action')} ({c.get('strategy_name')}) with R:R {c.get('risk_reward_ratio')} and ML {c.get('calibrated_ml_probability')}.",
            }
        return {
            "market_summary": f"Scanned {total_scanned} stocks ({horizon}); ranked top {len(candidates)} setups by quantitative score, ML probability, and R:R.",
            "rankings": rank_map,
            "source": "deterministic_fallback",
        }
