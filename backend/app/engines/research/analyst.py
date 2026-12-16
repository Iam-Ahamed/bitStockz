"""Analyst-only LLM adapter for the Research Lab.

The LLM is *never* a source of numbers.  It receives an already-computed metrics
payload and writes a plain-language commentary.  If the configured endpoint is
disabled or unreachable we fall back to the deterministic analyst, so the lab is
fully functional offline and with no paid API keys.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are a quantitative research analyst. You are given JSON containing metrics that "
    "have already been computed by deterministic Python backtests. Do NOT invent, estimate, "
    "or alter any number. Do NOT give investment advice or claim guaranteed profitability. "
    "Write a concise, skeptical summary: what was tested, the out-of-sample evidence, the "
    "failed promotion rules (if any), and the key risks/limitations. Reference only numbers "
    "present in the JSON."
)


class ResearchAnalyst:
    """Configurable local/free LLM analyst with deterministic fallback."""

    def __init__(self, settings: Optional[Any] = None) -> None:
        self.settings = settings or get_settings()

    # ------------------------------------------------------------------ public
    def enabled(self) -> bool:
        return bool(self.settings.RESEARCH_LLM_ENABLED) and (
            self.settings.RESEARCH_LLM_PROVIDER or "none"
        ).lower() not in ("", "none")

    def __call__(self, record: Dict[str, Any]) -> Dict[str, str]:
        from app.engines.research.runner import deterministic_analyst

        base = deterministic_analyst(record)
        if not self.enabled():
            base["provider"] = "deterministic"
            return base

        payload = {
            "hypothesis_id": record.get("hypothesis_id"),
            "category": record.get("category"),
            "status": record.get("status"),
            "params": record.get("params"),
            "cost_assumptions": record.get("cost_assumptions"),
            "in_sample": _strip(record.get("metrics_is", {})),
            "out_of_sample": _strip(record.get("metrics_oos", {})),
            "paper_replay": _strip(record.get("metrics_paper_replay", {})),
            "promotion_check": record.get("promotion_check", {}),
            "acceptance": record.get("acceptance", {}),
        }
        prompt = (
            _SYSTEM_PROMPT
            + "\n\nComputed results JSON:\n"
            + json.dumps(payload, default=str, indent=2)
            + "\n\nReturn 3-6 sentences of plain text."
        )
        try:
            provider = (self.settings.RESEARCH_LLM_PROVIDER or "").lower()
            if provider == "ollama":
                text = self._call_ollama(prompt)
            else:
                text = self._call_openai_compatible(prompt)
            if text and text.strip():
                return {
                    "summary": text.strip(),
                    "provider": provider,
                    "model": self.settings.RESEARCH_LLM_MODEL,
                    "disclaimer": base["disclaimer"],
                }
        except Exception as exc:
            logger.warning("research_llm_unavailable", error=str(exc))
        base["provider"] = "deterministic_fallback"
        return base

    # --------------------------------------------------------------- providers
    def _call_ollama(self, prompt: str) -> str:
        url = f"{self.settings.RESEARCH_LLM_BASE_URL.rstrip('/')}/api/generate"
        with httpx.Client(timeout=float(self.settings.RESEARCH_LLM_TIMEOUT_SECONDS)) as client:
            resp = client.post(
                url,
                json={
                    "model": self.settings.RESEARCH_LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.2},
                },
            )
            resp.raise_for_status()
            return str(resp.json().get("response", ""))

    def _call_openai_compatible(self, prompt: str) -> str:
        base = self.settings.RESEARCH_LLM_BASE_URL.rstrip("/")
        url = f"{base}/chat/completions" if base.endswith("/v1") or base.endswith("/openai") else f"{base}/v1/chat/completions"
        headers: Dict[str, str] = {}
        api_key = str(getattr(self.settings, "RESEARCH_LLM_API_KEY", "") or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        with httpx.Client(timeout=float(self.settings.RESEARCH_LLM_TIMEOUT_SECONDS)) as client:
            resp = client.post(
                url,
                headers=headers,
                json={
                    "model": self.settings.RESEARCH_LLM_MODEL,
                    "messages": [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if choices:
                return str(choices[0].get("message", {}).get("content", ""))
            return ""


def _strip(block: Any) -> Dict[str, Any]:
    """Keep only scalar metric fields (drops bulky trade/regime arrays)."""
    if not isinstance(block, dict):
        return {}
    out: Dict[str, Any] = {}
    for key, value in block.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            out[key] = value
    return out
