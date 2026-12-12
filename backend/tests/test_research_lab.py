"""Tests for the Phase 3 Autonomous Quant Strategy Research Lab.

Covers deterministic signal builders, bounded parameter search, the chronological
train/OOS/paper split, governance preconditions, rollback, persistence lifecycle and
the analyst fallback.  All tests run offline on injected synthetic frames.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.engines.research.analyst import ResearchAnalyst
from app.engines.research.catalog import (
    build_signal_series,
    enumerate_param_combos,
    get_hypothesis,
)
from app.engines.research.data import dataset_from_frames
from app.engines.research.governance import ResearchGovernance
from app.engines.research.runner import ResearchRunner, deterministic_analyst, plan_split
from app.services.research_service import ResearchService


def _trend_frame(n: int = 320, seed: int = 3, base: float = 500.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n, freq="B", tz="UTC")
    drift = np.cumsum(rng.normal(loc=0.45, scale=3.2, size=n))
    close = base + drift
    opens = close - rng.normal(0.0, 1.5, size=n)
    highs = np.maximum(opens, close) + np.abs(rng.normal(2.0, 1.0, size=n))
    lows = np.minimum(opens, close) - np.abs(rng.normal(2.0, 1.0, size=n))
    volumes = rng.integers(400_000, 2_500_000, size=n)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": close, "volume": volumes},
        index=dates,
    )


def test_plan_split_is_chronological_and_complete():
    plan = plan_split(320, train_ratio=0.60, oos_ratio=0.25)
    assert 0 < plan.train_end < plan.oos_end <= plan.total
    assert plan.train_bars == plan.train_end
    assert plan.oos_bars == plan.oos_end - plan.train_end
    assert plan.paper_bars == plan.total - plan.oos_end
    assert plan.train_bars + plan.oos_bars + plan.paper_bars == plan.total


def test_param_combos_are_bounded():
    hyp = get_hypothesis("momentum_ema_rsi")
    combos = enumerate_param_combos(hyp, max_combos=3)
    assert len(combos) == 3
    # Every combo carries merged base params.
    assert all("rsi_low" in c for c in combos)


def test_signal_builders_are_aligned_binary():
    from app.engines.technical.indicators import TechnicalAnalysisEngine

    enriched = TechnicalAnalysisEngine().compute_dataframe(_trend_frame())
    for family, params in (
        ("momentum_ema_rsi", {"rsi_low": 48.0, "rsi_high": 68.0, "require_macd": True}),
        ("breakout_donchian_volume", {"lookback": 20, "rel_vol_min": 1.2}),
        ("trend_adx_stack", {"adx_min": 16.0, "slope_min": 0.0}),
    ):
        sig = build_signal_series(family, enriched, params, toggles={})
        assert len(sig) == len(enriched)
        assert set(np.unique(sig.to_numpy())).issubset({0, 1})


def test_runner_end_to_end_is_reproducible():
    frames = {"AAA": _trend_frame(seed=11), "BBB": _trend_frame(seed=12, base=800.0)}
    ds = dataset_from_frames(frames)
    runner = ResearchRunner()
    record = runner.run("momentum_ema_rsi", ds, initial_capital=500_000.0)

    for key in (
        "hypothesis_id", "status", "code_version", "params", "dataset", "splits",
        "cost_assumptions", "metrics_is", "metrics_oos", "metrics_paper_replay",
        "acceptance", "promotion_check", "decision_reasons", "analyst",
    ):
        assert key in record
    assert record["status"] in ("CHALLENGER", "REJECTED")
    assert record["code_version"].startswith("phase3-research-lab")
    assert record["dataset"]["fingerprint_sha256"]
    # Re-running the same deterministic inputs reproduces the same best params + OOS trades.
    record2 = runner.run("momentum_ema_rsi", dataset_from_frames(frames), initial_capital=500_000.0)
    assert record["params"] == record2["params"]
    assert record["metrics_oos"]["trades"] == record2["metrics_oos"]["trades"]
    assert record["metrics_oos"]["expectancy_pct"] == record2["metrics_oos"]["expectancy_pct"]
    # Bounded one-at-a-time ablation recorded (one entry per toggle).
    assert len(record["feature_ablation"]) == len(get_hypothesis("momentum_ema_rsi").feature_toggles)
    # Promotion can never be decided on in-sample alone: flags exist and gate is explicit.
    assert "eligible" in record["promotion_check"]


def _eligible_experiment(exp_id: str = "exp_a", trades: int = 25) -> dict:
    return {
        "experiment_id": exp_id,
        "hypothesis_id": "momentum_ema_rsi",
        "code_version": "phase3-research-lab/1.0.0",
        "params": {"rsi_low": 48.0},
        "feature_toggles": {"use_macd": True},
        "promotion_check": {"eligible": True, "failed_rules": []},
        "metrics_oos": {"expectancy_pct": 0.2, "trades": 30, "profit_factor": 1.3},
        "metrics_paper_replay": {
            "trades": trades,
            "sufficient_observations": trades >= 20,
            "max_drawdown_pct": 4.0,
            "expectancy_pct": 0.15,
            "profit_factor": 1.2,
        },
    }


def test_governance_blocks_promotion_without_enough_paper(tmp_path):
    gov = ResearchGovernance(state_path=tmp_path / "gov.json")
    exp = _eligible_experiment(trades=3)
    ready = gov.evaluate_promotion(exp, exp["metrics_paper_replay"])
    assert ready["ready"] is False
    with pytest.raises(ValueError):
        gov.approve_promotion(exp, exp["metrics_paper_replay"], approver="alice")


def test_governance_promotion_and_rollback(tmp_path):
    gov = ResearchGovernance(state_path=tmp_path / "gov.json")
    a = _eligible_experiment("exp_a")
    b = _eligible_experiment("exp_b")
    gov.approve_promotion(a, a["metrics_paper_replay"], approver="alice", note="first")
    assert gov.get_champion()["experiment_id"] == "exp_a"
    gov.approve_promotion(b, b["metrics_paper_replay"], approver="bob", note="second")
    assert gov.get_champion()["experiment_id"] == "exp_b"
    restored = gov.rollback(approver="carol")
    assert restored["experiment_id"] == "exp_a"
    assert any(e["decision"] == "ROLLED_BACK" for e in gov.approvals())


def test_service_persistence_lifecycle_and_immutability(tmp_path):
    gov = ResearchGovernance(state_path=tmp_path / "gov.json")
    svc = ResearchService(
        experiments_path=tmp_path / "exp.json",
        cycles_path=tmp_path / "cycles.json",
        governance=gov,
    )
    exp = _eligible_experiment("exp_x")
    saved = svc.save_experiment(exp)
    assert saved["experiment_id"] == "exp_x"
    assert svc.get_experiment("exp_x")["hypothesis_id"] == "momentum_ema_rsi"
    assert len(svc.list_experiments()) == 1
    with pytest.raises(ValueError):
        svc.save_experiment(dict(exp))  # immutable: no overwrite
    assert "no champion promoted" in svc.report_text()
    svc.governance.record_paper("exp_x", exp["metrics_paper_replay"])
    promoted = svc.promote("exp_x", approver="alice", note="ok")
    assert promoted["status"] == "CHAMPION"
    assert svc.leaderboard()[0]["experiment_id"] == "exp_x"


def test_research_api_read_endpoints_are_wired():
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)  # no lifespan: these handlers are pure reads
    for path in (
        "/api/v1/research/overview",
        "/api/v1/research/hypotheses",
        "/api/v1/research/experiments",
        "/api/v1/research/champion",
        "/api/v1/research/leaderboard",
        "/api/v1/research/paper-monitor",
        "/api/v1/research/model-health",
        "/api/v1/research/reports",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} -> {resp.status_code}: {resp.text[:200]}"

    hypotheses = client.get("/api/v1/research/hypotheses").json()["hypotheses"]
    assert len(hypotheses) >= 10
    health = client.get("/api/v1/research/model-health").json()
    assert health["code_version"].startswith("phase3-research-lab")
    # Verified against a live-ish read: missing experiment ids surface as 404, not 500.
    assert client.get("/api/v1/research/experiments/exp_missing").status_code == 404


def test_analyst_fallback_is_deterministic():
    settings = SimpleNamespace(
        RESEARCH_LLM_ENABLED=False,
        RESEARCH_LLM_PROVIDER="none",
        RESEARCH_LLM_BASE_URL="http://localhost:11434",
        RESEARCH_LLM_MODEL="llama3.1",
        RESEARCH_LLM_TIMEOUT_SECONDS=1.0,
    )
    analyst = ResearchAnalyst(settings=settings)
    assert analyst.enabled() is False
    record = _eligible_experiment("exp_a")
    record["metrics_is"] = {"trades": 40, "expectancy_pct": 0.3, "profit_factor": 1.4}
    out = analyst(record)
    assert out["provider"] == "deterministic"
    assert "Out-of-sample" in out["summary"]
    direct = deterministic_analyst(record)
    assert direct["provider"] == "deterministic"
