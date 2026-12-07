"""Configurable Strategy Acceptance Rules preventing unvalidated strategies from ranking high."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.engines.backtesting.engine import SimulatedTrade


@dataclass
class StrategyAcceptanceThresholds:
    """Configurable statistical edge & robustness acceptance thresholds."""

    min_net_expectancy_pct: float = 0.05
    min_oos_return_pct: float = 0.0
    max_drawdown_pct: float = 18.0
    min_regime_stability_ratio: float = 0.40  # >=40% of tested regimes with non-negative expectancy
    min_independent_trades: int = 12
    max_top2_trade_profit_share: float = 0.55  # Outlier dependency cap (<55% profit from top 2 trades)
    require_paper_confirmation: bool = False  # Enforces live paper alignment when enabled


@dataclass
class StrategyAcceptanceReport:
    strategy_name: str
    accepted: bool
    validation_status: str  # VALIDATED | REJECTED_UNVALIDATED
    failed_rules: List[str] = field(default_factory=list)
    passed_rules: List[str] = field(default_factory=list)
    paper_alignment_status: str = "NO_PAPER_TRADES_YET"
    composite_validation_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "accepted": self.accepted,
            "validation_status": self.validation_status,
            "failed_rules": self.failed_rules,
            "passed_rules": self.passed_rules,
            "paper_alignment_status": self.paper_alignment_status,
            "composite_validation_score": self.composite_validation_score,
        }


class StrategyAcceptanceEvaluator:
    """Evaluates whether a strategy proves measurable net statistical edge across all acceptance rules."""

    @staticmethod
    def evaluate(
        strategy_name: str,
        trades: List[SimulatedTrade],
        net_expectancy_pct: float,
        oos_return_pct: float,
        max_drawdown_pct: float,
        regime_performance: List[Dict[str, Any]],
        profit_factor: float,
        sortino_ratio: float,
        calmar_ratio: float,
        paper_stats: Optional[Dict[str, Any]] = None,
        thresholds: Optional[StrategyAcceptanceThresholds] = None,
    ) -> StrategyAcceptanceReport:
        cfg = thresholds or StrategyAcceptanceThresholds()
        passed: List[str] = []
        failed: List[str] = []

        # 1. Net expectancy > min_net_expectancy_pct after ALL costs
        if net_expectancy_pct >= cfg.min_net_expectancy_pct:
            passed.append(f"Positive net expectancy (+{net_expectancy_pct:.2f}% >= {cfg.min_net_expectancy_pct:.2f}%)")
        else:
            failed.append(f"Net expectancy {net_expectancy_pct:.2f}% < {cfg.min_net_expectancy_pct:.2f}% minimum")

        # 2. Out-of-sample performance positive
        if oos_return_pct > cfg.min_oos_return_pct:
            passed.append(f"Positive OOS return (+{oos_return_pct:.2f}%)")
        else:
            failed.append(f"Out-of-sample return ({oos_return_pct:.2f}%) did not clear +{cfg.min_oos_return_pct:.2f}%")

        # 3. Acceptable drawdown
        if max_drawdown_pct <= cfg.max_drawdown_pct:
            passed.append(f"Max drawdown {max_drawdown_pct:.2f}% <= {cfg.max_drawdown_pct:.2f}% cap")
        else:
            failed.append(f"Max drawdown {max_drawdown_pct:.2f}% exceeds {cfg.max_drawdown_pct:.2f}% limit")

        # 4. Regime stability
        active_regimes = [r for r in regime_performance if r.get("trades", 0) > 0]
        if active_regimes:
            pos_regimes = sum(1 for r in active_regimes if r.get("avg_return_pct", 0.0) >= 0.0)
            reg_ratio = pos_regimes / len(active_regimes)
        else:
            reg_ratio = 0.0
        if reg_ratio >= cfg.min_regime_stability_ratio:
            passed.append(f"Regime stability {reg_ratio:.0%} ({len(active_regimes)} regimes tested)")
        else:
            failed.append(f"Regime stability {reg_ratio:.0%} < {cfg.min_regime_stability_ratio:.0%} required")

        # 5. Sufficient independent trades
        indep_trades = len(trades)
        if indep_trades >= cfg.min_independent_trades:
            passed.append(f"Independent sample size {indep_trades} >= {cfg.min_independent_trades}")
        else:
            failed.append(f"Insufficient independent trades ({indep_trades} < {cfg.min_independent_trades})")

        # 6. Non-dependence on outlier trades (top 2 trades profit concentration)
        total_net_pnl = sum(t.pnl for t in trades)
        sorted_wins = sorted([t.pnl for t in trades if t.pnl > 0], reverse=True)
        top2_pnl = sum(sorted_wins[:2])
        outlier_ok = True
        if total_net_pnl <= 0:
            outlier_ok = False
            failed.append("Net profit <= ₹0 after costs; outlier check failed")
        elif len(trades) >= 4:
            share = top2_pnl / max(total_net_pnl, 1e-6)
            if share > cfg.max_top2_trade_profit_share:
                outlier_ok = False
                failed.append(
                    f"Over-dependent on top 2 trades ({share:.0%} of net profit > {cfg.max_top2_trade_profit_share:.0%} cap)"
                )
        if outlier_ok:
            passed.append("Profit distribution is not dominated by 1–2 outlier trades")

        # 7. Paper trading confirmation check
        paper_status = "NO_PAPER_TRADES_YET"
        if paper_stats and int(paper_stats.get("total_trades", 0)) > 0:
            paper_exp = float(paper_stats.get("expectancy_pct", 0.0))
            if paper_exp >= 0:
                paper_status = "PAPER_CONFIRMED"
                passed.append(f"Live paper ledger supports backtest (expectancy +{paper_exp:.2f}%)")
            else:
                paper_status = "PAPER_DIVERGENT"
                if cfg.require_paper_confirmation:
                    failed.append(f"Live paper expectancy ({paper_exp:.2f}%) contradicts backtest")
        elif cfg.require_paper_confirmation:
            failed.append("Paper-trading confirmation required but 0 closed paper trades recorded")

        accepted = len(failed) == 0
        # Composite risk-adjusted validation score (never ranked by win rate alone!)
        score = (
            max(-25.0, min(30.0, net_expectancy_pct * 15.0))
            + max(-15.0, min(20.0, (profit_factor - 1.0) * 15.0))
            + max(-10.0, min(15.0, sortino_ratio * 5.0))
            + max(-10.0, min(15.0, calmar_ratio * 4.0))
            + reg_ratio * 15.0
            + (10.0 if accepted else -15.0)
        )

        return StrategyAcceptanceReport(
            strategy_name=strategy_name,
            accepted=accepted,
            validation_status="VALIDATED" if accepted else "REJECTED_UNVALIDATED",
            failed_rules=failed,
            passed_rules=passed,
            paper_alignment_status=paper_status,
            composite_validation_score=round(max(0.0, min(100.0, score)), 2),
        )
