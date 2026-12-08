"""Quantitative Market Regime Detection: HMM, GMM, Change Points, Kalman Filter & GARCH."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ALL_EIGHT_REGIMES = (
    "STRONG_BULLISH_TREND",
    "WEAK_BULLISH_TREND",
    "STRONG_BEARISH_TREND",
    "WEAK_BEARISH_TREND",
    "SIDEWAYS_MARKET",
    "HIGH_VOLATILITY_MARKET",
    "LOW_VOLATILITY_MARKET",
    "UNUSUAL_MARKET_CONDITIONS",
)

# Regime-specific historical reliability priors for model family weighting
REGIME_FAMILY_PRIORS: Dict[str, Dict[str, float]] = {
    "STRONG_BULLISH_TREND": {"tree": 1.10, "linear": 1.00, "sequence": 1.05},
    "WEAK_BULLISH_TREND": {"tree": 1.00, "linear": 0.95, "sequence": 1.00},
    "STRONG_BEARISH_TREND": {"tree": 1.10, "linear": 1.00, "sequence": 1.05},
    "WEAK_BEARISH_TREND": {"tree": 1.00, "linear": 0.95, "sequence": 1.00},
    "SIDEWAYS_MARKET": {"tree": 0.95, "linear": 0.90, "sequence": 0.85},
    "HIGH_VOLATILITY_MARKET": {"tree": 0.85, "linear": 0.80, "sequence": 0.75},
    "LOW_VOLATILITY_MARKET": {"tree": 1.00, "linear": 1.00, "sequence": 0.95},
    "UNUSUAL_MARKET_CONDITIONS": {"tree": 0.65, "linear": 0.60, "sequence": 0.55},
}


class QuantitativeRegimeDetector:
    """Combines HMM, GMM, Pelt Change-Point Detection, Kalman Filter & GARCH(1,1)."""

    @staticmethod
    def _kalman_trend_filter(prices: np.ndarray) -> Dict[str, float]:
        """1D constant-velocity Kalman Filter estimating smoothed price & daily slope."""
        if len(prices) < 5:
            return {"kalman_level": float(prices[-1]) if len(prices) else 0.0, "kalman_slope_pct": 0.0, "kalman_innovation_z": 0.0}

        x = np.array([prices[0], 0.0], dtype=float)
        P = np.eye(2) * 10.0
        F = np.array([[1.0, 1.0], [0.0, 1.0]])
        H = np.array([[1.0, 0.0]])
        Q = np.array([[0.05, 0.0], [0.0, 0.01]])
        R = np.array([[max(float(np.var(np.diff(prices[-20:]))) * 0.5, 1e-4)]])

        innovations: List[float] = []
        for z in prices[1:]:
            x_pred = F @ x
            P_pred = F @ P @ F.T + Q
            y = z - float((H @ x_pred)[0])
            S = float((H @ P_pred @ H.T + R)[0, 0])
            K = (P_pred @ H.T) / max(S, 1e-8)
            x = x_pred + K.flatten() * y
            P = (np.eye(2) - K @ H) @ P_pred
            innovations.append(y / max(np.sqrt(S), 1e-6))

        last_level = float(x[0])
        slope_pct = (float(x[1]) / max(last_level, 1e-6)) * 100.0
        innov_z = float(innovations[-1]) if innovations else 0.0
        return {
            "kalman_level": round(last_level, 2),
            "kalman_slope_pct": round(slope_pct, 4),
            "kalman_innovation_z": round(innov_z, 3),
        }

    @staticmethod
    def _garch_volatility_forecast(returns_pct: np.ndarray) -> Dict[str, float]:
        """Fit GARCH(1,1) on daily % returns to forecast 1d & 5d annualized volatility."""
        realized_ann = float(np.std(returns_pct[-20:], ddof=1) * np.sqrt(252)) if len(returns_pct) >= 10 else 0.0
        if len(returns_pct) < 60 or float(np.std(returns_pct)) < 1e-6:
            return {
                "garch_1d_ann_vol_pct": round(realized_ann, 2),
                "garch_5d_ann_vol_pct": round(realized_ann, 2),
                "garch_converged": False,
            }
        try:
            am = arch_model(returns_pct, vol="Garch", p=1, q=1, mean="Zero", rescale=False)
            res = am.fit(disp="off", show_warning=False)
            fcast = res.forecast(horizon=5, reindex=False)
            var_vals = fcast.variance.iloc[-1].to_numpy(dtype=float)
            vol_1d = float(np.sqrt(max(var_vals[0], 0.0)) * np.sqrt(252))
            vol_5d = float(np.sqrt(max(float(np.mean(var_vals)), 0.0)) * np.sqrt(252))
            return {
                "garch_1d_ann_vol_pct": round(vol_1d, 2),
                "garch_5d_ann_vol_pct": round(vol_5d, 2),
                "garch_converged": True,
            }
        except Exception:
            return {
                "garch_1d_ann_vol_pct": round(realized_ann, 2),
                "garch_5d_ann_vol_pct": round(realized_ann, 2),
                "garch_converged": False,
            }

    @staticmethod
    def _fit_gaussian_hmm_em(obs: np.ndarray, n_states: int = 3, n_iter: int = 25) -> np.ndarray:
        """Pure NumPy/SciPy diagonal Gaussian Hidden Markov Model (Baum-Welch EM + Viterbi)."""
        T, D = obs.shape
        # Initialize state means & variances from quantiles of first feature (returns)
        q_edges = np.quantile(obs[:, 0], np.linspace(0, 1, n_states + 1))
        means = np.zeros((n_states, D))
        vars_ = np.ones((n_states, D))
        for s in range(n_states):
            mask = (obs[:, 0] >= q_edges[s]) & (obs[:, 0] <= q_edges[s + 1] + 1e-9)
            subset = obs[mask] if np.any(mask) else obs
            means[s] = subset.mean(axis=0)
            vars_[s] = np.maximum(subset.var(axis=0), 1e-3)

        trans = np.full((n_states, n_states), 0.1 / max(n_states - 1, 1))
        np.fill_diagonal(trans, 0.9)
        pi = np.full(n_states, 1.0 / n_states)

        def _emission_probs(x: np.ndarray) -> np.ndarray:
            # Gaussian log-likelihoods shifted for numerical stability
            log_p = np.zeros((len(x), n_states))
            for s in range(n_states):
                diff = x - means[s]
                log_p[:, s] = -0.5 * np.sum(np.log(2.0 * np.pi * vars_[s]) + (diff**2) / vars_[s], axis=1)
            log_p -= np.max(log_p, axis=1, keepdims=True)
            return np.exp(log_p) + 1e-12

        for _ in range(n_iter):
            B = _emission_probs(obs)
            # Forward-Backward with scaling
            alpha = np.zeros((T, n_states))
            scale = np.zeros(T)
            alpha[0] = pi * B[0]
            scale[0] = max(alpha[0].sum(), 1e-12)
            alpha[0] /= scale[0]
            for t in range(1, T):
                alpha[t] = (alpha[t - 1] @ trans) * B[t]
                scale[t] = max(alpha[t].sum(), 1e-12)
                alpha[t] /= scale[t]

            beta = np.ones((T, n_states))
            for t in range(T - 2, -1, -1):
                beta[t] = trans @ (B[t + 1] * beta[t + 1])
                beta[t] /= max(scale[t + 1], 1e-12)

            gamma = alpha * beta
            gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-12)

            # M-step
            pi = gamma[0]
            for s in range(n_states):
                w = gamma[:, s][:, None]
                w_sum = max(float(w.sum()), 1e-6)
                means[s] = (w * obs).sum(axis=0) / w_sum
                vars_[s] = np.maximum(((w * ((obs - means[s]) ** 2)).sum(axis=0)) / w_sum, 1e-3)

            xi_sum = np.zeros((n_states, n_states))
            for t in range(T - 1):
                xi = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * trans
                xi_sum += xi / max(xi.sum(), 1e-12)
            trans = xi_sum / np.maximum(xi_sum.sum(axis=1, keepdims=True), 1e-12)

        # Viterbi decoding
        B = _emission_probs(obs)
        log_B = np.log(B)
        log_trans = np.log(np.maximum(trans, 1e-12))
        dp = np.zeros((T, n_states))
        back = np.zeros((T, n_states), dtype=int)
        dp[0] = np.log(np.maximum(pi, 1e-12)) + log_B[0]
        for t in range(1, T):
            for s in range(n_states):
                scores = dp[t - 1] + log_trans[:, s]
                back[t, s] = int(np.argmax(scores))
                dp[t, s] = scores[back[t, s]] + log_B[t, s]

        states = np.zeros(T, dtype=int)
        states[-1] = int(np.argmax(dp[-1]))
        for t in range(T - 2, -1, -1):
            states[t] = back[t + 1, states[t + 1]]
        return states

    @classmethod
    def _hmm_and_gmm_states(cls, features: np.ndarray) -> Dict[str, Any]:
        """Fit 3-state GaussianHMM and 4-component GMM on return/volatility/slope features."""
        if len(features) < 40:
            return {"hmm_state": 0, "hmm_regime_label": "UNKNOWN", "gmm_cluster": 0, "gmm_confidence": 0.0}

        scaled = StandardScaler().fit_transform(features)
        hmm_state = 0
        hmm_label = "RANGE"
        try:
            states = cls._fit_gaussian_hmm_em(scaled, n_states=3, n_iter=25)
            hmm_state = int(states[-1])
            state_means = [float(features[states == s, 0].mean()) if np.any(states == s) else 0.0 for s in range(3)]
            ranked = np.argsort(state_means)
            if hmm_state == int(ranked[2]):
                hmm_label = "HMM_BULLISH_STATE"
            elif hmm_state == int(ranked[0]):
                hmm_label = "HMM_BEARISH_STATE"
            else:
                hmm_label = "HMM_NEUTRAL_VOL_STATE"
        except Exception:
            pass

        gmm_cluster = 0
        gmm_conf = 0.0
        try:
            gmm = GaussianMixture(n_components=min(4, max(2, len(scaled) // 25)), random_state=42)
            gmm.fit(scaled)
            probs = gmm.predict_proba(scaled[-1:])[0]
            gmm_cluster = int(np.argmax(probs))
            gmm_conf = round(float(np.max(probs)), 4)
        except Exception:
            pass

        return {
            "hmm_state": hmm_state,
            "hmm_regime_label": hmm_label,
            "gmm_cluster": gmm_cluster,
            "gmm_confidence": gmm_conf,
        }

    @staticmethod
    def _change_point_detection(returns_pct: np.ndarray) -> Dict[str, Any]:
        """Detect structural mean/variance breakpoints via CUSUM + Binary Segmentation."""
        if len(returns_pct) < 35:
            return {"recent_changepoint_bars_ago": None, "changepoint_count": 0}
        try:
            signal = returns_pct[-120:]
            n = len(signal)
            # Squared-return volatility energy series to detect regime shifts
            energy = (signal - np.mean(signal)) ** 2
            min_seg = 12
            bkps: List[int] = []

            def _split(start: int, end: int) -> None:
                if end - start < 2 * min_seg:
                    return
                seg = energy[start:end]
                total_sse = float(np.sum((seg - np.mean(seg)) ** 2))
                best_gain = 0.0
                best_idx = -1
                for k in range(min_seg, len(seg) - min_seg):
                    left = seg[:k]
                    right = seg[k:]
                    sse = float(np.sum((left - np.mean(left)) ** 2) + np.sum((right - np.mean(right)) ** 2))
                    gain = total_sse - sse
                    if gain > best_gain:
                        best_gain = gain
                        best_idx = start + k
                threshold = 1.8 * float(np.var(energy)) * np.log(n)
                if best_idx > 0 and best_gain > threshold:
                    bkps.append(best_idx)
                    _split(start, best_idx)
                    _split(best_idx, end)

            _split(0, n)
            bkps.sort()
            bars_ago = (n - bkps[-1]) if bkps else None
            return {
                "recent_changepoint_bars_ago": int(bars_ago) if bars_ago is not None else None,
                "changepoint_count": len(bkps),
            }
        except Exception:
            return {"recent_changepoint_bars_ago": None, "changepoint_count": 0}

    def detect(self, enriched_df: pd.DataFrame) -> Dict[str, Any]:
        """Classify current market into one of the 8 institutional regimes with full diagnostics."""
        if enriched_df is None or len(enriched_df) < 25:
            return {
                "regime": "UNUSUAL_MARKET_CONDITIONS",
                "regime_score": 50.0,
                "volatility_annualized_pct": 0.0,
                "garch_forecast": {},
                "kalman": {},
                "hmm_gmm": {},
                "changepoints": {},
                "notes": ["Insufficient history (<25 bars) for quantitative regime modeling."],
            }

        close = enriched_df["close"].to_numpy(dtype=float)
        ret_pct = pd.Series(close).pct_change().dropna().to_numpy(dtype=float) * 100.0
        vol_20 = pd.Series(ret_pct).rolling(20, min_periods=5).std(ddof=1).fillna(0.0).to_numpy() * np.sqrt(252)
        ret_5 = pd.Series(close).pct_change(5).fillna(0.0).to_numpy()[1:] * 100.0

        feat_mat = np.column_stack([ret_pct, vol_20, ret_5])
        feat_mat = np.nan_to_num(feat_mat, nan=0.0, posinf=0.0, neginf=0.0)

        kalman = self._kalman_trend_filter(close)
        garch = self._garch_volatility_forecast(ret_pct)
        hmm_gmm = self._hmm_and_gmm_states(feat_mat)
        cps = self._change_point_detection(ret_pct)

        latest = enriched_df.iloc[-1]
        adx = float(latest.get("adx_14", 18.0))
        ema_21 = float(latest.get("ema_21", close[-1]))
        ema_50 = float(latest.get("ema_50", close[-1]))
        last_close = float(close[-1])
        realized_vol = float(vol_20[-1]) if len(vol_20) else 0.0
        garch_vol = float(garch["garch_1d_ann_vol_pct"])

        recent_cp = cps["recent_changepoint_bars_ago"]
        innov_z = abs(float(kalman["kalman_innovation_z"]))
        slope = float(kalman["kalman_slope_pct"])

        notes: List[str] = []
        if (recent_cp is not None and recent_cp <= 3) or innov_z >= 3.2:
            regime = "UNUSUAL_MARKET_CONDITIONS"
            regime_score = 30.0
            notes.append(f"Structural break / Kalman shock detected (CP bars ago={recent_cp}, |z|={innov_z:.2f}).")
        elif garch_vol >= 26.0 or realized_vol >= 26.0:
            regime = "HIGH_VOLATILITY_MARKET"
            regime_score = 32.0
            notes.append(f"Elevated volatility regime (GARCH={garch_vol:.1f}%, Realized={realized_vol:.1f}%).")
        elif adx >= 25.0 and last_close > ema_21 > ema_50 and slope > 0:
            regime = "STRONG_BULLISH_TREND"
            regime_score = 84.0
            notes.append("Strong bullish trend confirmed by ADX>=25, EMA21>EMA50, and positive Kalman slope.")
        elif last_close > ema_50 and (slope > 0 or adx >= 16.0):
            regime = "WEAK_BULLISH_TREND"
            regime_score = 64.0
            notes.append("Moderate bullish drift above EMA50 with mild trend strength.")
        elif adx >= 25.0 and last_close < ema_21 < ema_50 and slope < 0:
            regime = "STRONG_BEARISH_TREND"
            regime_score = 18.0
            notes.append("Strong bearish trend confirmed by ADX>=25, EMA21<EMA50, and negative Kalman slope.")
        elif last_close < ema_50 and (slope < 0 or adx >= 16.0):
            regime = "WEAK_BEARISH_TREND"
            regime_score = 36.0
            notes.append("Moderate bearish drift below EMA50.")
        elif garch_vol <= 11.0 and adx < 18.0:
            regime = "LOW_VOLATILITY_MARKET"
            regime_score = 55.0
            notes.append(f"Compressed low-volatility regime (GARCH={garch_vol:.1f}%, ADX={adx:.1f}).")
        else:
            regime = "SIDEWAYS_MARKET"
            regime_score = 50.0
            notes.append("Range-bound sideways conditions without directional ADX expansion.")

        return {
            "regime": regime,
            "regime_score": round(regime_score, 2),
            "volatility_annualized_pct": round(realized_vol, 2),
            "garch_forecast": garch,
            "kalman": kalman,
            "hmm_gmm": hmm_gmm,
            "changepoints": cps,
            "priors": REGIME_FAMILY_PRIORS.get(regime, {"tree": 1.0, "linear": 1.0, "sequence": 1.0}),
            "notes": notes,
        }

    @staticmethod
    def classify_causal_regime_series(df: pd.DataFrame) -> pd.Series:
        """Strictly causal bar-by-bar 8-regime classification (includes UNUSUAL_MARKET_CONDITIONS)."""
        if df is None or df.empty:
            return pd.Series(dtype=object)
        close = pd.to_numeric(df["close"], errors="coerce").ffill().fillna(0.0)
        ret = close.pct_change().fillna(0.0)
        mean_20 = ret.rolling(20, min_periods=5).mean().shift(1).fillna(0.0)
        std_20 = ret.rolling(20, min_periods=5).std(ddof=1).shift(1).replace(0.0, np.nan)
        shock_z = ((ret - mean_20) / std_20).abs().fillna(0.0)
        recent_shock = shock_z.rolling(3, min_periods=1).max() >= 3.2

        realized_vol = (ret.rolling(20, min_periods=5).std(ddof=1) * np.sqrt(252) * 100.0).fillna(15.0)
        adx = pd.to_numeric(df.get("adx_14", pd.Series(18.0, index=df.index)), errors="coerce").fillna(18.0)
        ema_21 = pd.to_numeric(df.get("ema_21", close), errors="coerce").fillna(close)
        ema_50 = pd.to_numeric(df.get("ema_50", close), errors="coerce").fillna(close)
        ema_slope = ema_21.diff(3).fillna(0.0)

        out = pd.Series("SIDEWAYS_MARKET", index=df.index, dtype=object)
        # Apply lowest precedence -> highest precedence
        out = np.where((realized_vol <= 11.0) & (adx < 18.0), "LOW_VOLATILITY_MARKET", out)
        out = np.where((close < ema_50) & ((ema_slope < 0) | (adx >= 16.0)), "WEAK_BEARISH_TREND", out)
        out = np.where((adx >= 25.0) & (close < ema_21) & (ema_21 < ema_50) & (ema_slope < 0), "STRONG_BEARISH_TREND", out)
        out = np.where((close > ema_50) & ((ema_slope > 0) | (adx >= 16.0)), "WEAK_BULLISH_TREND", out)
        out = np.where((adx >= 25.0) & (close > ema_21) & (ema_21 > ema_50) & (ema_slope > 0), "STRONG_BULLISH_TREND", out)
        out = np.where(realized_vol >= 26.0, "HIGH_VOLATILITY_MARKET", out)
        out = np.where(recent_shock | (pd.RangeIndex(len(df)) < 25), "UNUSUAL_MARKET_CONDITIONS", out)
        return pd.Series(out, index=df.index, dtype=object)
