# trading-agent/src/analysis/regime_detector.py
"""
Market Regime Detector — HMM + Rule-Based 4-State System

4 Regimes:
  BULL_TREND   — ADX>25, price above EMA50, positive momentum
  BEAR_TREND   — ADX>25, price below EMA50, negative momentum
  RANGING_LOW  — ADX<18, low volatility, RSI 40-60
  RANGING_HIGH — ADX<18, high ATR ratio, wide BB

Integration:
  run_pipeline_v3.py  → gate signals through regime
  backtest_engine.py  → regime-conditional sizing
  risk_manager.py     → regime-aware stop multipliers
  app.py              → regime badge on every signal card

Usage:
    from src.analysis.regime_detector import RegimeDetector
    rd = RegimeDetector()
    result = rd.detect(features_series)
    signal, conf = result.gate_signal("BUY", 0.65)
"""
from __future__ import annotations
import json
import pickle
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from loguru import logger

ROOT      = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
HMM_PATH  = MODEL_DIR / "regime_hmm.pkl"
STATS_PATH = ROOT / "data" / "regime_stats.json"


# ── Regime enum ───────────────────────────────────────────────────────────────

class Regime(str, Enum):
    BULL_TREND   = "BULL_TREND"
    BEAR_TREND   = "BEAR_TREND"
    RANGING_LOW  = "RANGING_LOW"
    RANGING_HIGH = "RANGING_HIGH"


REGIME_PARAMS = {
    Regime.BULL_TREND: {
        "signal_multiplier": 1.0,
        "sl_multiplier":     1.0,
        "size_multiplier":   1.0,
        "allowed_signals":   ["BUY", "STRONG BUY"],
        "strategy":          "TREND_FOLLOWING",
        "description":       "Strong uptrend on daily candles.",
    },
    Regime.BEAR_TREND: {
        "signal_multiplier": 0.7,
        "sl_multiplier":     1.0,
        "size_multiplier":   0.7,
        "allowed_signals":   ["SELL", "STRONG SELL"],
        "strategy":          "TREND_FOLLOWING",
        "description":       "Strong downtrend on daily candles. Avoid fresh buying.",
    },
    Regime.RANGING_LOW: {
        "signal_multiplier": 0.85,
        "sl_multiplier":     0.8,
        "size_multiplier":   0.9,
        "allowed_signals":   ["BUY", "SELL", "STRONG BUY", "STRONG SELL"],
        "strategy":          "MEAN_REVERSION",
        "description":       "No strong trend, and volatility is not high.",
    },
    Regime.RANGING_HIGH: {
        "signal_multiplier": 0.6,
        "sl_multiplier":     1.5,
        "size_multiplier":   0.5,
        "allowed_signals":   [],
        "strategy":          "WAIT",
        "description":       "High volatility without a clear trend. Prefer waiting.",
    },
}

REGIME_FEATURE_COLS = [
    "adx", "di_diff", "atr_ratio", "atr_pct",
    "rsi_14", "bb_pct_b", "bb_width",
    "ema9_pct", "ema50_pct",
    "macd_hist", "macd_hist_chg",
    "vol_ratio", "obv_slope",
]


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class RegimeResult:
    regime:             Regime
    confidence:         float
    signal_multiplier:  float
    sl_multiplier:      float
    size_multiplier:    float
    allowed_signals:    list
    strategy:           str
    description:        str
    adx:                float = 0.0
    atr_ratio:          float = 0.0
    rsi:                float = 50.0
    ema_slope:          float = 0.0
    supporting_factors: list  = field(default_factory=list)
    conflicting_factors:list  = field(default_factory=list)

    @property
    def is_trending(self) -> bool:
        return self.regime in (Regime.BULL_TREND, Regime.BEAR_TREND)

    @property
    def is_ranging(self) -> bool:
        return self.regime in (Regime.RANGING_LOW, Regime.RANGING_HIGH)

    def gate_signal(self, signal: str, confidence: float) -> tuple[str, float]:
        adj_conf = confidence * self.signal_multiplier
        if self.regime == Regime.BEAR_TREND and "BUY" in signal:
            return "HOLD", round(adj_conf * 0.5, 3)
        if self.regime == Regime.RANGING_HIGH and adj_conf < 0.60:
            return "HOLD", round(adj_conf, 3)
        return signal, round(adj_conf, 3)


# ── Rule-based detector ───────────────────────────────────────────────────────

class RuleBasedRegimeDetector:
    """No training needed. Works immediately from FeatureEngine output."""

    def detect(self, features: pd.Series) -> RegimeResult:
        def _f(key, default=0.0):
            v = features.get(key, default)
            try:
                v = float(v)
                return default if (v is None or np.isnan(v) or np.isinf(v)) else v
            except (TypeError, ValueError):
                return default

        adx       = _f("adx",          20)
        di_diff   = _f("di_diff",        0)
        atr_ratio = _f("atr_ratio",    1.0)
        rsi       = _f("rsi_14",       50)
        bb_width  = _f("bb_width",    0.04)
        ema9_pct  = _f("ema9_pct",      0)
        ema50_pct = _f("ema50_pct",     0)
        macd_h    = _f("macd_hist",     0)
        macd_chg  = _f("macd_hist_chg", 0)
        vol_ratio = _f("vol_ratio",   1.0)

        notes: list[tuple[str, str]] = []        # (what was seen, what it points to)
        note = lambda side, text: notes.append((side, text))
        direction = 0          # which way: DI, moving averages, MACD
        vol_score = 0

        # ── Trend strength (ADX has no direction) ─────────────────────────────
        if adx > 30:
            strength = 3; note("strong", f"ADX {adx:.0f}: strong trend")
        elif adx > 25:
            strength = 2; note("strong", f"ADX {adx:.0f}: moderate trend")
        elif adx > 20:
            strength = 1
        else:
            strength = -1; note("flat", f"ADX {adx:.0f}: weak or no trend")

        if di_diff > 5:
            direction += 2; note("up", f"+DI leads ({di_diff:+.0f})")
        elif di_diff < -5:
            direction -= 2; note("down", f"-DI leads ({di_diff:+.0f})")

        if ema9_pct > 0 and ema50_pct > 0:
            direction += 2; note("up", "Close is above the 9 and 50-day averages")
        elif ema9_pct < 0 and ema50_pct < 0:
            direction -= 2; note("down", "Close is below the 9 and 50-day averages")
        else:
            note("flat", "Close is between the 9 and 50-day averages")

        if macd_h > 0 and macd_chg > 0:
            direction += 1; note("up", "MACD momentum rising")
        elif macd_h < 0 and macd_chg < 0:
            direction -= 1; note("down", "MACD momentum falling")
        else:
            note("flat", "MACD does not confirm a direction")

        # Strength is added on the side the direction points to, so a fall counts like a rise
        trend_score = direction + (strength if direction > 0 else -strength if direction < 0 else 0)

        # ── Volatility signals ────────────────────────────────────────────────
        if atr_ratio > 2.5:
            vol_score += 3; note("vol", f"ATR {atr_ratio:.1f}× its average: extreme volatility")
        elif atr_ratio > 1.8:
            vol_score += 2; note("vol", f"ATR {atr_ratio:.1f}× its average: high volatility")
        elif atr_ratio > 1.3:
            vol_score += 1
        elif atr_ratio < 0.7:
            vol_score -= 1; note("flat", f"ATR {atr_ratio:.1f}× its average: unusually quiet")

        if bb_width > 0.08:
            vol_score += 1; note("vol", f"Bollinger width {bb_width:.3f}: wide")
        elif bb_width < 0.02:
            vol_score -= 1; note("flat", f"Bollinger width {bb_width:.3f}: narrow")

        if vol_ratio > 2.0:
            vol_score += 1; note("vol", f"Volume {vol_ratio:.1f}× its average")

        # ── Classification ────────────────────────────────────────────────────
        if adx > 20 and trend_score >= 3:
            regime   = Regime.BULL_TREND
            raw_conf = min(0.95, 0.55 + (trend_score - 3) * 0.08 + (adx - 25) * 0.005)
            agrees = {"up", "strong"}
        elif adx > 20 and trend_score <= -3:
            regime   = Regime.BEAR_TREND
            raw_conf = min(0.95, 0.55 + (abs(trend_score) - 3) * 0.08 + (adx - 25) * 0.005)
            agrees = {"down", "strong"}
        elif vol_score >= 2:
            regime   = Regime.RANGING_HIGH
            raw_conf = min(0.90, 0.55 + (vol_score - 2) * 0.1)
            agrees = {"flat", "vol"}
        else:
            regime   = Regime.RANGING_LOW
            raw_conf = min(0.85, 0.55 + max(0, 20 - adx) * 0.01)
            agrees = {"flat"}

        sup = [text for side, text in notes if side in agrees]
        con = [text for side, text in notes if side not in agrees]

        # RSI refinements
        if regime == Regime.BULL_TREND and rsi < 35:
            con.append(f"RSI {rsi:.0f} oversold in bull — pullback only")
            raw_conf *= 0.9
        if regime == Regime.BEAR_TREND and rsi > 65:
            con.append(f"RSI {rsi:.0f} overbought in bear — bounce risk")
            raw_conf *= 0.9
        if regime == Regime.RANGING_LOW and (rsi < 30 or rsi > 70):
            sup.append(f"RSI {rsi:.0f} is at an extreme for a sideways market")
            raw_conf = min(raw_conf * 1.1, 0.90)

        p = REGIME_PARAMS[regime]
        description = p["description"]
        if regime in (Regime.RANGING_LOW, Regime.RANGING_HIGH) and adx > 25:
            description = ("Price is moving strongly but the direction signals disagree. "
                           "Do not treat this as a sideways market.")
        return RegimeResult(
            regime=regime, confidence=round(raw_conf, 3),
            signal_multiplier=p["signal_multiplier"],
            sl_multiplier=p["sl_multiplier"],
            size_multiplier=p["size_multiplier"],
            allowed_signals=p["allowed_signals"],
            strategy=p["strategy"],
            description=description,
            adx=adx, atr_ratio=atr_ratio, rsi=rsi, ema_slope=ema9_pct,
            supporting_factors=sup, conflicting_factors=con,
        )


# ── HMM detector ──────────────────────────────────────────────────────────────

class HMMRegimeDetector:
    def __init__(self, n_states: int = 4):
        self.n_states  = n_states
        self._model    = None
        self._scaler   = None
        self._trained  = False
        self._rule     = RuleBasedRegimeDetector()
        self._load()

    def _load(self):
        if HMM_PATH.exists():
            try:
                with open(HMM_PATH, "rb") as f:
                    saved = pickle.load(f)
                self._model   = saved.get("model")
                self._scaler  = saved.get("scaler")
                self._trained = True
                logger.info("HMM regime model loaded")
            except Exception as e:
                logger.warning(f"HMM load failed: {e}")

    def train(self, df_features: pd.DataFrame, symbol: str = "MULTI") -> dict:
        try:
            from hmmlearn import hmm
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            return {"trained": False, "reason": "pip install hmmlearn"}

        avail = [c for c in REGIME_FEATURE_COLS if c in df_features.columns]
        if len(avail) < 4:
            return {"trained": False, "reason": f"Only {len(avail)} features"}

        X = df_features[avail].replace([np.inf, -np.inf], np.nan).fillna(0).values
        if len(X) < 100:
            return {"trained": False, "reason": "Need 100+ bars"}

        try:
            scaler   = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            model    = hmm.GaussianHMM(
                n_components=self.n_states, covariance_type="diag",
                n_iter=200, random_state=42, verbose=False,
            )
            model.fit(X_scaled)
            self._model = model; self._scaler = scaler; self._trained = True
            with open(HMM_PATH, "wb") as f:
                pickle.dump({"model": model, "scaler": scaler}, f)
            logger.info(f"HMM trained: {len(X)} bars, {symbol}")
            return {"trained": True, "n_bars": len(X), "n_states": self.n_states}
        except Exception as e:
            return {"trained": False, "reason": str(e)}

    def detect(self, features: pd.Series) -> RegimeResult:
        # The HMM is not used here: its states are unlabelled, so how sure it is of one of
        # them says nothing about whether the rule's label is right.
        return self._rule.detect(features)


# ── Public API ────────────────────────────────────────────────────────────────

class RegimeDetector:
    """
    Drop-in replacement for src/models/regime_detector.py.
    HMM when trained, rule-based always available as fallback.
    """

    def __init__(self):
        self._det     = HMMRegimeDetector()
        self._history: list[RegimeResult] = []
        self._stats   = self._load_stats()

    def detect(self, features: pd.Series) -> RegimeResult:
        result = self._det.detect(features)
        self._history.append(result)
        if len(self._history) > 500:
            self._history = self._history[-500:]
        self._update_stats(result)
        return result

    def gate_signal(self, signal: str, confidence: float, features: pd.Series):
        """Returns (adj_signal, adj_confidence, RegimeResult)."""
        result = self.detect(features)
        adj_s, adj_c = result.gate_signal(signal, confidence)
        return adj_s, adj_c, result

    def get_regime_series(self, df: pd.DataFrame) -> pd.Series:
        results = []
        for i in range(len(df)):
            try:
                r = self._det._rule.detect(df.iloc[i])
                results.append(r.regime.value)
            except Exception:
                results.append(Regime.RANGING_LOW.value)
        return pd.Series(results, index=df.index, name="regime")

    def train(self, df_features: pd.DataFrame, symbol: str = "MULTI") -> dict:
        return self._det.train(df_features, symbol)

    def get_current_regime(self) -> Optional[RegimeResult]:
        return self._history[-1] if self._history else None

    def get_regime_distribution(self, n_bars: int = 50) -> dict:
        recent = self._history[-n_bars:]
        if not recent:
            return {}
        dist: dict[str, int] = {}
        for r in recent:
            dist[r.regime.value] = dist.get(r.regime.value, 0) + 1
        total = len(recent)
        return {k: round(v / total * 100, 1) for k, v in dist.items()}

    def get_stats(self) -> dict:
        return self._stats

    def _update_stats(self, result: RegimeResult):
        k = result.regime.value
        self._stats["counts"][k] = self._stats["counts"].get(k, 0) + 1
        self._stats["total"]         += 1
        self._stats["last_regime"]    = k
        self._stats["last_confidence"]= result.confidence
        if self._stats["total"] % 50 == 0:
            self._save_stats()

    def _load_stats(self) -> dict:
        try:
            if STATS_PATH.exists():
                return json.loads(STATS_PATH.read_text())
        except Exception:
            pass
        return {"counts": {}, "total": 0, "last_regime": None, "last_confidence": 0}

    def _save_stats(self):
        try:
            STATS_PATH.parent.mkdir(exist_ok=True)
            STATS_PATH.write_text(json.dumps(self._stats, indent=2))
        except Exception:
            pass
