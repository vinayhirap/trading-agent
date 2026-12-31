"""
Realtime advisor service.

Builds 1-minute rolling candles from cached intraday history plus local ticks,
computes live indicators, applies session-aware intraday logic, and upgrades
index signals into CALL/PUT ideas through the F&O engine when possible.

KEY FIX: Now loads trained ensemble_{index/equity/futures/crypto}.pkl models
and uses them for predictions instead of pure rule-based scoring.
Rule-based scoring is kept as fallback when models are unavailable.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd
from loguru import logger

from config.settings import settings
from src.alerts.telegram_sender import make_telegram_sender_from_settings
# intraday_engine removed — graceful stub
def market_open_for(symbol: str) -> bool:
    """Whether the symbol's market is trading now; signals on stale closes are not predictions."""
    from src.data.models import ALL_SYMBOLS, AssetClass, Exchange
    from src.utils.market_hours import market_hours
    info = ALL_SYMBOLS.get(symbol.upper())
    if info and info.asset_class == AssetClass.CRYPTO:
        return True
    if info and info.exchange == Exchange.MCX:
        return market_hours.is_mcx_tradeable()
    return market_hours.is_nse_tradeable()


class _IntradayStub:
    """Session timing only. It does not adjust confidence."""

    def enhance_signal(self, symbol, bias, confidence, **kwargs):
        from types import SimpleNamespace
        from src.utils.market_hours import market_hours
        is_open = market_hours.is_tradeable()
        return SimpleNamespace(
            adjusted_confidence=confidence,
            entry_timing=("WAIT" if bias == "HOLD" else "OPEN" if is_open else "MARKET CLOSED"),
            session_label="Market open" if is_open else "Market closed",
            timing_advice="", strategy_fit="", session_notes=[], session_warnings=[],
        )


intraday_engine = _IntradayStub()
from src.data.manager import DataManager
from src.features.feature_engine import FeatureEngine
from src.features.model_features import FEATURE_SCHEMA, build_model_features
from src.fotrading.fo_engine import fo_engine
from src.fotrading.option_chain import option_chain_fetcher
from src.streaming.price_store import price_store


WATCHLIST = [
    "NIFTY50",
    "BANKNIFTY",
    "NIFTYIT",
    "GOLD",
    "SILVER",
    "CRUDEOIL",
    "BTC",
    "ETH",
]

OPTIONABLE  = {"NIFTY50", "BANKNIFTY"}
CRYPTO_24X7 = {"BTC", "ETH", "SOL", "MATIC", "BNB", "XRP", "ADA", "DOGE", "AVAX", "DOT"}

# Model file mapping: asset_class → pkl filename
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_FILES = {
    "index":   "ensemble_index.pkl",
    "equity":  "ensemble_equity.pkl",
    "futures": "ensemble_futures.pkl",
    "crypto":  "ensemble_crypto.pkl",
}

# Symbol → asset class mapping
SYMBOL_ASSET_CLASS = {
    "NIFTY50":    "index",
    "BANKNIFTY":  "index",
    "NIFTYIT":    "index",
    "SENSEX":     "index",
    "FINNIFTY":   "index",
    "GOLD":       "futures",
    "SILVER":     "futures",
    "CRUDEOIL":   "futures",
    "COPPER":     "futures",
    "NATURALGAS": "futures",
    "BTC":        "crypto",
    "ETH":        "crypto",
    "SOL":        "crypto",
    "BNB":        "crypto",
    "XRP":        "crypto",
}
# Everything else defaults to "equity"


@dataclass
class RealtimeAdvice:
    symbol: str
    action: str
    confidence: float
    recommended_instrument: str
    price: float
    source: str
    updated_at: str
    reason_summary: str
    session_label: str = ""
    entry_timing: str = ""
    regime: str = ""
    instrument_symbol: str = ""
    rsi: float = 0.0
    macd_hist: float = 0.0
    adx: float = 0.0
    ema_fast: float = 0.0
    ema_slow: float = 0.0
    atr_pct: float = 0.0
    stop_loss: float = 0.0
    target: float = 0.0
    macd_signal: str = ""
    entry: float = 0.0
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class RealtimeAdvisorService:
    POLL_SECONDS              = 30.0   # increased: model inference is heavier than rule-based
    BAR_CACHE_TTL_SECONDS     = 35.0
    CAPITAL_FOR_FO            = 100_000.0

    def __init__(self):
        self._dm            = DataManager()
        self._feature_engine = FeatureEngine(interval="1d")
        self._intraday      = intraday_engine
        self._fo_fetcher    = option_chain_fetcher
        self._fo_engine     = fo_engine
        self._telegram      = make_telegram_sender_from_settings(settings)
        self._thread        = None
        self._running       = False
        self._lock          = threading.Lock()
        self._advice:       dict[str, RealtimeAdvice] = {}
        self._bar_cache:    dict[str, tuple] = {}
        self._watchlist     = set(WATCHLIST)
        self._chart_context: dict[str, dict] = {}
        self._last_regime:  dict[str, str]   = {}   # P3-A: regime change tracking

        # ── Load trained models once at startup ──────────────────────────────
        self._models: dict[str, object] = {}
        self._load_models()

    def _load_models(self) -> None:
        import joblib
        loaded = []
        for asset_class, fname in MODEL_FILES.items():
            path = MODELS_DIR / fname
            if path.exists():
                try:
                    bundle = joblib.load(path)
                    if bundle.get("feature_schema") != FEATURE_SCHEMA:
                        logger.warning(
                            f"RealtimeAdvisor: ignoring {path.name} (built with leaked or "
                            "mismatched features). Run scripts/train_validated.py"
                        )
                        continue
                    self._models[asset_class] = bundle
                    loaded.append(f"{asset_class}({fname})")
                except Exception as e:
                    logger.warning(f"RealtimeAdvisor: could not load {fname}: {e}")
            else:
                logger.debug(f"RealtimeAdvisor: model not found: {path}")
        if loaded:
            logger.info(f"RealtimeAdvisor: loaded models — {', '.join(loaded)}")
        else:
            logger.warning("RealtimeAdvisor: no trained models found — falling back to rule-based signals.")

    def _get_asset_class(self, symbol: str) -> str:
        return SYMBOL_ASSET_CLASS.get(symbol.upper(), "equity")

    def _predict_with_model(self, symbol: str, features: pd.DataFrame):
        asset_class = self._get_asset_class(symbol)
        bundle = self._models.get(asset_class)
        if bundle is None:
            return None

        try:
            # joblib bundle is a dict — extract the global models
            xgb = bundle.get("global_xgb")
            lgb = bundle.get("global_lgb")
            feat_cols = bundle.get("feature_cols", [])

            latest = features.tail(1)
            if latest.empty or not feat_cols:
                return None

            missing = [c for c in feat_cols if c not in latest.columns]
            if missing:  # never silently feed zeros to the model
                logger.warning(f"RealtimeAdvisor {symbol}: missing features {missing[:5]}")
                return None

            X = latest[feat_cols].astype(float)

            if "buy_model" in bundle:  # validated long-only model
                p_hit = float(bundle["buy_model"].predict_proba(X)[0][1])
                return ("BUY" if p_hit >= bundle["threshold"] else "HOLD"), p_hit
            X = X.replace([float("inf"), float("-inf")], 0.0).fillna(0.0)

            preds, probas = [], []
            for model in [xgb, lgb]:
                if model is None:
                    continue
                preds.append(model.predict(X)[0])
                p = model.predict_proba(X)[0]
                probas.append(p)

            if not preds:
                return None

            # Ensemble: average probabilities
            import numpy as np
            avg_proba = np.mean(probas, axis=0)
            model_for_classes = xgb if xgb is not None else lgb
            classes = list(model_for_classes.classes_)
            pred_idx  = int(np.argmax(avg_proba))
            pred_label= classes[pred_idx]
            confidence= float(avg_proba[pred_idx])

            # Training encodes 0=SELL, 1=HOLD, 2=BUY (see EnsembleModel._inv_label_map)
            label_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
            action    = label_map.get(int(pred_label), "HOLD")
            confidence= max(0.30, min(0.98, confidence))

            return action, confidence

        except Exception as e:
            logger.debug(f"RealtimeAdvisor model predict {symbol}: {e}")
            return None


    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(
            target=self._loop,
            daemon=True,
            name="RealtimeAdvisor",
        )
        self._thread.start()
        logger.info("RealtimeAdvisor started")

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def get(self, symbol: str) -> dict:
        with self._lock:
            advice = self._advice.get(symbol)
        return asdict(advice) if advice else {}

    def get_all(self) -> dict[str, dict]:
        with self._lock:
            return {sym: asdict(item) for sym, item in self._advice.items()}

    def update_chart_context(self, payload: dict) -> dict:
        symbol = str(payload.get("symbol", "")).strip().upper()
        if not symbol:
            return {"ok": False, "error": "Missing symbol"}
        with self._lock:
            self._chart_context[symbol] = {
                "symbol":      symbol,
                "raw_symbol":  payload.get("raw_symbol", ""),
                "timeframe":   payload.get("timeframe", ""),
                "url":         payload.get("url", ""),
                "source":      payload.get("source", "extension"),
                "captured_at": payload.get("captured_at", datetime.now(timezone.utc).isoformat()),
            }
            self._watchlist.add(symbol)
        return {"ok": True, "watching": symbol}

    def get_chart_context(self) -> dict[str, dict]:
        with self._lock:
            return dict(self._chart_context)

    def _loop(self) -> None:
        while self._running:
            started = time.time()
            for symbol in list(self._watchlist):
                try:
                    advice = self._compute_advice(symbol)
                    with self._lock:          # no data now: do not leave an old signal up
                        if advice:
                            self._advice[symbol] = advice
                        else:
                            self._advice.pop(symbol, None)
                    if advice:
                        if advice.source.startswith("ml_"):  # never push unvalidated signals
                            self._maybe_send_telegram(advice)
                except Exception as exc:
                    logger.debug(f"RealtimeAdvisor {symbol}: {exc}")
            elapsed = time.time() - started
            time.sleep(max(0.5, self.POLL_SECONDS - elapsed))

    # MCX is priced in rupees; Yahoo's futures are in US dollars and must never be mixed with it
    MCX_SYMBOLS    = {"GOLD", "SILVER", "CRUDEOIL", "COPPER", "NATURALGAS"}
    MCX_MIN_BARS   = 60      # enough for the 50 day average
    MCX_CACHE_TTL  = 300.0

    @staticmethod
    def _with_live_price(df: pd.DataFrame, live: float | None) -> pd.DataFrame:
        """Put the live price on the last bar, unless it is so far off that the two cannot be the
        same instrument in the same unit (or a corporate action is missing from the history)."""
        if not live or live <= 0 or abs(live / float(df["close"].iloc[-1]) - 1) > 0.25:
            return df
        df = df.copy()
        df.iloc[-1, df.columns.get_loc("close")] = live
        return df

    def _mcx_candles(self, sym: str) -> tuple[pd.DataFrame, str]:
        from src.data.angel_candles import fetch
        from src.data.models import Interval

        now = time.time()
        df, at = self._bar_cache.get((sym, "mcx"), (None, 0.0))
        if df is None or now - at >= self.MCX_CACHE_TTL:
            try:
                df = fetch(sym, Interval.D1, 500)
            except Exception as e:
                logger.debug(f"RealtimeAdvisor {sym}: {e}")
                df = pd.DataFrame()
            self._bar_cache[(sym, "mcx")] = (df, now)
        if len(df) < self.MCX_MIN_BARS:
            return pd.DataFrame(), "no_data"
        return self._with_live_price(df, price_store.get(sym, fallback=False)), "angel+live"

    def _get_live_candles(self, symbol: str) -> tuple[pd.DataFrame, str]:
        """
        Return (OHLCV DataFrame, source_label) for a symbol.

        Strategy (in order):
        1. Daily bars via DataManager (parquet cache + yfinance fetch).
           This is reliable for all symbols and gives enough history for
           feature engineering.  Live price is then patched in from
           price_store so the last row reflects the current tick.
        2. On failure, return empty DataFrame so _compute_advice skips.
        """
        sym = symbol.upper()
        if sym in self.MCX_SYMBOLS:
            return self._mcx_candles(sym)
        cache_key = (sym, "1d")
        now = time.time()

        # Serve from bar-cache if fresh (< BAR_CACHE_TTL_SECONDS)
        if cache_key in self._bar_cache:
            df_cached, ts_cached = self._bar_cache[cache_key]
            if now - ts_cached < self.BAR_CACHE_TTL_SECONDS:
                return df_cached, "cache"

        try:
            from src.data.models import Interval
            df = self._dm.get_ohlcv(symbol, interval=Interval.D1, days_back=500)
            if df.empty or len(df) < 20:
                return pd.DataFrame(), "no_data"

            # Patch latest close with live tick so signal reflects current price
            df = self._with_live_price(df, price_store.get(sym, fallback=False))

            self._bar_cache[cache_key] = (df, now)
            return df, "daily+live"

        except Exception as e:
            logger.debug(f"RealtimeAdvisor _get_live_candles({symbol}): {e}")
            return pd.DataFrame(), "error"

    @staticmethod
    def _completed(df):
        """The model was tested on finished daily candles only: drop today's."""
        if df is None:
            return None
        today = datetime.now(timezone(timedelta(hours=5, minutes=30))).date()
        return df[df.index.tz_convert("Asia/Kolkata").date < today]

    def _market_frame(self, symbol: str):
        """Reference series used for mkt_* features; must match scripts/train_validated.py."""
        ref = {"crypto": "BTC", "futures": "CRUDEOIL"}.get(self._get_asset_class(symbol), "NIFTY50")
        df, _ = self._get_live_candles(ref)
        return None if df.empty else df

    def _compute_advice(self, symbol: str) -> RealtimeAdvice | None:
        candles, source = self._get_live_candles(symbol)
        if candles.empty or len(candles) < 20:
            return None

        featured = self._feature_engine.build(candles, drop_na=False)
        featured  = featured.replace([float("inf"), float("-inf")], pd.NA)
        valid     = featured.dropna(subset=["close"])
        if valid.empty:
            return None

        latest     = valid.iloc[-1]
        close      = float(latest["close"])
        close_s    = valid["close"].astype(float)
        ema_fast   = float(close_s.ewm(span=9,  adjust=False).mean().iloc[-1])
        ema_mid    = float(close_s.ewm(span=21, adjust=False).mean().iloc[-1])
        ema_slow   = float(close_s.ewm(span=50, adjust=False).mean().iloc[-1])
        rsi_14     = self._safe_float(latest.get("rsi_14"), 50.0)
        macd_hist  = self._safe_float(latest.get("macd_hist"), 0.0)
        macd_hist_prev = self._safe_float(valid["macd_hist"].iloc[-2], 0.0) if len(valid) > 1 else 0.0
        adx_val    = self._safe_float(latest.get("adx"), 18.0)
        plus_di    = self._safe_float(latest.get("plus_di"), 0.0)
        minus_di   = self._safe_float(latest.get("minus_di"), 0.0)
        atr_pct    = self._safe_float(latest.get("atr_pct"), 0.01)
        vol_ratio  = self._safe_float(latest.get("vol_ratio"), 1.0)
        atr_14     = self._safe_float(latest.get("atr_14"), close * 0.015)

        # ── Try ML model first ────────────────────────────────────────────────
        model_result = None
        # no model has been tested on MCX rupee prices
        if symbol not in self.MCX_SYMBOLS and self._models.get(self._get_asset_class(symbol)) is not None:
            model_result = self._predict_with_model(
                symbol, build_model_features(self._completed(candles),
                                             market_df=self._completed(self._market_frame(symbol)))
            )
        ml_used = model_result is not None

        if ml_used:
            ml_action, ml_conf = model_result
            # Blend with rule-based for regime/session context
            _, rule_score, regime, reasons, warnings = self._evaluate_signal(
                close=close, ema_fast=ema_fast, ema_mid=ema_mid, ema_slow=ema_slow,
                rsi_14=rsi_14, macd_hist=macd_hist, macd_hist_prev=macd_hist_prev,
                adx_val=adx_val, plus_di=plus_di, minus_di=minus_di,
                atr_pct=atr_pct, vol_ratio=vol_ratio,
            )
            # ML confidence is primary; rule score adjusts it slightly (±5%)
            rule_adj   = min(0.05, abs(rule_score) * 0.05)
            rule_agree = (
                (ml_action == "BUY"  and rule_score > 0) or
                (ml_action == "SELL" and rule_score < 0) or
                (ml_action == "HOLD" and abs(rule_score) < 0.18)
            )
            final_conf_raw = ml_conf + (rule_adj if rule_agree else -rule_adj)
            if "buy_model" in self._models[self._get_asset_class(symbol)]:
                final_conf_raw = ml_conf  # keep the tested probability untouched
                reasons.append("Tested plan: buy at next open, 1.5 ATR stop, 2 ATR target, 7 days")
            bias = (
                "STRONG BUY" if ml_action == "BUY"  and ml_conf > 0.70 else
                "BUY"        if ml_action == "BUY"  else
                "STRONG SELL"if ml_action == "SELL" and ml_conf > 0.70 else
                "SELL"       if ml_action == "SELL" else
                "HOLD"
            )
            reasons.insert(0, f"XGBoost/LightGBM ensemble: {ml_action} {ml_conf:.0%}")
            source = f"ml_{self._get_asset_class(symbol)}"

        else:
            # Pure rule-based fallback
            bias, rule_score, regime, reasons, warnings = self._evaluate_signal(
                close=close, ema_fast=ema_fast, ema_mid=ema_mid, ema_slow=ema_slow,
                rsi_14=rsi_14, macd_hist=macd_hist, macd_hist_prev=macd_hist_prev,
                adx_val=adx_val, plus_di=plus_di, minus_di=minus_di,
                atr_pct=atr_pct, vol_ratio=vol_ratio,
            )
            final_conf_raw = self._score_to_confidence(rule_score)
            warnings.append("Rule-based signal: no validated ML model loaded")

        # ── Session / timing adjustment ───────────────────────────────────────
        if symbol in CRYPTO_24X7:
            final_conf    = max(0.30, min(0.99, final_conf_raw))
            entry_timing  = "ACTIVE 24x7"
            session_label = "Crypto 24x7"
            timing_advice = "Crypto trades continuously. Act on signal quality."
            strategy_fit  = "GOOD"
        else:
            intraday_signal = self._intraday.enhance_signal(
                symbol=symbol,
                bias=bias,
                confidence=final_conf_raw,
                atr_pct=atr_pct,
            )
            final_conf    = max(0.25, min(0.99, intraday_signal.adjusted_confidence))
            entry_timing  = intraday_signal.entry_timing
            session_label = intraday_signal.session_label
            timing_advice = intraday_signal.timing_advice
            strategy_fit  = intraday_signal.strategy_fit
            reasons.extend(intraday_signal.session_notes[:2])
            warnings.extend(intraday_signal.session_warnings[:2])

        action = self._final_action_from_bias(bias, final_conf, strategy_fit)
        if ml_used and "buy_model" in self._models[self._get_asset_class(symbol)]:
            action = "BUY" if "BUY" in bias else "HOLD"  # threshold was set in validation

        # ── F&O upgrade ───────────────────────────────────────────────────────
        instrument_action  = action
        instrument_symbol  = ""
        stop_loss          = 0.0
        target             = 0.0

        if settings.ENABLE_OPTION_SUGGESTIONS and symbol in OPTIONABLE and action in {"BUY", "SELL"} and final_conf >= 0.55:
            fo_signal = self._build_fo_signal(symbol, bias, regime, final_conf)
            if fo_signal:
                instrument_action = f"BUY {fo_signal.instrument}"
                instrument_symbol = fo_signal.symbol
                stop_loss         = fo_signal.stop_loss_prem
                target            = fo_signal.target_premium
                reasons.extend(fo_signal.reasons[:2])
                warnings.extend(fo_signal.warnings[:2])
            else:
                instrument_action = "BUY CALL" if action == "BUY" else "BUY PUT"
        elif action in {"BUY", "SELL"}:
            instrument_action = action

        # ── ATR-based SL/Target for non-F&O symbols ───────────────────────────
        if stop_loss == 0.0 and action in {"BUY", "SELL"} and atr_14 > 0:
            if action == "BUY":
                stop_loss = round(close - atr_14 * 1.5, 2)
                target    = round(close + atr_14 * 2.0, 2)
            else:
                stop_loss = round(close + atr_14 * 1.5, 2)
                target    = round(close - atr_14 * 2.0, 2)

        if action == "HOLD" and "EXIT" in entry_timing.upper():
            instrument_action = "HOLD"

        reasons  = self._dedupe(reasons)[:5]
        if not ml_used:
            warnings.insert(0, "Unvalidated rule-based signal. Not proven to make money.")
        warnings = self._dedupe(warnings)[:3]

        reason_summary = self._build_reason_summary(
            action=instrument_action,
            rsi=rsi_14,
            macd_hist=macd_hist,
            adx=adx_val,
            reasons=reasons,
            timing=timing_advice,
        )

        # Use live price_store price for consistency with header ticker
        live_px = price_store.get(symbol, fallback=False)
        if live_px and live_px > 0:
            close = live_px  # overwrite candle close with live tick # USE_LIVE_PRICE_PATCHED

        _advice = RealtimeAdvice(
            symbol               = symbol,
            action               = action,
            confidence           = round(final_conf, 3),
            recommended_instrument = instrument_action,
            price                = round(close, 2),
            source               = source,
            updated_at           = datetime.now(timezone.utc).isoformat(),
            reason_summary       = reason_summary,
            session_label        = session_label,
            entry_timing         = entry_timing,
            regime               = regime,
            instrument_symbol    = instrument_symbol,
            rsi                  = round(rsi_14, 1),
            macd_hist            = round(macd_hist, 4),
            macd_signal          = "bullish" if macd_hist >= 0 else "bearish",
            adx                  = round(adx_val, 1),
            ema_fast             = round(ema_fast, 2),
            ema_slow             = round(ema_slow, 2),
            atr_pct              = round(atr_pct * 100, 2),
            stop_loss            = round(stop_loss, 2) if stop_loss else 0.0,
            target               = round(target, 2) if target else 0.0,
            entry                = round(close, 2),
            reasons              = reasons,
            warnings             = warnings,
        )

        # ── Record into LearningEngine (P2-B fix) ────────────────────────────
        # Only record actionable signals (not HOLD) and throttle to once per signal
        # change per symbol to avoid flooding the DB every 30s
        try:
            from src.analysis.learning_engine_v2 import price_to_record
            prior = float(candles["close"].iloc[-2])      # the last row may itself carry the live price
            entry = price_to_record(price_store.get(symbol, fallback=False), price_store.age_seconds(symbol),
                                    prior, self._get_asset_class(symbol))
            if action != "HOLD" and market_open_for(symbol) and entry:
                prev = getattr(self, "_last_recorded_bias", {})
                prev_bias = prev.get(symbol, {}).get("bias")
                prev_conf = prev.get(symbol, {}).get("conf", 0)
                cur_bias  = _advice.bias if hasattr(_advice, "bias") else action
                # Record if bias changed OR confidence shifted >5%
                if prev_bias != cur_bias or abs(final_conf - prev_conf) > 0.05:
                    from src.analysis.learning_engine_v2 import LearningEngineV2
                    le = LearningEngineV2()
                    le.record(
                        symbol       = symbol,
                        signal       = cur_bias if cur_bias in ("BUY","SELL","STRONG BUY","STRONG SELL","HOLD") else action,
                        confidence   = round(final_conf, 3),
                        asset_class  = self._get_asset_class(symbol),
                        regime       = regime or "UNKNOWN",
                        entry_price  = round(entry, 2),
                        horizon_bars = 5,
                    )
                    le.check_and_resolve_all()
                    if not hasattr(self, "_last_recorded_bias"):
                        self._last_recorded_bias = {}
                    self._last_recorded_bias[symbol] = {"bias": cur_bias, "conf": final_conf}
        except Exception as _le_err:
            logger.debug(f"LearningEngine record skipped ({symbol}): {_le_err}")


        # ── P3-A: Regime change Telegram alert ──────────────────────────────
        try:
            if regime and regime != "UNKNOWN" and market_open_for(symbol):
                prev_regime = self._last_regime.get(symbol)
                age = price_store.age_seconds(symbol)
                if prev_regime and prev_regime != regime and age is not None and age <= 120:
                    from src.alerts.market_alerts import send_regime_change_alert
                    send_regime_change_alert(symbol, prev_regime, regime, final_conf, rsi_14)
                self._last_regime[symbol] = regime
        except Exception as _rc_err:
            logger.debug("Regime alert err (" + symbol + "): " + str(_rc_err))

        return _advice

    def _evaluate_signal(
        self, *, close, ema_fast, ema_mid, ema_slow, rsi_14, macd_hist,
        macd_hist_prev, adx_val, plus_di, minus_di, atr_pct, vol_ratio,
    ) -> tuple[str, float, str, list[str], list[str]]:
        score    = 0.0
        reasons  = []
        warnings = []

        if close > ema_fast > ema_mid > ema_slow:
            score += 0.35
            reasons.append("Trend aligned above EMA9, EMA21, EMA50")
        elif close < ema_fast < ema_mid < ema_slow:
            score -= 0.35
            reasons.append("Trend aligned below EMA9, EMA21, EMA50")
        else:
            warnings.append("EMA stack is mixed — trend conviction weaker")

        if macd_hist > 0 and macd_hist >= macd_hist_prev:
            score += 0.20
            reasons.append("MACD histogram positive and improving")
        elif macd_hist < 0 and macd_hist <= macd_hist_prev:
            score -= 0.20
            reasons.append("MACD histogram negative and weakening")

        if 55 <= rsi_14 <= 68:
            score += 0.18
            reasons.append(f"RSI {rsi_14:.0f} supports bullish continuation")
        elif 32 <= rsi_14 <= 45:
            score -= 0.18
            reasons.append(f"RSI {rsi_14:.0f} supports bearish continuation")
        elif rsi_14 >= 72:
            score -= 0.08
            warnings.append(f"RSI {rsi_14:.0f} stretched upside")
        elif rsi_14 <= 28:
            score += 0.08
            warnings.append(f"RSI {rsi_14:.0f} washed out — bounce-prone")

        if adx_val >= 25:
            score += 0.12 if plus_di >= minus_di else -0.12
            reasons.append(f"ADX {adx_val:.0f} confirms directional strength")
        elif adx_val < 18:
            warnings.append(f"ADX {adx_val:.0f} — choppy market")

        if vol_ratio >= 1.15:
            reasons.append("Volume supportive")
        elif vol_ratio < 0.85:
            warnings.append("Weak volume confirmation")
            score *= 0.92

        regime = self._infer_regime(close, ema_mid, ema_slow, adx_val, atr_pct)
        if regime == "VOLATILE":
            warnings.append("ATR elevated — reduce size")
            score *= 0.9

        if score >= 0.50:   bias = "STRONG BUY"
        elif score >= 0.18: bias = "BUY"
        elif score <= -0.50:bias = "STRONG SELL"
        elif score <= -0.18:bias = "SELL"
        else:               bias = "HOLD"

        return bias, score, regime, reasons, warnings

    def _infer_regime(self, close, ema_mid, ema_slow, adx_val, atr_pct) -> str:
        if atr_pct >= 0.03:                               return "VOLATILE"
        if adx_val >= 24 and close >= ema_mid >= ema_slow: return "TRENDING_UP"
        if adx_val >= 24 and close <= ema_mid <= ema_slow: return "TRENDING_DOWN"
        return "RANGING"

    def _score_to_confidence(self, score: float) -> float:
        return round(min(0.95, max(0.40, 0.48 + abs(score) * 0.55)), 3)

    def _final_action_from_bias(self, bias: str, confidence: float, strategy_fit: str) -> str:
        if "BUY"  in bias and confidence >= 0.48 and strategy_fit != "POOR": return "BUY"
        if "SELL" in bias and confidence >= 0.48 and strategy_fit != "POOR": return "SELL"
        return "HOLD"

    def _build_fo_signal(self, symbol, bias, regime, confidence):
        try:
            chain = self._fo_fetcher.get_chain(symbol)
            if not chain:
                return None
            return self._fo_engine.analyse(
                underlying=symbol, chain=chain, underlying_bias=bias,
                regime=regime, confidence=confidence,
                available_capital=self.CAPITAL_FOR_FO,
            )
        except Exception as exc:
            logger.debug(f"RealtimeAdvisor F&O {symbol}: {exc}")
            return None

    def _build_reason_summary(self, *, action, rsi, macd_hist, adx, reasons, timing) -> str:
        parts = []
        if reasons:            parts.append(reasons[0])
        if len(reasons) > 1:  parts.append(reasons[1])
        parts.append(f"RSI {rsi:.0f}")
        parts.append(f"MACD {'bullish' if macd_hist >= 0 else 'bearish'}")
        parts.append(f"ADX {adx:.0f}")
        if timing:             parts.append(timing)
        return " | ".join(parts[:5])

    def _maybe_send_telegram(self, advice: RealtimeAdvice) -> None:
        """At most one message per symbol, direction and day, and only on current data."""
        if not self._telegram or not self._telegram.is_configured or advice.action == "HOLD":
            return
        from src.alerts.daily_summary import NotificationPrefs
        if not NotificationPrefs.load().is_enabled("signal_alert") or not market_open_for(advice.symbol):
            return
        age = price_store.age_seconds(advice.symbol)
        if age is None or age > 120:
            return
        candles, _ = self._get_live_candles(advice.symbol)
        done = self._completed(candles) if not candles.empty else None
        today = datetime.now(timezone(timedelta(hours=5, minutes=30))).date()
        if done is None or done.empty or (today - done.index[-1].date()).days > 5:
            return                                  # the model saw old candles
        side = "SELL" if any(w in advice.recommended_instrument.upper() for w in ("PUT", "SELL")) else "BUY"
        key = f"signal:{advice.symbol}:{side}:{today}"

        try:
            from src.alerts.signal_formatter import format_signal_telegram
            usdinr = 92.46
            try:
                _u = price_store.get("USDINR", fallback=True)
                if _u and 70 < float(_u) < 120:
                    usdinr = float(_u)
            except Exception:
                pass

            CRYPTO_SYMS = {"BTC","ETH","SOL","BNB","XRP","ADA","DOGE","AVAX","DOT","MATIC"}
            signal_price = advice.price * usdinr if advice.symbol.upper() in CRYPTO_SYMS else advice.price
            reasons = list(advice.reasons or [])
            if advice.warnings:
                reasons.extend([f"⚠️ {w}" for w in advice.warnings[:2]])
            s_lower   = (advice.session_label or "").lower()
            hold_type = "SWING" if any(x in s_lower for x in ["crypto","24x7"]) else "INTRADAY" if any(x in s_lower for x in ["open","close","intraday"]) else "SWING"
            rec  = advice.recommended_instrument.upper()
            bias = "SELL" if ("PUT" in rec or "SELL" in rec) else "BUY"

            message = format_signal_telegram(advice.symbol, {
                "bias": bias, "price": signal_price, "confidence": advice.confidence,
                "regime": advice.regime, "hold_type": hold_type, "action": "ENTER",
                "session_label": advice.session_label or "", "entry_timing": advice.entry_timing or "ENTER",
                "reasons": reasons, "atr_pct": advice.atr_pct / 100 if advice.atr_pct else None,
            }, usdinr=usdinr)
        except Exception as exc:
            logger.debug(f"RealtimeAdvisor signal_formatter failed: {exc}")
            signal_price = advice.price
            message = (
                f"{advice.symbol} {advice.recommended_instrument} "
                f"Conf: {advice.confidence:.0%} Price: {signal_price:,.2f} "
                f"Session: {advice.session_label or '-'} Regime: {advice.regime}"
            )

        from src.alerts.signal_formatter import UNPROVEN
        if UNPROVEN not in message:               # the fallback text above
            message = f"{UNPROVEN}\n{message}"
        try:
            self._telegram.send_once(key, 86400, message)
        except Exception as exc:
            logger.debug(f"RealtimeAdvisor Telegram {advice.symbol}: {exc}")

    @staticmethod
    def _safe_float(value, default: float) -> float:
        try:
            if pd.isna(value): return default
            return float(value)
        except Exception:
            return default

    @staticmethod
    def _dedupe(items: list[str]) -> list[str]:
        seen, out = set(), []
        for item in items:
            key = item.strip()
            if key and key not in seen:
                seen.add(key)
                out.append(key)
        return out


# Module-level singleton
realtime_advisor = RealtimeAdvisorService()