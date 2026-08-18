"""Strong Buy screener for stocks under the price cap.

Scoring is a weighted blend of seven components, each normalised to 0-100 so no
single one can dominate. The two projection engines contribute together, and the
"agreement" component explicitly rewards names where the statistical and ML
engines point the same way - disagreement between them is a signal in itself and
should cost a candidate points rather than being averaged away.

Nothing here is investment advice. It is a ranked shortlist of names whose recent
behaviour matches a momentum-with-confirmation pattern, which is a starting point
for research, not a decision.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import engine_ml, engine_stat
from .config import (HORIZON_DAYS, MAX_PRICE, MIN_AVG_VOLUME, MIN_HISTORY_DAYS,
                     TIER_BUY, TIER_HOLD, TIER_STRONG_BUY)
from .indicators import add_indicators

WEIGHTS = {
    "projection": 0.26,   # how much upside the statistical engine sees
    "agreement": 0.14,    # do both engines agree, and how strongly
    "trend": 0.18,        # price above rising moving averages
    "momentum": 0.14,     # multi-window price momentum
    "rsi": 0.10,          # room left to run without being overbought
    "macd": 0.10,         # MACD histogram positive and expanding
    "volume": 0.08,       # is the move confirmed by participation
}


def _scale(value: float, lo: float, hi: float) -> float:
    if not np.isfinite(value):
        return 50.0
    return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0) * 100.0)


def _rsi_score(r: float) -> float:
    """Peaks around 58 - strong but not yet stretched. Falls off both sides."""
    if not np.isfinite(r):
        return 50.0
    if r >= 80:
        return 5.0
    if r <= 25:
        return 25.0
    return float(np.clip(100.0 - abs(r - 58.0) * 3.2, 0.0, 100.0))


def score_ticker(ticker: str, df: pd.DataFrame, run_ml: bool = True,
                 horizon: int = HORIZON_DAYS) -> dict | None:
    if df is None or len(df) < MIN_HISTORY_DAYS:
        return None

    feat = add_indicators(df)
    last = feat.iloc[-1]
    price = float(last["Close"])

    if not np.isfinite(price) or price <= 0 or price > MAX_PRICE:
        return None

    avg_vol = float(feat["Volume"].tail(20).mean())
    if not np.isfinite(avg_vol) or avg_vol < MIN_AVG_VOLUME:
        return None

    stat = engine_stat.project(df, horizon=horizon)
    if stat is None:
        return None

    ml = engine_ml.project(feat, horizon=horizon) if run_ml else None

    stat_ret = stat["expected_return"]
    ml_ret = ml["expected_return"] if ml else np.nan

    # --- components -------------------------------------------------------
    s_projection = _scale(stat_ret, -0.04, 0.08)

    if ml is not None and np.isfinite(ml_ret):
        both_up = stat_ret > 0 and ml_ret > 0
        both_down = stat_ret < 0 and ml_ret < 0
        spread = abs(stat_ret - ml_ret)
        if both_up:
            s_agreement = float(np.clip(75.0 + min(stat_ret, ml_ret) * 600.0 - spread * 250.0, 0, 100))
        elif both_down:
            s_agreement = float(np.clip(25.0 + max(stat_ret, ml_ret) * 600.0, 0, 100))
        else:
            s_agreement = 40.0  # engines disagree on direction
    else:
        s_agreement = 50.0

    sma50, sma200 = float(last.get("sma_50", np.nan)), float(last.get("sma_200", np.nan))
    trend_pts = 0.0
    if np.isfinite(sma50) and price > sma50:
        trend_pts += 35.0
    if np.isfinite(sma200) and price > sma200:
        trend_pts += 35.0
    if np.isfinite(sma50) and np.isfinite(sma200) and sma50 > sma200:
        trend_pts += 30.0
    s_trend = trend_pts

    mom = np.nanmean([
        _scale(float(last.get("mom_10", np.nan)), -0.08, 0.10),
        _scale(float(last.get("mom_20", np.nan)), -0.12, 0.15),
        _scale(float(last.get("mom_60", np.nan)), -0.20, 0.28),
    ])
    s_momentum = float(mom) if np.isfinite(mom) else 50.0

    s_rsi = _rsi_score(float(last.get("rsi_14", np.nan)))

    hist = float(last.get("macd_hist", np.nan))
    hist_prev = float(feat["macd_hist"].iloc[-5]) if len(feat) > 5 else np.nan
    s_macd = 50.0
    if np.isfinite(hist):
        s_macd = 70.0 if hist > 0 else 30.0
        if np.isfinite(hist_prev):
            s_macd += 20.0 if hist > hist_prev else -15.0
    s_macd = float(np.clip(s_macd, 0, 100))

    s_volume = _scale(float(last.get("vol_ratio", np.nan)), 0.6, 1.8)

    components = {
        "projection": s_projection, "agreement": s_agreement, "trend": s_trend,
        "momentum": s_momentum, "rsi": s_rsi, "macd": s_macd, "volume": s_volume,
    }
    score = float(sum(components[k] * w for k, w in WEIGHTS.items()))

    # Guardrail: never call something a Strong Buy when an engine points down,
    # no matter how good the technical components look.
    engines_positive = stat_ret > 0 and (ml is None or ml_ret > 0)
    if not engines_positive:
        score = min(score, TIER_STRONG_BUY - 0.1)

    return {
        "ticker": ticker,
        "price": price,
        "score": round(score, 1),
        "rating": rating_for(score),
        "stat_return": stat_ret,
        "stat_target": stat["target"],
        "ml_return": ml_ret if ml else np.nan,
        "ml_target": ml["target"] if ml else np.nan,
        "prob_up": stat["prob_up"],
        "low_95": stat["low_95"],
        "high_95": stat["high_95"],
        "rsi": float(last.get("rsi_14", np.nan)),
        "macd_hist": hist,
        "vol_ratio": float(last.get("vol_ratio", np.nan)),
        "atr_pct": float(last.get("atr_pct", np.nan)),
        "avg_volume": avg_vol,
        "mom_20": float(last.get("mom_20", np.nan)),
        "above_sma50": bool(np.isfinite(sma50) and price > sma50),
        "above_sma200": bool(np.isfinite(sma200) and price > sma200),
        "ml_r2": ml["cv_r2"] if ml else np.nan,
        "ml_hit_rate": ml["hit_rate"] if ml else np.nan,
        "components": components,
    }


def rating_for(score: float) -> str:
    if score >= TIER_STRONG_BUY:
        return "Strong Buy"
    if score >= TIER_BUY:
        return "Buy"
    if score >= TIER_HOLD:
        return "Hold"
    return "Avoid"


def scan(price_data: dict[str, pd.DataFrame], run_ml: bool = True,
         horizon: int = HORIZON_DAYS, progress=None) -> pd.DataFrame:
    """Score every ticker we have data for and return a ranked table."""
    rows = []
    total = max(len(price_data), 1)
    for i, (ticker, df) in enumerate(price_data.items()):
        try:
            res = score_ticker(ticker, df, run_ml=run_ml, horizon=horizon)
            if res:
                rows.append(res)
        except Exception:
            pass
        if progress is not None:
            progress((i + 1) / total, ticker)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    return out


# --------------------------------------------------------------------------
# Watchlist suggestions
# --------------------------------------------------------------------------
def _return_frame(price_data: dict[str, pd.DataFrame], lookback: int = 120) -> pd.DataFrame:
    """Daily log returns for a set of tickers, aligned on shared trading days."""
    series = {}
    for t, d in price_data.items():
        if d is None or len(d) < 30:
            continue
        c = d["Close"].astype(float)
        series[t] = np.log(c / c.shift(1)).tail(lookback)
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).replace([np.inf, -np.inf], np.nan)


def correlation_to_basket(candidate_data: dict[str, pd.DataFrame],
                          basket_data: dict[str, pd.DataFrame],
                          lookback: int = 120,
                          weights: dict[str, float] | None = None) -> dict[str, float]:
    """How closely does each candidate track the basket of what the user owns?
    Used to separate 'more of the same' from 'diversifier'.

    If `weights` is supplied (portfolio value weights), the basket is weighted
    by position size rather than equal-weighted. That matters: a portfolio that
    is 70% one stock is not diversified just because it holds five names, and an
    equal-weight basket would hide exactly that.
    """
    basket = _return_frame(basket_data, lookback)
    cands = _return_frame(candidate_data, lookback)
    if basket.empty or cands.empty:
        return {}

    if weights:
        w = pd.Series({c: float(weights.get(c, 0.0)) for c in basket.columns})
        w = w[w > 0]
        if not w.empty:
            w = w / w.sum()
            basket_ret = (basket[w.index] * w).sum(axis=1, min_count=1).dropna()
        else:
            basket_ret = basket.mean(axis=1, skipna=True).dropna()
    else:
        basket_ret = basket.mean(axis=1, skipna=True).dropna()
    if len(basket_ret) < 30:
        return {}

    out = {}
    for t in cands.columns:
        joined = pd.concat([cands[t], basket_ret], axis=1, join="inner").dropna()
        if len(joined) < 30:
            continue
        # a candidate already in the basket correlates with itself - still useful,
        # the caller filters those out before ranking
        c = joined.iloc[:, 0].corr(joined.iloc[:, 1])
        if np.isfinite(c):
            out[t] = float(c)
    return out


def suggest_for_watchlist(table: pd.DataFrame,
                          current: list[str],
                          candidate_data: dict[str, pd.DataFrame] | None = None,
                          watchlist_data: dict[str, pd.DataFrame] | None = None,
                          mode: str = "Top scorers",
                          n: int = 10,
                          min_score: float = TIER_HOLD,
                          weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Rank names the user does NOT already hold.

    modes:
      Top scorers  - highest score, correlation ignored
      Similar      - scores well AND moves like the current watchlist
      Diversifiers - scores well AND moves independently of it
    """
    if table is None or table.empty:
        return pd.DataFrame()

    held = {t.upper() for t in current}
    pool = table[~table["ticker"].str.upper().isin(held)].copy()
    pool = pool[pool["score"] >= min_score]
    if pool.empty:
        return pool

    if mode != "Top scorers" and candidate_data and watchlist_data:
        corr = correlation_to_basket(
            {t: d for t, d in candidate_data.items() if t in set(pool["ticker"])},
            {t: d for t, d in watchlist_data.items() if t.upper() in held},
            weights=weights,
        )
        pool["correlation"] = pool["ticker"].map(corr)
        pool = pool.dropna(subset=["correlation"])
        if pool.empty:
            return pool
        # blend the score with the correlation objective rather than sorting on
        # correlation alone, so a weak name never wins on diversification alone
        if mode == "Similar":
            pool["fit"] = pool["score"] * 0.65 + (pool["correlation"] * 50 + 50) * 0.35
        else:  # Diversifiers
            pool["fit"] = pool["score"] * 0.65 + ((1 - pool["correlation"]) * 50) * 0.35
        pool = pool.sort_values("fit", ascending=False)
    else:
        pool["correlation"] = np.nan
        pool["fit"] = pool["score"]
        pool = pool.sort_values("score", ascending=False)

    out = pool.head(n).reset_index(drop=True)
    out.insert(0, "pick", out.index + 1)
    return out
