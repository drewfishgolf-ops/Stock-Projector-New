"""Statistical ensemble engine.

Monte Carlo on log returns, where the drift term is a blend of three views that
disagree with each other on purpose:

  1. baseline drift  - the stock's own average log return over the last year
  2. momentum        - recent 20-day drift, which persists over short horizons
  3. mean reversion  - a pull back toward the 50-day moving average

The blend is then shrunk hard toward zero. Estimated drift is dominated by noise
at this sample size, and an unshrunk estimate produces confidently wrong
projections. Shocks are Student-t rather than normal so the bands respect the
fat tails that equity returns actually have.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZON_DAYS, N_SIMULATIONS, RANDOM_SEED
from .indicators import ewma_volatility

# how much of the blended drift survives - the rest is thrown away as noise
DRIFT_SHRINKAGE = 0.45
# hardest daily drift we will ever project, either direction (~1%/day)
MAX_DAILY_DRIFT = 0.010
# blend weights: baseline, momentum, reversion
W_BASE, W_MOM, W_REV = 0.30, 0.40, 0.30
# trading days over which mean reversion closes the gap to the 50-day MA
REVERSION_HALFLIFE = 25.0
STUDENT_T_DF = 4


def _drift_components(close: pd.Series, log_ret: pd.Series) -> dict:
    r_year = log_ret.dropna().tail(252)
    mu_base = float(r_year.mean()) if len(r_year) > 20 else 0.0

    r_recent = log_ret.dropna().tail(20)
    mu_mom = float(r_recent.mean()) if len(r_recent) >= 10 else 0.0

    p0 = float(close.iloc[-1])
    sma50 = close.rolling(50).mean().iloc[-1]
    if pd.isna(sma50) or sma50 <= 0:
        mu_rev = 0.0
    else:
        gap = float(np.log(float(sma50) / p0))
        mu_rev = gap / REVERSION_HALFLIFE

    return {"base": mu_base, "momentum": mu_mom, "reversion": mu_rev}


def project(
    df: pd.DataFrame,
    horizon: int = HORIZON_DAYS,
    n_sims: int = N_SIMULATIONS,
    seed: int = RANDOM_SEED,
) -> dict | None:
    """Simulate `horizon` business days forward. Returns percentile paths."""
    if df is None or len(df) < 120:
        return None

    close = df["Close"].astype(float)
    log_ret = np.log(close / close.shift(1))
    p0 = float(close.iloc[-1])

    sigma = ewma_volatility(log_ret.tail(252))
    if not np.isfinite(sigma) or sigma <= 0:
        return None

    comp = _drift_components(close, log_ret)
    mu = W_BASE * comp["base"] + W_MOM * comp["momentum"] + W_REV * comp["reversion"]
    mu *= DRIFT_SHRINKAGE
    mu = float(np.clip(mu, -MAX_DAILY_DRIFT, MAX_DAILY_DRIFT))

    rng = np.random.default_rng(seed)
    # Student-t has variance df/(df-2); rescale so the shocks carry exactly sigma
    t_scale = sigma / np.sqrt(STUDENT_T_DF / (STUDENT_T_DF - 2.0))
    shocks = rng.standard_t(STUDENT_T_DF, size=(n_sims, horizon)) * t_scale
    paths = p0 * np.exp(np.cumsum(mu + shocks, axis=1))

    pct = {p: np.percentile(paths, p, axis=0) for p in (2.5, 10, 25, 50, 75, 90, 97.5)}
    final = paths[:, -1]

    return {
        "engine": "statistical",
        "last_price": p0,
        "horizon": horizon,
        "dates": future_business_days(df.index[-1], horizon),
        "median": pct[50],
        "p2_5": pct[2.5], "p10": pct[10], "p25": pct[25],
        "p75": pct[75], "p90": pct[90], "p97_5": pct[97.5],
        "target": float(pct[50][-1]),
        "expected_return": float(pct[50][-1] / p0 - 1.0),
        "low_95": float(np.percentile(final, 2.5)),
        "high_95": float(np.percentile(final, 97.5)),
        "prob_up": float((final > p0).mean()),
        "prob_up_3pct": float((final > p0 * 1.03).mean()),
        "daily_vol": sigma,
        "horizon_vol": sigma * np.sqrt(horizon),
        "drift_components": comp,
        "applied_drift": mu,
    }


def future_business_days(last_date, horizon: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(last_date) + pd.tseries.offsets.BDay(1)
    return pd.bdate_range(start=start, periods=horizon)
