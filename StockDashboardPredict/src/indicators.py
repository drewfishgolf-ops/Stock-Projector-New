"""Technical indicators. Pure pandas/numpy - no external TA library needed."""

import numpy as np
import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # avg_loss == 0 means nothing but gains -> maximally overbought
    out = out.where(avg_loss != 0.0, 100.0)
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def bollinger(close: pd.Series, period: int = 20, num_std: float = 2.0):
    mid = close.rolling(period).mean()
    sd = close.rolling(period).std(ddof=0)
    upper = mid + num_std * sd
    lower = mid - num_std * sd
    width = (upper - lower) / mid.replace(0.0, np.nan)
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return upper, mid, lower, width, pct_b


def ewma_volatility(log_returns: pd.Series, lam: float = 0.94) -> float:
    """RiskMetrics-style EWMA daily vol. Weights recent days more heavily than
    a flat standard deviation does, which matters after a volatility regime shift."""
    r = log_returns.dropna().to_numpy(dtype=float)
    if r.size < 20:
        return float(np.std(r)) if r.size > 1 else 0.02
    weights = lam ** np.arange(r.size - 1, -1, -1)
    weights /= weights.sum()
    var = float(np.sum(weights * (r - r.mean()) ** 2))
    return float(np.sqrt(max(var, 1e-12)))


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach every indicator the engines and screener need. Expects columns
    Open/High/Low/Close/Volume with a DatetimeIndex."""
    out = df.copy()
    c, h, l, v = out["Close"], out["High"], out["Low"], out["Volume"]

    out["ret_1d"] = c.pct_change()
    out["log_ret"] = np.log(c / c.shift(1))

    out["sma_20"] = c.rolling(20).mean()
    out["sma_50"] = c.rolling(50).mean()
    out["sma_200"] = c.rolling(200).mean()
    out["ema_12"] = c.ewm(span=12, adjust=False).mean()

    out["rsi_14"] = rsi(c, 14)
    out["macd"], out["macd_signal"], out["macd_hist"] = macd(c)
    out["atr_14"] = atr(h, l, c, 14)
    out["atr_pct"] = out["atr_14"] / c

    bb_u, bb_m, bb_l, bb_w, bb_p = bollinger(c, 20, 2.0)
    out["bb_upper"], out["bb_mid"], out["bb_lower"] = bb_u, bb_m, bb_l
    out["bb_width"], out["bb_pct"] = bb_w, bb_p

    out["vol_20"] = out["log_ret"].rolling(20).std(ddof=0)
    out["vol_60"] = out["log_ret"].rolling(60).std(ddof=0)
    out["vol_ratio"] = v / v.rolling(20).mean().replace(0.0, np.nan)

    # distance from moving averages, in percent
    out["dist_sma20"] = c / out["sma_20"] - 1.0
    out["dist_sma50"] = c / out["sma_50"] - 1.0
    out["dist_sma200"] = c / out["sma_200"] - 1.0

    # trailing momentum over several windows
    for w in (5, 10, 20, 60, 120):
        out[f"mom_{w}"] = c.pct_change(w)

    # where does today's close sit inside the recent range
    out["pos_52w"] = (c - c.rolling(252).min()) / (
        c.rolling(252).max() - c.rolling(252).min()
    ).replace(0.0, np.nan)

    return out


FEATURE_COLUMNS = [
    "rsi_14", "macd_hist", "atr_pct", "bb_pct", "bb_width",
    "vol_20", "vol_60", "vol_ratio",
    "dist_sma20", "dist_sma50", "dist_sma200",
    "mom_5", "mom_10", "mom_20", "mom_60", "mom_120",
    "pos_52w",
]
