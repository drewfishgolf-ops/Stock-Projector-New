"""All market data access lives here. Swapping yfinance for a paid provider
later means rewriting this file and nothing else."""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from .config import CACHE_TTL_SECONDS, LOOKBACK_PERIOD

try:  # let the module be importable outside a Streamlit process
    import streamlit as st
    _cache = st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
except Exception:  # pragma: no cover
    def _cache(fn):
        return fn

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED)
    if isinstance(df.columns, pd.MultiIndex):
        # collapse (ticker, field) or (field, ticker) down to field
        lvl0 = set(df.columns.get_level_values(0))
        level = 1 if "Close" in set(df.columns.get_level_values(1)) else 0
        if "Close" not in lvl0 or level == 1:
            df = df.droplevel(0, axis=1)
        else:
            df = df.droplevel(1, axis=1)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return pd.DataFrame(columns=REQUIRED)
    df = df[REQUIRED].copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0]
    return df


@_cache
def fetch_history(ticker: str, period: str = LOOKBACK_PERIOD) -> pd.DataFrame:
    """Daily OHLCV for one ticker, split/dividend adjusted."""
    try:
        raw = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
    except Exception:
        return pd.DataFrame(columns=REQUIRED)
    return _clean(raw)


@_cache
def fetch_many(tickers: tuple[str, ...], period: str = LOOKBACK_PERIOD) -> dict[str, pd.DataFrame]:
    """Batch download for the screener. One HTTP round trip per chunk instead
    of one per ticker, which is the difference between a 20s scan and a 5m scan."""
    out: dict[str, pd.DataFrame] = {}
    tickers = tuple(dict.fromkeys(t.upper().strip() for t in tickers if t.strip()))
    if not tickers:
        return out

    for i in range(0, len(tickers), 50):
        chunk = list(tickers[i:i + 50])
        try:
            raw = yf.download(
                chunk, period=period, interval="1d", auto_adjust=True,
                group_by="ticker", progress=False, threads=True, timeout=30,
            )
        except Exception:
            continue
        if raw is None or raw.empty:
            continue
        for t in chunk:
            try:
                sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            cleaned = _clean(sub)
            if not cleaned.empty:
                out[t] = cleaned
    return out


@_cache
def fetch_profile(ticker: str) -> dict:
    """Name / sector / market cap. Best-effort - yfinance's info endpoint is
    the flakiest thing it exposes, so never let a failure here break a page."""
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        return {}
    return {
        "name": info.get("shortName") or info.get("longName") or ticker,
        "sector": info.get("sector", "-"),
        "industry": info.get("industry", "-"),
        "market_cap": info.get("marketCap"),
        "pe": info.get("trailingPE"),
        "beta": info.get("beta"),
    }
