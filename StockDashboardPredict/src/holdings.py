"""Holdings persistence and portfolio maths.

A holding is one position: ticker, share count, average cost per share, and an
optional note. Stored as JSON next to the watchlist so it survives restarts.

Deliberately separate from the watchlist. A watchlist is "things I am
interested in"; holdings are "things I own." They answer different questions
and the screener treats them differently - you cannot be suggested a stock you
already hold, and your holdings define the correlation baseline that decides
whether a candidate is a diversifier.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HOLDINGS_FILE = DATA_DIR / "holdings.json"

FIELDS = ("ticker", "shares", "cost_basis", "note")


def _ensure() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not HOLDINGS_FILE.exists():
        HOLDINGS_FILE.write_text("[]")


def load() -> list[dict]:
    _ensure()
    try:
        raw = json.loads(HOLDINGS_FILE.read_text())
    except Exception:
        return []
    out = []
    for row in raw if isinstance(raw, list) else []:
        try:
            t = str(row.get("ticker", "")).upper().strip()
            if not t:
                continue
            out.append({
                "ticker": t,
                "shares": float(row.get("shares") or 0.0),
                "cost_basis": float(row.get("cost_basis") or 0.0),
                "note": str(row.get("note") or ""),
            })
        except (TypeError, ValueError):
            continue
    return out


def save(rows: list[dict]) -> None:
    _ensure()
    clean: dict[str, dict] = {}
    for row in rows:
        t = str(row.get("ticker", "")).upper().strip()
        if not t:
            continue
        try:
            shares = float(row.get("shares") or 0.0)
            cost = float(row.get("cost_basis") or 0.0)
        except (TypeError, ValueError):
            continue
        if shares <= 0:
            continue  # a zero-share position is a deletion, not a holding
        if t in clean:
            # merge duplicates into a share-weighted average cost
            prev = clean[t]
            total = prev["shares"] + shares
            cost = (prev["shares"] * prev["cost_basis"] + shares * cost) / total
            shares = total
        clean[t] = {"ticker": t, "shares": shares, "cost_basis": cost,
                    "note": str(row.get("note") or "")}
    HOLDINGS_FILE.write_text(json.dumps(sorted(clean.values(), key=lambda r: r["ticker"]), indent=2))


def add(ticker: str, shares: float, cost_basis: float, note: str = "") -> list[dict]:
    rows = load()
    rows.append({"ticker": ticker, "shares": shares, "cost_basis": cost_basis, "note": note})
    save(rows)
    return load()


def remove(ticker: str) -> list[dict]:
    save([r for r in load() if r["ticker"] != str(ticker).upper().strip()])
    return load()


def tickers() -> list[str]:
    return [r["ticker"] for r in load()]


def build_portfolio(rows: list[dict], analyses: dict[str, dict]) -> pd.DataFrame:
    """Join holdings against live prices and projections.

    `analyses` maps ticker -> {"stat": ..., "ml": ...}. Missing entries are
    tolerated: the position still shows with blank projection columns rather
    than vanishing from the table, because a silently shorter portfolio is far
    more dangerous than a row with gaps.
    """
    out = []
    for r in rows:
        t = r["ticker"]
        a = analyses.get(t) or {}
        stat, ml = a.get("stat"), a.get("ml")
        price = float(stat["last_price"]) if stat else np.nan
        shares, cost = r["shares"], r["cost_basis"]

        value = price * shares if np.isfinite(price) else np.nan
        invested = cost * shares
        pl = value - invested if np.isfinite(value) else np.nan
        pl_pct = (pl / invested) if invested > 0 and np.isfinite(pl) else np.nan

        stat_target = float(stat["target"]) if stat else np.nan
        ml_target = float(ml["target"]) if ml else np.nan
        proj_value = stat_target * shares if np.isfinite(stat_target) else np.nan
        proj_change = proj_value - value if np.isfinite(proj_value) and np.isfinite(value) else np.nan

        out.append({
            "ticker": t,
            "shares": shares,
            "cost_basis": cost,
            "price": price,
            "value": value,
            "invested": invested,
            "pl": pl,
            "pl_pct": pl_pct,
            "stat_target": stat_target,
            "stat_return": float(stat["expected_return"]) if stat else np.nan,
            "ml_target": ml_target,
            "ml_return": float(ml["expected_return"]) if ml else np.nan,
            "proj_value": proj_value,
            "proj_change": proj_change,
            "prob_up": float(stat["prob_up"]) if stat else np.nan,
            "low_95": float(stat["low_95"]) * shares if stat else np.nan,
            "high_95": float(stat["high_95"]) * shares if stat else np.nan,
            "note": r.get("note", ""),
        })

    df = pd.DataFrame(out)
    if df.empty:
        return df
    total = df["value"].sum(skipna=True)
    df["weight"] = df["value"] / total if total and np.isfinite(total) and total > 0 else np.nan
    return df.sort_values("value", ascending=False, na_position="last").reset_index(drop=True)


def portfolio_totals(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        return {}
    value = float(df["value"].sum(skipna=True))
    invested = float(df["invested"].sum(skipna=True))
    proj = float(df["proj_value"].sum(skipna=True))
    priced = df["value"].notna().sum()
    return {
        "value": value,
        "invested": invested,
        "pl": value - invested,
        "pl_pct": (value - invested) / invested if invested > 0 else np.nan,
        "proj_value": proj,
        "proj_change": proj - value,
        "proj_pct": (proj - value) / value if value > 0 else np.nan,
        "positions": int(len(df)),
        "priced": int(priced),
        "top_weight": float(df["weight"].max()) if "weight" in df else np.nan,
        "low_95": float(df["low_95"].sum(skipna=True)),
        "high_95": float(df["high_95"].sum(skipna=True)),
    }


def value_weights(df: pd.DataFrame) -> dict[str, float]:
    """Ticker -> portfolio weight, for weighting the correlation basket."""
    if df is None or df.empty or "weight" not in df:
        return {}
    return {r["ticker"]: float(r["weight"])
            for _, r in df.iterrows() if np.isfinite(r.get("weight", np.nan))}
