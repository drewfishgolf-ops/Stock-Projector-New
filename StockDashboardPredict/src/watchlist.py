"""Watchlist persistence. Plain JSON on disk - survives app restarts, no DB."""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WATCHLIST_FILE = DATA_DIR / "watchlist.json"
DEFAULT = ["AAPL", "MSFT", "AMD", "F", "PFE", "KO"]


def _ensure() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not WATCHLIST_FILE.exists():
        WATCHLIST_FILE.write_text(json.dumps(DEFAULT, indent=2))


def load() -> list[str]:
    _ensure()
    try:
        data = json.loads(WATCHLIST_FILE.read_text())
        return [str(t).upper() for t in data if str(t).strip()]
    except Exception:
        return list(DEFAULT)


def save(tickers: list[str]) -> None:
    _ensure()
    clean = sorted(dict.fromkeys(t.upper().strip() for t in tickers if t.strip()))
    WATCHLIST_FILE.write_text(json.dumps(clean, indent=2))


def add(ticker: str) -> list[str]:
    tickers = load()
    t = ticker.upper().strip()
    if t and t not in tickers:
        tickers.append(t)
        save(tickers)
    return load()


def remove(ticker: str) -> list[str]:
    tickers = [t for t in load() if t != ticker.upper().strip()]
    save(tickers)
    return load()
