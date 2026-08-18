"""Projection data tables. Kept out of app.py so they can be unit tested
without a Streamlit runtime."""

from __future__ import annotations

import numpy as np
import pandas as pd


def projection_frame(stat: dict, ml: dict | None) -> pd.DataFrame:
    """Day-by-day forecast numbers behind the charts."""
    p0 = stat["last_price"]
    data = {
        "Date": pd.to_datetime(stat["dates"]).strftime("%Y-%m-%d"),
        "Day": range(1, stat["horizon"] + 1),
        "Stat median": np.round(stat["median"], 2),
        "Stat % vs today": np.round((stat["median"] / p0 - 1) * 100, 2),
        "Stat p10": np.round(stat["p10"], 2),
        "Stat p90": np.round(stat["p90"], 2),
        "Stat p2.5": np.round(stat["p2_5"], 2),
        "Stat p97.5": np.round(stat["p97_5"], 2),
    }
    if ml is not None:
        data["ML median"] = np.round(ml["median"], 2)
        data["ML % vs today"] = np.round((ml["median"] / p0 - 1) * 100, 2)
        data["ML p10"] = np.round(ml["p10"], 2)
        data["ML p90"] = np.round(ml["p90"], 2)
        data["Engine spread"] = np.round(stat["median"] - ml["median"], 2)
    return pd.DataFrame(data)


def actual_plus_forecast_frame(hist: pd.DataFrame, stat: dict, ml: dict | None,
                               n_actual: int = 3) -> pd.DataFrame:
    """Recent actual closes and the projection in one continuous table, so the
    handoff from record to forecast is visible in the raw numbers."""
    tail = hist.tail(n_actual)
    rows = [{
        "Date": d.strftime("%Y-%m-%d"), "Type": "Actual",
        "Close / median": round(float(c), 2),
        "Low (p10)": np.nan, "High (p90)": np.nan,
        "ML median": np.nan, "% vs today": round(float(c) / stat["last_price"] * 100 - 100, 2),
    } for d, c in tail["Close"].items()]

    for i in range(stat["horizon"]):
        rows.append({
            "Date": pd.Timestamp(stat["dates"][i]).strftime("%Y-%m-%d"),
            "Type": "Projected",
            "Close / median": round(float(stat["median"][i]), 2),
            "Low (p10)": round(float(stat["p10"][i]), 2),
            "High (p90)": round(float(stat["p90"][i]), 2),
            "ML median": round(float(ml["median"][i]), 2) if ml is not None else np.nan,
            "% vs today": round(float(stat["median"][i]) / stat["last_price"] * 100 - 100, 2),
        })
    return pd.DataFrame(rows)
