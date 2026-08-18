"""Stock Projector - 10 business day price projections with two engines.

    streamlit run app.py

Nothing in this app is investment advice. Both engines extrapolate historical
behaviour; neither can see news, earnings, or anything else that actually moves
a stock over a two-week window. Treat every number as one input among many.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import (data_loader, engine_ml, engine_stat, holdings, suggestions,
                 watchlist)
from src.config import HORIZON_DAYS, MAX_PRICE, get_palette
from src.tables import actual_plus_forecast_frame, projection_frame
from src.indicators import add_indicators
from src.universe import get_universe

st.set_page_config(page_title="Stock Projector", page_icon="~", layout="wide")


# --------------------------------------------------------------------------
# theme
#
# Charts default to following Streamlit's own theme rather than carrying a
# private toggle. One setting then controls everything - including dataframes,
# menus and widgets, which CSS injection cannot reliably reach.
# --------------------------------------------------------------------------
def detect_theme() -> str:
    try:
        t = getattr(st.context, "theme", None)
        val = getattr(t, "type", None)
        if val in ("light", "dark"):
            return val
    except Exception:
        pass
    return "light"


with st.sidebar:
    st.header("Appearance")
    theme_choice = st.radio(
        "Chart theme", ["Auto", "Light", "Dark"], horizontal=True, index=0,
        help="Auto follows the app theme in the top-right menu > Settings > Theme.",
    )
    _mode = detect_theme() if theme_choice == "Auto" else theme_choice.lower()
    st.caption(f"Charts: {_mode}. To restyle the whole app, use the menu in the "
               "top-right corner > Settings > Theme.")

PAL = get_palette(_mode)


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def projection_chart(hist: pd.DataFrame, stat: dict, ml: dict | None,
                     ticker: str) -> go.Figure:
    """History plus both projections on one price axis. Never two y-scales."""
    tail = hist.tail(60)
    fig = go.Figure()

    # 95% band, then 80% band nested inside it - lightest furthest out
    fig.add_trace(go.Scatter(
        x=list(stat["dates"]) + list(stat["dates"])[::-1],
        y=list(stat["p97_5"]) + list(stat["p2_5"])[::-1],
        fill="toself", fillcolor=PAL["band95"],
        line=dict(width=0), hoverinfo="skip", name="95% range",
        legendgroup="stat", showlegend=True,
    ))
    fig.add_trace(go.Scatter(
        x=list(stat["dates"]) + list(stat["dates"])[::-1],
        y=list(stat["p90"]) + list(stat["p10"])[::-1],
        fill="toself", fillcolor=PAL["band80"],
        line=dict(width=0), hoverinfo="skip", name="80% range",
        legendgroup="stat", showlegend=True,
    ))

    fig.add_trace(go.Scatter(
        x=tail.index, y=tail["Close"], mode="lines", name="Actual",
        line=dict(color=PAL["history"], width=2),
        hovertemplate="%{x|%b %d}<br>$%{y:.2f}<extra>Actual</extra>",
    ))

    # bridge the gap between the last real bar and day 1 of the projection
    bridge_x = [tail.index[-1], stat["dates"][0]]
    fig.add_trace(go.Scatter(
        x=bridge_x, y=[stat["last_price"], stat["median"][0]],
        mode="lines", line=dict(color=PAL["stat"], width=2, dash="dot"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=stat["dates"], y=stat["median"], mode="lines+markers",
        name="Statistical", line=dict(color=PAL["stat"], width=2),
        marker=dict(size=8),
        hovertemplate="%{x|%b %d}<br>$%{y:.2f}<extra>Statistical</extra>",
    ))

    if ml is not None:
        fig.add_trace(go.Scatter(
            x=[tail.index[-1], ml["dates"][0]],
            y=[ml["last_price"], ml["median"][0]],
            mode="lines", line=dict(color=PAL["ml"], width=2, dash="dot"),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=ml["dates"], y=ml["median"], mode="lines+markers",
            name="ML model", line=dict(color=PAL["ml"], width=2),
            marker=dict(size=8),
            hovertemplate="%{x|%b %d}<br>$%{y:.2f}<extra>ML model</extra>",
        ))
        fig.add_annotation(
            x=ml["dates"][-1], y=ml["target"], text=f"${ml['target']:.2f}",
            showarrow=False, xanchor="left", xshift=8,
            font=dict(color=PAL["ml"], size=12),
        )

    fig.add_annotation(
        x=stat["dates"][-1], y=stat["target"], text=f"${stat['target']:.2f}",
        showarrow=False, xanchor="left", xshift=8,
        font=dict(color=PAL["stat"], size=12),
    )
    fig.add_hline(y=stat["last_price"], line=dict(color=PAL["grid"], width=1, dash="dash"))

    fig.update_layout(
        height=470, hovermode="x unified",
        plot_bgcolor=PAL["surface"], paper_bgcolor=PAL["surface"],
        font=dict(color=PAL["ink"], size=13),
        # generous top margin: the legend sits above the plot area rather than
        # floating over the first series, which is what caused the overlap
        margin=dict(l=10, r=84, t=62, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0,
                    bgcolor="rgba(0,0,0,0)", borderwidth=0,
                    font=dict(size=12, color=PAL["muted"])),
    )
    fig.update_xaxes(showgrid=False, linecolor=PAL["grid"],
                     tickfont=dict(color=PAL["muted"]))
    fig.update_yaxes(gridcolor=PAL["grid"], zeroline=False, title="Price ($)",
                     tickprefix="$", tickfont=dict(color=PAL["muted"]),
                     title_font=dict(color=PAL["muted"]))
    return fig


def allocation_chart(pf: pd.DataFrame) -> go.Figure:
    """Portfolio weights as a ranked bar. Deliberately not a pie chart - people
    compare bar lengths accurately and pie slice angles badly, and concentration
    is exactly the thing you need to read accurately here."""
    d = pf.dropna(subset=["weight"]).sort_values("weight")
    fig = go.Figure(go.Bar(
        x=(d["weight"] * 100).round(2), y=d["ticker"], orientation="h",
        marker=dict(color=PAL["stat"], line=dict(width=0)),
        text=[f"{w*100:.1f}%" for w in d["weight"]], textposition="outside",
        textfont=dict(color=PAL["muted"], size=12),
        customdata=d["value"],
        hovertemplate="%{y}: %{x:.2f}% of portfolio<br>$%{customdata:,.2f}<extra></extra>",
    ))
    top = float((d["weight"] * 100).max()) if not d.empty else 100.0
    fig.update_layout(
        height=max(240, 34 * len(d) + 60),
        plot_bgcolor=PAL["surface"], paper_bgcolor=PAL["surface"],
        font=dict(color=PAL["ink"], size=13),
        margin=dict(l=10, r=56, t=16, b=12), showlegend=False,
        xaxis=dict(range=[0, top * 1.18]),
    )
    fig.update_xaxes(gridcolor=PAL["grid"], zeroline=False, ticksuffix="%",
                     tickfont=dict(color=PAL["muted"]))
    fig.update_yaxes(showgrid=False, tickfont=dict(color=PAL["muted"]))
    return fig


def score_breakdown_chart(components: dict) -> go.Figure:
    labels = list(components)[::-1]
    values = [components[k] for k in labels]
    fig = go.Figure(go.Bar(
        x=values, y=[l.replace("_", " ").title() for l in labels],
        orientation="h", marker=dict(color=PAL["stat"], line=dict(width=0)),
        text=[f"{v:.0f}" for v in values], textposition="outside",
        hovertemplate="%{y}: %{x:.0f}/100<extra></extra>",
    ))
    fig.update_layout(
        height=300,
        plot_bgcolor=PAL["surface"], paper_bgcolor=PAL["surface"],
        font=dict(color=PAL["ink"], size=13),
        margin=dict(l=10, r=44, t=16, b=12),
        showlegend=False, xaxis=dict(range=[0, 112]),
    )
    fig.update_xaxes(gridcolor=PAL["grid"], zeroline=False)
    fig.update_yaxes(showgrid=False)
    return fig



def forecast_chart(hist: pd.DataFrame, stat: dict, ml: dict | None,
                   ticker: str, n_actual: int = 3) -> go.Figure:
    """Zoomed companion to the history chart: the last few real bars, then
    nothing but the projection. The wide chart above shows context; this one
    shows the forecast at a scale where a 2% move is actually visible."""
    tail = hist.tail(n_actual)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=list(stat["dates"]) + list(stat["dates"])[::-1],
        y=list(stat["p97_5"]) + list(stat["p2_5"])[::-1],
        fill="toself", fillcolor=PAL["band95"],
        line=dict(width=0), hoverinfo="skip", name="95% range", legendgroup="stat",
    ))
    fig.add_trace(go.Scatter(
        x=list(stat["dates"]) + list(stat["dates"])[::-1],
        y=list(stat["p90"]) + list(stat["p10"])[::-1],
        fill="toself", fillcolor=PAL["band80"],
        line=dict(width=0), hoverinfo="skip", name="80% range", legendgroup="stat",
    ))

    fig.add_trace(go.Scatter(
        x=tail.index, y=tail["Close"], mode="lines+markers",
        name=f"Last {n_actual} days",
        line=dict(color=PAL["history"], width=2), marker=dict(size=9),
        hovertemplate="%{x|%b %d}<br>$%{y:.2f}<extra>Actual</extra>",
    ))

    fig.add_trace(go.Scatter(
        x=[tail.index[-1]] + list(stat["dates"]),
        y=[stat["last_price"]] + list(stat["median"]),
        mode="lines+markers", name="Statistical",
        line=dict(color=PAL["stat"], width=2), marker=dict(size=9),
        hovertemplate="%{x|%b %d}<br>$%{y:.2f}<extra>Statistical</extra>",
    ))

    if ml is not None:
        fig.add_trace(go.Scatter(
            x=[tail.index[-1]] + list(ml["dates"]),
            y=[ml["last_price"]] + list(ml["median"]),
            mode="lines+markers", name="ML model",
            line=dict(color=PAL["ml"], width=2), marker=dict(size=9),
            hovertemplate="%{x|%b %d}<br>$%{y:.2f}<extra>ML model</extra>",
        ))
        fig.add_annotation(x=ml["dates"][-1], y=ml["target"],
                           text=f"${ml['target']:.2f}", showarrow=False,
                           xanchor="left", xshift=8,
                           font=dict(color=PAL["ml"], size=12))

    fig.add_annotation(x=stat["dates"][-1], y=stat["target"],
                       text=f"${stat['target']:.2f}", showarrow=False,
                       xanchor="left", xshift=8,
                       font=dict(color=PAL["stat"], size=12))
    fig.add_annotation(x=tail.index[-1], y=stat["last_price"],
                       text=f"${stat['last_price']:.2f}", showarrow=False,
                       xanchor="right", xshift=-8,
                       font=dict(color=PAL["history"], size=12))

    # where the record stops and the guessing starts
    fig.add_vline(x=tail.index[-1], line=dict(color=PAL["grid"], width=1, dash="dash"))
    fig.add_hline(y=stat["last_price"], line=dict(color=PAL["grid"], width=1, dash="dot"))

    fig.update_layout(
        height=400, hovermode="x unified",
        plot_bgcolor=PAL["surface"], paper_bgcolor=PAL["surface"],
        font=dict(color=PAL["ink"], size=13),
        margin=dict(l=10, r=84, t=62, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0,
                    bgcolor="rgba(0,0,0,0)", borderwidth=0,
                    font=dict(size=12, color=PAL["muted"])),
    )
    fig.update_xaxes(showgrid=False, linecolor=PAL["grid"],
                     tickfont=dict(color=PAL["muted"]))
    fig.update_yaxes(gridcolor=PAL["grid"], zeroline=False, title="Price ($)",
                     tickprefix="$", tickfont=dict(color=PAL["muted"]),
                     title_font=dict(color=PAL["muted"]))
    return fig


# --------------------------------------------------------------------------
# projection block (charts + tables), shared by every tab
# --------------------------------------------------------------------------
def render_projection_block(ticker: str, res: dict, key: str) -> None:
    """Main chart, zoomed forecast chart, and the raw tables. Used by every tab
    so the three views never drift apart."""
    stat, ml = res["stat"], res["ml"]

    st.markdown(f"**{ticker} - actual vs {stat['horizon']}-day projection**")
    st.plotly_chart(projection_chart(res["df"], stat, ml, ticker),
                    use_container_width=True, key=f"{key}_hist")

    st.markdown(f"**{ticker} - forecast detail** "
                f"(last 3 days + {stat['horizon']} projected)")
    st.plotly_chart(forecast_chart(res["df"], stat, ml, ticker),
                    use_container_width=True, key=f"{key}_fc")

    with st.expander("Projection data table", expanded=False):
        combined = actual_plus_forecast_frame(res["df"], stat, ml)
        st.markdown("**Last 3 actual days + projection**")
        st.dataframe(
            combined, hide_index=True, use_container_width=True,
            column_config={
                "Close / median": st.column_config.NumberColumn(format="$%.2f"),
                "Low (p10)": st.column_config.NumberColumn(format="$%.2f"),
                "High (p90)": st.column_config.NumberColumn(format="$%.2f"),
                "ML median": st.column_config.NumberColumn(format="$%.2f"),
                "% vs today": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )
        st.markdown("**Full projection detail**")
        detail = projection_frame(stat, ml)
        st.dataframe(detail, hide_index=True, use_container_width=True)
        st.download_button(
            "Download projection (CSV)",
            detail.to_csv(index=False).encode(),
            file_name=f"{ticker}_projection_{pd.Timestamp.today():%Y%m%d}.csv",
            mime="text/csv", key=f"{key}_dl",
        )


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def analyse(ticker: str, horizon: int, run_ml: bool):
    df = data_loader.fetch_history(ticker)
    if df.empty or len(df) < 120:
        return None
    feat = add_indicators(df)
    stat = engine_stat.project(df, horizon=horizon)
    ml = engine_ml.project(feat, horizon=horizon) if run_ml else None
    return {"df": df, "feat": feat, "stat": stat, "ml": ml}


def pct(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x*100:+.2f}%"


def render_rating(rating: str) -> str:
    return f":{'green' if 'Buy' in rating else 'gray' if rating=='Hold' else 'red'}[{rating}]"


# --------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    horizon = st.slider("Projection horizon (business days)", 1, 10, HORIZON_DAYS)
    run_ml = st.toggle("Run ML engine", value=True,
                       help="Turn off for much faster scans. The statistical engine still runs.")
    price_cap = st.number_input("Suggestions price cap ($)", 10.0, 2000.0, MAX_PRICE, 25.0)
    scan_size = st.slider("Universe size to scan", 25, len(get_universe()), 120, 25,
                          help="Fewer tickers = faster scan. Names are sampled from the full list.")
    st.divider()
    if st.button("Clear data cache"):
        st.cache_data.clear()
        st.success("Cache cleared.")
    st.caption("Data: Yahoo Finance via yfinance. Educational tool, not investment advice.")

st.title("Stock Projector")
st.caption(f"Projecting {horizon} business days forward with two independent engines.")

tab_sugg, tab_watch, tab_hold, tab_deep, tab_about = st.tabs(
    ["Stock Suggestions", "My Watchlist", "My Holdings", "Deep Dive", "How it works"]
)

# --------------------------------------------------------------------------
# TAB 1 - Suggestions
# --------------------------------------------------------------------------
with tab_sugg:
    st.subheader(f"Strong Buy candidates under ${price_cap:,.0f}")
    left, right = st.columns([3, 1])
    with right:
        go_scan = st.button("Run scan", type="primary", use_container_width=True)
    with left:
        st.caption(
            "Scans a liquid universe, drops anything above the price cap, then ranks "
            "on projected return, engine agreement, trend, momentum, RSI, MACD and volume."
        )

    if go_scan:
        tickers = get_universe()[:scan_size]
        bar = st.progress(0.0, text="Downloading price history...")
        data = data_loader.fetch_many(tuple(tickers))
        bar.progress(0.35, text=f"Scoring {len(data)} tickers...")

        import src.config as cfg
        original_cap = cfg.MAX_PRICE
        cfg.MAX_PRICE = price_cap
        suggestions.MAX_PRICE = price_cap
        try:
            def on_progress(frac, tkr):
                bar.progress(0.35 + 0.65 * frac, text=f"Scoring {tkr}...")
            table = suggestions.scan(data, run_ml=run_ml, horizon=horizon, progress=on_progress)
        finally:
            cfg.MAX_PRICE = original_cap
            suggestions.MAX_PRICE = original_cap
        bar.empty()
        st.session_state["scan_table"] = table
        st.session_state["scan_data"] = data

    table = st.session_state.get("scan_table")
    if table is None:
        st.info("Press **Run scan** to screen the universe. First run takes 1-3 minutes with the ML engine on.")
    elif table.empty:
        st.warning("Nothing passed the filters. Try raising the price cap or the universe size.")
    else:
        strong = table[table["rating"] == "Strong Buy"]
        buys = table[table["rating"] == "Buy"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Scanned", len(table))
        c2.metric("Strong Buy", len(strong))
        c3.metric("Buy", len(buys))
        c4.metric("Median projected return", pct(table["stat_return"].median()))

        show = table.head(30)[[
            "rank", "ticker", "price", "score", "rating",
            "stat_target", "stat_return", "ml_target", "ml_return",
            "prob_up", "low_95", "high_95", "rsi", "mom_20", "atr_pct",
        ]]
        st.dataframe(
            show, hide_index=True, use_container_width=True,
            column_config={
                "rank": st.column_config.NumberColumn("#", width="small"),
                "ticker": "Ticker",
                "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                "rating": "Rating",
                "stat_target": st.column_config.NumberColumn("Stat target", format="$%.2f"),
                "stat_return": st.column_config.NumberColumn("Stat proj.", format="%.2f%%"),
                "ml_target": st.column_config.NumberColumn("ML target", format="$%.2f"),
                "ml_return": st.column_config.NumberColumn("ML proj.", format="%.2f%%"),
                "prob_up": st.column_config.NumberColumn("P(up)", format="%.0f%%"),
                "low_95": st.column_config.NumberColumn("95% low", format="$%.2f"),
                "high_95": st.column_config.NumberColumn("95% high", format="$%.2f"),
                "rsi": st.column_config.NumberColumn("RSI", format="%.0f"),
                "mom_20": st.column_config.NumberColumn("20d mom.", format="%.2f%%"),
                "atr_pct": st.column_config.NumberColumn("ATR", format="%.2f%%"),
            },
        )
        st.caption("Percentage columns are shown as decimals scaled by Streamlit; hover any row for detail.")

        pick = st.selectbox("Inspect a candidate", table["ticker"].head(30).tolist())
        if pick:
            row = table[table["ticker"] == pick].iloc[0]
            a, b = st.columns([2, 1])
            with b:
                st.markdown("**Score components** (0-100 each)")
                st.plotly_chart(score_breakdown_chart(row["components"]), use_container_width=True)
                if st.button(f"Add {pick} to watchlist", use_container_width=True):
                    watchlist.add(pick)
                    st.success(f"{pick} added.")
            with a:
                res = analyse(pick, horizon, run_ml)
                if res and res["stat"]:
                    render_projection_block(pick, res, key=f"sugg_{pick}")

        st.download_button(
            "Download full results (CSV)",
            table.drop(columns=["components"]).to_csv(index=False).encode(),
            file_name=f"suggestions_{pd.Timestamp.today():%Y%m%d}.csv",
            mime="text/csv",
        )

# --------------------------------------------------------------------------
# TAB 2 - Watchlist
# --------------------------------------------------------------------------
with tab_watch:
    st.subheader("My Watchlist")
    tickers = watchlist.load()

    c1, c2 = st.columns([3, 1])
    with c1:
        new_ticker = st.text_input("Add ticker", placeholder="e.g. NVDA", label_visibility="collapsed")
    with c2:
        if st.button("Add", use_container_width=True) and new_ticker:
            watchlist.add(new_ticker)
            st.rerun()

    if not tickers:
        st.info("Watchlist is empty. Add a ticker above.")
    else:
        rows = []
        wl_data: dict[str, pd.DataFrame] = {}
        wl_projections: list[pd.DataFrame] = []
        prog = st.progress(0.0, text="Analysing watchlist...")
        for i, t in enumerate(tickers):
            res = analyse(t, horizon, run_ml)
            prog.progress((i + 1) / len(tickers), text=f"Analysing {t}...")
            if not res or not res["stat"]:
                continue
            s, m = res["stat"], res["ml"]
            wl_data[t] = res["df"]
            proj = projection_frame(s, m)
            proj.insert(0, "Ticker", t)
            wl_projections.append(proj)
            last = res["feat"].iloc[-1]
            score = suggestions.score_ticker(t, res["df"], run_ml=run_ml, horizon=horizon)
            rows.append({
                "ticker": t, "price": s["last_price"],
                "stat_target": s["target"], "stat_return": s["expected_return"],
                "ml_target": m["target"] if m else np.nan,
                "ml_return": m["expected_return"] if m else np.nan,
                "prob_up": s["prob_up"],
                "low_95": s["low_95"], "high_95": s["high_95"],
                "rsi": float(last.get("rsi_14", np.nan)),
                "rating": score["rating"] if score else "-",
            })
        prog.empty()
        st.session_state["wl_data_cache"] = wl_data

        if rows:
            wdf = pd.DataFrame(rows)
            st.dataframe(
                wdf, hide_index=True, use_container_width=True,
                column_config={
                    "ticker": "Ticker",
                    "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                    "stat_target": st.column_config.NumberColumn("Stat target", format="$%.2f"),
                    "stat_return": st.column_config.NumberColumn("Stat %", format="%.2f%%"),
                    "ml_target": st.column_config.NumberColumn("ML target", format="$%.2f"),
                    "ml_return": st.column_config.NumberColumn("ML %", format="%.2f%%"),
                    "prob_up": st.column_config.NumberColumn("P(up)", format="%.0f%%"),
                    "low_95": st.column_config.NumberColumn("95% low", format="$%.2f"),
                    "high_95": st.column_config.NumberColumn("95% high", format="$%.2f"),
                    "rsi": st.column_config.NumberColumn("RSI", format="%.0f"),
                    "rating": "Rating",
                },
            )
            with st.expander("Raw projection data - every watchlist ticker, day by day"):
                allproj = pd.concat(wl_projections, ignore_index=True)
                pick_t = st.multiselect("Filter tickers", wdf["ticker"].tolist(),
                                        default=wdf["ticker"].tolist(), key="wl_proj_filter")
                shown = allproj[allproj["Ticker"].isin(pick_t)]
                st.dataframe(shown, hide_index=True, use_container_width=True, height=340)
                st.download_button(
                    "Download all watchlist projections (CSV)",
                    allproj.to_csv(index=False).encode(),
                    file_name=f"watchlist_projections_{pd.Timestamp.today():%Y%m%d}.csv",
                    mime="text/csv", key="wl_proj_dl",
                )

            sel = st.selectbox("Chart a holding", wdf["ticker"].tolist())
            if sel:
                res = analyse(sel, horizon, run_ml)
                if res and res["stat"]:
                    render_projection_block(sel, res, key=f"watch_{sel}")

        drop = st.selectbox("Remove ticker", ["-"] + tickers)
        if drop != "-" and st.button(f"Remove {drop}"):
            watchlist.remove(drop)
            st.rerun()

    # ----------------------------------------------------------------------
    # Prospective watchlist
    # ----------------------------------------------------------------------
    st.divider()
    st.subheader("Prospective watchlist")
    st.caption(
        "Names absent from both your watchlist and your holdings, ranked against "
        "what you already own. Correlation is measured on 120 days of daily "
        "returns; if you have holdings entered, the basket is weighted by "
        "position size rather than equal-weighted."
    )

    pc1, pc2, pc3 = st.columns([2, 2, 1])
    with pc1:
        mode = st.radio(
            "Ranking mode", ["Top scorers", "Similar", "Diversifiers"],
            horizontal=True, key="pw_mode",
            help=("Top scorers ignores your holdings entirely. Similar favours names "
                  "that move like what you own. Diversifiers favours names that do not."),
        )
    with pc2:
        n_show = st.slider("How many", 5, 25, 10, key="pw_n")
    with pc3:
        find = st.button("Find candidates", type="primary", use_container_width=True)

    if find:
        pool_tickers = [t for t in get_universe()[:scan_size]]
        bar2 = st.progress(0.0, text="Downloading candidates...")
        pool_data = st.session_state.get("scan_data") or {}
        missing = tuple(t for t in pool_tickers if t not in pool_data)
        if missing:
            pool_data = {**pool_data, **data_loader.fetch_many(missing)}
        bar2.progress(0.4, text="Scoring candidates...")

        import src.config as cfg
        original_cap = cfg.MAX_PRICE
        cfg.MAX_PRICE = price_cap
        suggestions.MAX_PRICE = price_cap
        try:
            cand_table = suggestions.scan(
                {t: d for t, d in pool_data.items() if t in set(pool_tickers)},
                run_ml=run_ml, horizon=horizon,
                progress=lambda f, tk: bar2.progress(0.4 + 0.6 * f, text=f"Scoring {tk}..."),
            )
        finally:
            cfg.MAX_PRICE = original_cap
            suggestions.MAX_PRICE = original_cap
        bar2.empty()
        st.session_state["pw_table"] = cand_table
        st.session_state["pw_data"] = pool_data
        st.session_state["scan_data"] = pool_data

    cand_table = st.session_state.get("pw_table")
    if cand_table is None:
        st.info("Press **Find candidates** to build a prospective list from the screening universe.")
    elif cand_table.empty:
        st.warning("No candidates cleared the filters. Try a larger universe or a higher price cap.")
    else:
        wl_frames = dict(st.session_state.get("wl_data_cache", {}))
        wl_frames.update(st.session_state.get("hold_data_cache", {}))
        # you cannot be "suggested" something you already own
        owned = sorted(set(watchlist.load()) | set(holdings.tickers()))
        picks = suggestions.suggest_for_watchlist(
            cand_table, owned,
            candidate_data=st.session_state.get("pw_data"),
            watchlist_data=wl_frames or None,
            mode=mode, n=n_show,
            weights=st.session_state.get("hold_weights") or None,
        )
        if picks.empty:
            st.warning("Everything that scored well is already on your watchlist.")
        else:
            cols = ["pick", "ticker", "price", "score", "rating", "stat_return",
                    "ml_return", "prob_up", "correlation"]
            st.dataframe(
                picks[cols], hide_index=True, use_container_width=True,
                column_config={
                    "pick": st.column_config.NumberColumn("#", width="small"),
                    "ticker": "Ticker",
                    "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                    "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                    "rating": "Rating",
                    "stat_return": st.column_config.NumberColumn("Stat proj.", format="%.2f%%"),
                    "ml_return": st.column_config.NumberColumn("ML proj.", format="%.2f%%"),
                    "prob_up": st.column_config.NumberColumn("P(up)", format="%.0f%%"),
                    "correlation": st.column_config.NumberColumn(
                        "Corr. to watchlist", format="%.2f",
                        help="1.0 moves in lockstep with what you own; 0.0 moves independently."),
                },
            )

            ac1, ac2 = st.columns([3, 1])
            with ac1:
                to_add = st.multiselect("Add to watchlist", picks["ticker"].tolist(), key="pw_add")
            with ac2:
                if st.button("Add selected", use_container_width=True) and to_add:
                    for t in to_add:
                        watchlist.add(t)
                    st.success(f"Added {', '.join(to_add)}.")
                    st.rerun()

            peek = st.selectbox("Preview a candidate", ["-"] + picks["ticker"].tolist(), key="pw_peek")
            if peek != "-":
                pres = analyse(peek, horizon, run_ml)
                if pres and pres["stat"]:
                    render_projection_block(peek, pres, key=f"pw_{peek}")

            st.download_button(
                "Download prospective list (CSV)",
                picks.drop(columns=["components"]).to_csv(index=False).encode(),
                file_name=f"prospective_watchlist_{pd.Timestamp.today():%Y%m%d}.csv",
                mime="text/csv", key="pw_dl",
            )

# --------------------------------------------------------------------------
# TAB 3 - Holdings
# --------------------------------------------------------------------------
with tab_hold:
    st.subheader("My Holdings")
    st.caption(
        "What you actually own, as opposed to what you are watching. Holdings "
        "drive three things: portfolio-level projections, the correlation "
        "baseline used to judge diversifiers, and exclusion from suggestions."
    )

    current = holdings.load()
    editor_seed = pd.DataFrame(current) if current else pd.DataFrame(
        [{"ticker": "", "shares": 0.0, "cost_basis": 0.0, "note": ""}]
    )

    st.markdown("**Enter positions**")
    st.caption("Add rows with the + at the bottom. Set shares to 0 to delete a row. "
               "Cost basis is your average price paid per share.")
    edited = st.data_editor(
        editor_seed, num_rows="dynamic", use_container_width=True, hide_index=True,
        key="holdings_editor",
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", required=False, width="small"),
            "shares": st.column_config.NumberColumn("Shares", min_value=0.0, step=1.0, format="%.4f"),
            "cost_basis": st.column_config.NumberColumn("Avg cost / share", min_value=0.0, step=0.01, format="$%.2f"),
            "note": st.column_config.TextColumn("Note (optional)"),
        },
    )

    hc1, hc2, hc3 = st.columns([1, 1, 3])
    with hc1:
        if st.button("Save holdings", type="primary", use_container_width=True):
            holdings.save(edited.to_dict("records"))
            st.success("Saved.")
            st.rerun()
    with hc2:
        if st.button("Clear all", use_container_width=True):
            holdings.save([])
            st.rerun()
    with hc3:
        st.caption("Duplicate tickers are merged into a share-weighted average cost.")

    rows = holdings.load()
    if not rows:
        st.info("No positions saved yet. Add a row above, then press **Save holdings**.")
        st.session_state["hold_data_cache"] = {}
        st.session_state["hold_weights"] = {}
    else:
        analyses: dict[str, dict] = {}
        hold_frames: dict[str, pd.DataFrame] = {}
        hp = st.progress(0.0, text="Valuing portfolio...")
        for i, r in enumerate(rows):
            t = r["ticker"]
            res = analyse(t, horizon, run_ml)
            hp.progress((i + 1) / len(rows), text=f"Valuing {t}...")
            if res and res["stat"]:
                analyses[t] = res
                hold_frames[t] = res["df"]
        hp.empty()

        pf = holdings.build_portfolio(rows, analyses)
        totals = holdings.portfolio_totals(pf)
        st.session_state["hold_data_cache"] = hold_frames
        st.session_state["hold_weights"] = holdings.value_weights(pf)

        missing = [r["ticker"] for r in rows if r["ticker"] not in analyses]
        if missing:
            st.warning(
                "No price data for: " + ", ".join(missing) +
                ". Those rows are still listed below but excluded from totals - "
                "check the ticker spelling."
            )

        m = st.columns(5)
        m[0].metric("Portfolio value", f"${totals['value']:,.2f}")
        m[1].metric("Total cost", f"${totals['invested']:,.2f}")
        m[2].metric("Unrealised P/L", f"${totals['pl']:,.2f}",
                    pct(totals["pl_pct"]) if np.isfinite(totals["pl_pct"]) else None)
        m[3].metric(f"Projected in {horizon}d", f"${totals['proj_value']:,.2f}",
                    pct(totals["proj_pct"]) if np.isfinite(totals["proj_pct"]) else None)
        m[4].metric("Positions", f"{totals['positions']}")

        st.caption(
            f"95% range for the portfolio in {horizon} business days: "
            f"${totals['low_95']:,.0f} to ${totals['high_95']:,.0f}. "
            "That spread, not the single projected figure, is the honest summary."
        )

        st.markdown("**Positions**")
        st.dataframe(
            pf.drop(columns=["invested"]), hide_index=True, use_container_width=True,
            column_config={
                "ticker": "Ticker",
                "shares": st.column_config.NumberColumn("Shares", format="%.4f"),
                "cost_basis": st.column_config.NumberColumn("Avg cost", format="$%.2f"),
                "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                "value": st.column_config.NumberColumn("Value", format="$%.2f"),
                "pl": st.column_config.NumberColumn("P/L", format="$%.2f"),
                "pl_pct": st.column_config.NumberColumn("P/L %", format="%.2f%%"),
                "stat_target": st.column_config.NumberColumn("Stat target", format="$%.2f"),
                "stat_return": st.column_config.NumberColumn("Stat %", format="%.2f%%"),
                "ml_target": st.column_config.NumberColumn("ML target", format="$%.2f"),
                "ml_return": st.column_config.NumberColumn("ML %", format="%.2f%%"),
                "proj_value": st.column_config.NumberColumn("Proj. value", format="$%.2f"),
                "proj_change": st.column_config.NumberColumn("Proj. change", format="$%.2f"),
                "prob_up": st.column_config.NumberColumn("P(up)", format="%.0f%%"),
                "low_95": st.column_config.NumberColumn("95% low", format="$%.2f"),
                "high_95": st.column_config.NumberColumn("95% high", format="$%.2f"),
                "weight": st.column_config.NumberColumn("Weight", format="%.2f%%"),
                "note": "Note",
            },
        )

        a1, a2 = st.columns([3, 2])
        with a1:
            st.markdown("**Allocation by position**")
            st.plotly_chart(allocation_chart(pf), use_container_width=True, key="hold_alloc")
        with a2:
            st.markdown("**Concentration**")
            top_w = totals.get("top_weight", np.nan)
            if np.isfinite(top_w):
                if top_w > 0.40:
                    st.warning(
                        f"Your largest position is {top_w:.0%} of the portfolio. "
                        "At that size its moves dominate everything else, and the "
                        "diversifier scoring in the Watchlist tab is measuring "
                        "mostly against that one name."
                    )
                elif top_w > 0.25:
                    st.info(f"Largest position is {top_w:.0%} of the portfolio.")
                else:
                    st.success(f"Largest position is {top_w:.0%} - reasonably spread.")
            st.caption(
                "Weights are by current market value. This is a description of "
                "your portfolio, not a recommendation about how it should look."
            )

        pick_h = st.selectbox("Chart a position", pf["ticker"].tolist(), key="hold_pick")
        if pick_h and pick_h in analyses:
            render_projection_block(pick_h, analyses[pick_h], key=f"hold_{pick_h}")

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download portfolio (CSV)",
                pf.to_csv(index=False).encode(),
                file_name=f"holdings_{pd.Timestamp.today():%Y%m%d}.csv",
                mime="text/csv", key="hold_dl",
            )
        with d2:
            add_all = st.button("Add all holdings to watchlist", use_container_width=True)
            if add_all:
                for t in pf["ticker"]:
                    watchlist.add(t)
                st.success("Added.")

# --------------------------------------------------------------------------
# TAB 4 - Deep dive
# --------------------------------------------------------------------------
with tab_deep:
    st.subheader("Single ticker deep dive")
    tkr = st.text_input("Ticker", value="AAPL").upper().strip()
    if tkr:
        res = analyse(tkr, horizon, run_ml)
        if not res or not res["stat"]:
            st.error(f"Could not build a projection for {tkr}. Check the symbol, or it may lack enough history.")
        else:
            s, m, feat = res["stat"], res["ml"], res["feat"]
            profile = data_loader.fetch_profile(tkr)
            if profile.get("name"):
                st.caption(f"{profile['name']} - {profile.get('sector','-')} / {profile.get('industry','-')}")

            c = st.columns(5)
            c[0].metric("Last price", f"${s['last_price']:.2f}")
            c[1].metric("Statistical target", f"${s['target']:.2f}", pct(s["expected_return"]))
            c[2].metric("ML target", f"${m['target']:.2f}" if m else "-",
                        pct(m["expected_return"]) if m else None)
            c[3].metric("P(higher in 10d)", f"{s['prob_up']:.0%}")
            c[4].metric("Daily volatility", f"{s['daily_vol']*100:.2f}%")

            render_projection_block(tkr, res, key=f"deep_{tkr}")

            if m and s:
                gap = abs(s["expected_return"] - m["expected_return"])
                same_way = np.sign(s["expected_return"]) == np.sign(m["expected_return"])
                if same_way and gap < 0.02:
                    st.success("Both engines agree on direction and magnitude - the strongest signal this app produces.")
                elif same_way:
                    st.info("Engines agree on direction but differ on size. Treat the smaller of the two as the working estimate.")
                else:
                    st.warning("Engines disagree on direction. That disagreement is itself information - the setup is unclear.")

            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Statistical engine internals**")
                st.dataframe(pd.DataFrame({
                    "Component": ["Baseline drift (1y)", "Momentum (20d)", "Mean reversion (SMA50)",
                                  "Blended + shrunk", "Daily volatility", f"{horizon}-day volatility"],
                    "Daily value": [f"{s['drift_components']['base']*100:.3f}%",
                                    f"{s['drift_components']['momentum']*100:.3f}%",
                                    f"{s['drift_components']['reversion']*100:.3f}%",
                                    f"{s['applied_drift']*100:.3f}%",
                                    f"{s['daily_vol']*100:.2f}%",
                                    f"{s['horizon_vol']*100:.2f}%"],
                }), hide_index=True, use_container_width=True)
            with d2:
                st.markdown("**ML engine diagnostics**")
                if m:
                    r2 = m["cv_r2"]
                    st.dataframe(pd.DataFrame({
                        "Metric": ["Walk-forward R^2", "Directional hit rate", "Training rows", "Residual sd"],
                        "Value": [f"{r2:.3f}", f"{m['hit_rate']:.1%}", f"{m['n_train']:,}", f"{m['resid_std']:.3f}"],
                    }), hide_index=True, use_container_width=True)
                    if not np.isfinite(r2) or r2 < 0:
                        st.caption(
                            "Negative R^2 means the model does worse than simply guessing the average. "
                            "That is the normal result for 10-day equity returns and is worth trusting - "
                            "lean on the statistical engine here."
                        )
                    if m["importances"]:
                        st.caption("Top features: " + ", ".join(list(m["importances"])[:5]))
                else:
                    st.caption("ML engine disabled or insufficient history.")

            with st.expander("Recent indicator values"):
                cols = ["Close", "rsi_14", "macd_hist", "sma_20", "sma_50", "sma_200",
                        "atr_pct", "bb_pct", "vol_ratio", "mom_20"]
                st.dataframe(feat[cols].tail(15).iloc[::-1].round(4), use_container_width=True)

            if st.button(f"Add {tkr} to watchlist"):
                watchlist.add(tkr)
                st.success(f"{tkr} added to your watchlist.")

# --------------------------------------------------------------------------
# TAB 5 - About
# --------------------------------------------------------------------------
with tab_about:
    st.subheader("How it works")
    st.markdown(f"""
**Statistical engine.** Takes the stock's own log returns, estimates daily
volatility with an EWMA (recent days weighted more heavily), and builds a drift
term from three disagreeing views: baseline one-year drift, 20-day momentum, and
mean reversion toward the 50-day moving average. That blend is then shrunk to
{int(engine_stat.DRIFT_SHRINKAGE*100)}% of its size and hard-capped at
{engine_stat.MAX_DAILY_DRIFT*100:.1f}%/day, because estimated drift is mostly noise
at this sample size. It runs {engine_stat.N_SIMULATIONS:,} Monte Carlo paths with
Student-t shocks (df={engine_stat.STUDENT_T_DF}) so the bands respect fat tails.
Output is a distribution, which is why you get confidence bands rather than a
single number.

**ML engine.** A gradient-boosting regressor over 17 technical features,
predicting the forward {horizon}-day log return. Scored with `TimeSeriesSplit`
using a gap equal to the horizon, so the model is never evaluated on data that
overlaps its training window. The confidence band comes from out-of-fold residual
spread, not from the model's own confidence.

**Why both.** They fail differently. The statistical engine cannot discover a
pattern you did not code; the ML engine can, but it also cheerfully memorises
noise. When they agree, that is meaningful. When they disagree, the setup is
ambiguous and the app says so rather than averaging the disagreement away.

**Holdings vs watchlist.** Separate on purpose. A watchlist is "things I am
interested in"; holdings are "things I own." Holdings do three extra jobs: they
roll up into a portfolio-level projection with its own 95% range, they are
excluded from suggestions (you cannot be recommended something you already
own), and they define the correlation baseline. When holdings exist that
baseline is weighted by position size rather than equal-weighted - a portfolio
that is 70% one stock is not diversified just because it holds five names, and
an equal-weight basket would hide precisely that.

**Score.** Seven components, each normalised to 0-100, weighted:
{", ".join(f"{k} {int(v*100)}%" for k, v in suggestions.WEIGHTS.items())}.
A candidate can never be labelled Strong Buy while either engine projects a
decline, regardless of how good the technical components look.
""")
    st.warning(
        "This is an educational tool, not investment advice, and I am not a financial "
        "advisor. Ten-day equity moves are dominated by earnings, news and macro "
        "surprises that no historical model can see coming. Backtested scores routinely "
        "fail to survive live markets. Do your own research and never risk money you "
        "cannot afford to lose."
    )
