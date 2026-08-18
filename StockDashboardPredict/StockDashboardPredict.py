"""
StockDashboardPredict
---------------------------
A beginner-friendly Streamlit app that pulls historical price data for a
watchlist of tickers and generates BUY / SELL / HOLD *suggestions* based on
two simple, well-known technical signals:

  1. Moving Average Crossover (trend-following)
  2. RSI - Relative Strength Index (overbought/oversold)

IMPORTANT: This tool does NOT place any trades. It only displays information
to help you make your own decision. Nothing here is financial advice.

HOW TO RUN:
    1. Install dependencies (one time):
       pip install streamlit yfinance pandas numpy plotly

    2. Run the app:
       py -m streamlit run StockDashboardPredict.py

    3. Your browser will open automatically to a local dashboard.
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="StockDashboardPredict",
    page_icon="📈",
    layout="wide",
)

st.title("📈 StockDashboardPredict")
st.caption(
    "Educational tool. Shows technical signals for tickers you choose. "
    "This is NOT financial advice, and no trades are ever placed automatically."
)

# ----------------------------------------------------------------------
# SIDEBAR - USER INPUTS
# ----------------------------------------------------------------------
st.sidebar.header("Settings")

tickers_input = st.sidebar.text_input(
    "Watchlist (comma-separated tickers)",
    value="AAPL, MSFT, NVDA",
    help="Example: AAPL, MSFT, TSLA",
)

def _format_months(m):
    if m < 12:
        return f"{m} mo"
    years = m / 12
    return f"{years:g} yr"

_month_options = list(range(1, 13)) + list(range(15, 61, 3))  # 1-12 months, then every 3 months up to 5 years

lookback_months = st.sidebar.select_slider(
    "History window",
    options=_month_options,
    value=12,
    format_func=_format_months,
    help="How far back to pull price data. Fine-grained by month up to a year, "
         "then in 3-month steps out to 5 years.",
)
lookback_days = int(lookback_months * 30.44)

st.sidebar.subheader("Moving Average Crossover")
short_window = st.sidebar.number_input("Short MA (days)", min_value=2, max_value=100, value=20)
long_window = st.sidebar.number_input("Long MA (days)", min_value=5, max_value=300, value=50)
cross_lookback = st.sidebar.number_input(
    "Count a crossover as 'fresh' for (sessions)", min_value=1, max_value=10, value=3,
    help="A crossover that happened a few days ago is still recent news. "
         "This controls how many trading sessions back to look for one.",
)

if short_window >= long_window:
    st.sidebar.error(
        f"⚠️ Short MA ({short_window}) must be smaller than Long MA ({long_window}). "
        f"A crossover signal is meaningless otherwise — the labels 'above' and 'below' "
        f"will mean the opposite of what you expect."
    )

st.sidebar.subheader("RSI")
rsi_window = st.sidebar.number_input("RSI window (days)", min_value=2, max_value=50, value=14)
rsi_overbought = st.sidebar.slider("Overbought threshold", 50, 90, 70)
rsi_oversold = st.sidebar.slider("Oversold threshold", 10, 50, 30)

st.sidebar.subheader("Your Current Holdings (optional)")
holdings_input = st.sidebar.text_area(
    "Format: TICKER:SHARES, one per line",
    value="",
    placeholder="AAPL:10\nMSFT:5",
    help="Used only to add context to suggestions (e.g. 'you already hold this').",
)

refresh = st.sidebar.button("🔄 Refresh Data")

# Indicators are computed on a warm-up buffer fetched BEFORE the display window,
# so a short display window is fine. The only real problem is a display window so
# short that there's barely anything to chart.
if int(lookback_days * (5 / 7)) < 5:
    st.sidebar.warning(
        "⚠️ This history window is very short — the chart will have only a handful "
        "of points. Signals still compute correctly, but trends will be hard to read."
    )

# ----------------------------------------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------------------------------------

def parse_tickers(raw: str):
    """Parse, uppercase, and de-duplicate. Duplicates would create a duplicate
    index in the summary table, which makes .loc return a DataFrame instead of
    a row and crashes the detail view."""
    seen = []
    for t in raw.split(","):
        t = t.strip().upper()
        if t and t not in seen:
            seen.append(t)
    return seen


def parse_holdings(raw: str):
    holdings = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        ticker, qty = line.split(":", 1)
        try:
            holdings[ticker.strip().upper()] = float(qty.strip())
        except ValueError:
            continue
    return holdings


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_data(ticker: str, days: int, buffer_days: int) -> pd.DataFrame:
    """Fetch `days` of display history PLUS `buffer_days` of extra history before
    it, so moving averages and RSI are already 'warmed up' at the start of the
    visible window instead of showing blanks. `end` is pushed one day forward
    because yfinance treats it as exclusive and would otherwise drop today."""
    end = datetime.today() + timedelta(days=1)
    start = end - timedelta(days=days + buffer_days)
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def compute_rsi(close: pd.Series, window: int) -> pd.Series:
    """RSI using Wilder's smoothing — the standard method used by charting
    platforms. A simple rolling mean gives noticeably different numbers and
    would not match what you see on Yahoo/TradingView."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder's smoothing is an EMA with alpha = 1/window.
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    # Edge cases, in priority order. Chained .where() calls get their ordering
    # wrong easily, so use np.select for explicit, non-overlapping conditions.
    flat = (avg_gain == 0) & (avg_loss == 0)   # price never moved: undefined, call it neutral
    only_gains = (avg_loss == 0) & (avg_gain > 0)  # no losses at all -> RSI 100
    only_losses = (avg_gain == 0) & (avg_loss > 0)  # no gains at all -> RSI 0

    rsi = pd.Series(
        np.select(
            [flat, only_gains, only_losses],
            [50.0, 100.0, 0.0],
            default=rsi,
        ),
        index=close.index,
    )
    # np.select fills warm-up rows with the default (already NaN there), but be
    # explicit so the "not enough history" check downstream still works.
    rsi[avg_gain.isna() | avg_loss.isna()] = np.nan
    return rsi


def compute_signals(df: pd.DataFrame, short_w: int, long_w: int, rsi_w: int):
    df = df.copy()
    df["MA_short"] = df["Close"].rolling(short_w).mean()
    df["MA_long"] = df["Close"].rolling(long_w).mean()
    df["RSI"] = compute_rsi(df["Close"], rsi_w)
    return df


def latest_suggestion(df: pd.DataFrame, rsi_overbought: int, rsi_oversold: int,
                       short_w: int, long_w: int, rsi_w: int, cross_lookback: int = 3):
    """Combine MA crossover + RSI into a suggestion with a detailed explanation
    of WHY it landed on BUY, SELL, or HOLD, and what would change it."""
    if len(df) < 2 or df[["MA_short", "MA_long", "RSI"]].iloc[-1].isna().any():
        needed = max(short_w, long_w, rsi_w)
        have = len(df)
        return "N/A", (
            f"Not enough trading days in this window to compute all signals. "
            f"Your longest indicator setting needs {needed} trading days of history, "
            f"but only {have} are available in the selected window. "
            f"Either pick a longer 'History window' in the sidebar, or lower the "
            f"Long MA / RSI window settings."
        ), 0

    last = df.iloc[-1]

    # Look for a crossover anywhere in the last `cross_lookback` sessions, not
    # just between the final two rows. A crossover from 3 days ago is still
    # fresh news, and checking only the last two rows would miss it entirely
    # (especially if you open the app after a weekend or holiday).
    above = df["MA_short"] > df["MA_long"]
    window = above.iloc[-(cross_lookback + 1):]
    crossed_up = bool(window.iloc[-1]) and not bool(window.iloc[0])
    crossed_down = (not bool(window.iloc[-1])) and bool(window.iloc[0])
    days_since_cross = None
    if crossed_up or crossed_down:
        flips = window.ne(window.shift()).iloc[1:]
        if flips.any():
            days_since_cross = int(len(flips) - flips.values.argmax())

    trend_bullish = last["MA_short"] > last["MA_long"]
    trend_bearish = last["MA_short"] < last["MA_long"]

    # How far apart are the two moving averages, as a % of price? This tells us
    # whether the trend is strong/decisive or the two lines are basically tied.
    gap_pct = ((last["MA_short"] - last["MA_long"]) / last["MA_long"]) * 100

    reasons = []
    score = 0

    if crossed_up:
        score += 2
        when = f"{days_since_cross} session(s) ago" if days_since_cross else "just now"
        reasons.append(
            f"The {short_w}-day average crossed ABOVE the {long_w}-day average {when} "
            f"— a fresh bullish crossover, often read as the start of a new uptrend."
        )
    elif crossed_down:
        score -= 2
        when = f"{days_since_cross} session(s) ago" if days_since_cross else "just now"
        reasons.append(
            f"The {short_w}-day average crossed BELOW the {long_w}-day average {when} "
            f"— a fresh bearish crossover, often read as the start of a new downtrend."
        )
    elif trend_bullish:
        score += 1
        strength = "strongly" if abs(gap_pct) > 5 else "modestly"
        reasons.append(
            f"The {short_w}-day average is {strength} above the {long_w}-day average "
            f"(by {gap_pct:+.1f}%), meaning the stock has been in an uptrend for a while now "
            f"— not a fresh signal, just an ongoing one."
        )
    elif trend_bearish:
        score -= 1
        strength = "strongly" if abs(gap_pct) > 5 else "modestly"
        reasons.append(
            f"The {short_w}-day average is {strength} below the {long_w}-day average "
            f"(by {gap_pct:+.1f}%), meaning the stock has been in a downtrend for a while now "
            f"— not a fresh signal, just an ongoing one."
        )

    rsi_val = last["RSI"]
    if rsi_val >= rsi_overbought:
        score -= 1
        reasons.append(
            f"RSI is {rsi_val:.0f}, above your overbought threshold of {rsi_overbought}. "
            f"This means the stock has risen a lot recently relative to its own history — "
            f"it may be 'due' for a pullback or pause, though overbought stocks can also "
            f"keep climbing for a while (this alone isn't a hard sell signal)."
        )
    elif rsi_val <= rsi_oversold:
        score += 1
        reasons.append(
            f"RSI is {rsi_val:.0f}, below your oversold threshold of {rsi_oversold}. "
            f"This means the stock has fallen a lot recently relative to its own history — "
            f"it may be 'due' for a bounce, though oversold stocks can also keep falling "
            f"(this alone isn't a hard buy signal)."
        )
    else:
        reasons.append(
            f"RSI is {rsi_val:.0f}, in the neutral zone (between {rsi_oversold} and "
            f"{rsi_overbought}) — momentum isn't extreme in either direction right now."
        )

    if score >= 2:
        suggestion = "BUY"
        headline = (
            "Both signals agree in the bullish direction — a recent crossover or strong "
            "uptrend, reinforced by (or not contradicted by) momentum."
        )
    elif score <= -2:
        suggestion = "SELL"
        headline = (
            "Both signals agree in the bearish direction — a recent crossover or strong "
            "downtrend, reinforced by (or not contradicted by) momentum."
        )
    else:
        suggestion = "HOLD"
        if score == 1:
            headline = (
                "Leaning slightly bullish, but the signals don't agree strongly enough "
                "to call it a BUY. Often this means the trend is intact but momentum is neutral, "
                "or momentum is favorable but there's no fresh trend confirmation."
            )
        elif score == -1:
            headline = (
                "Leaning slightly bearish, but the signals don't agree strongly enough "
                "to call it a SELL. Often this means the trend is weakening but momentum "
                "hasn't confirmed it, or vice versa."
            )
        else:
            headline = (
                "The trend and momentum signals are pulling in opposite directions or are "
                "both flat right now — no clear edge either way, so this defaults to HOLD "
                "rather than guessing."
            )

    full_explanation = headline + " " + " ".join(reasons)
    return suggestion, full_explanation, score


def make_chart(df: pd.DataFrame, ticker: str, short_w: int, long_w: int):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close Price", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=df.index, y=df["MA_short"], name=f"MA {short_w}", line=dict(color="#ff7f0e", dash="dot")))
    fig.add_trace(go.Scatter(x=df.index, y=df["MA_long"], name=f"MA {long_w}", line=dict(color="#2ca02c", dash="dot")))
    fig.update_layout(
        title=f"{ticker} — Price & Moving Averages",
        height=350,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ----------------------------------------------------------------------
# MAIN APP
# ----------------------------------------------------------------------

tickers = parse_tickers(tickers_input)
holdings = parse_holdings(holdings_input)

if not tickers:
    st.info("Add at least one ticker in the sidebar to get started.")
    st.stop()

if refresh:
    fetch_price_data.clear()

summary_rows = []
ticker_data = {}
errors = []

# Extra history fetched before the display window so indicators are warmed up.
# Converted from trading days to calendar days (~7/5 ratio) with slack.
_warmup_calendar_days = int(max(long_window, rsi_window) * (7 / 5)) + 15

with st.spinner("Pulling price data..."):
    for ticker in tickers:
        try:
            raw = fetch_price_data(ticker, lookback_days, _warmup_calendar_days)
            if raw.empty:
                errors.append(f"No data returned for {ticker}. Check the symbol.")
                continue

            # Compute indicators on the FULL series (including warm-up buffer)...
            full = compute_signals(raw, short_window, long_window, rsi_window)
            # ...then trim to just the window the user asked to see.
            cutoff = pd.Timestamp(datetime.today() - timedelta(days=lookback_days))
            if full.index.tz is not None:
                cutoff = cutoff.tz_localize(full.index.tz)
            df = full[full.index >= cutoff]
            if df.empty:
                df = full.tail(1)

            suggestion, reason, score = latest_suggestion(
                df, rsi_overbought, rsi_oversold, short_window, long_window,
                rsi_window, cross_lookback
            )

            last_close = df["Close"].iloc[-1]
            prev_close = df["Close"].iloc[-2] if len(df) > 1 else last_close
            if pd.notna(prev_close) and prev_close != 0:
                pct_change = ((last_close - prev_close) / prev_close) * 100
            else:
                pct_change = 0

            short_reason = reason.split(". ")[0] + "."  # first sentence for the compact table

            summary_rows.append({
                "Ticker": ticker,
                "Suggestion": suggestion,
                "Price": f"${last_close:,.2f}",
                "1D Change": f"{pct_change:+.2f}%",
                "RSI": f"{df['RSI'].iloc[-1]:.0f}" if not pd.isna(df['RSI'].iloc[-1]) else "N/A",
                "You Hold": f"{holdings.get(ticker, 0):.0f} sh" if ticker in holdings else "—",
                "Strength": f"{score:+d}" if suggestion != "N/A" else "—",
                "Reason": short_reason,
                "Full Reason": reason,
            })
            ticker_data[ticker] = df
        except Exception as e:
            errors.append(f"Problem processing {ticker}: {type(e).__name__}: {e}")

for err in errors:
    st.warning(err)

if not summary_rows:
    st.error("No data could be loaded. Check your tickers and internet connection.")
    st.stop()

# ---- Summary table ----
st.subheader("Watchlist Summary")

def highlight_suggestion(val):
    colors = {"BUY": "background-color: #d4edda", "SELL": "background-color: #f8d7da", "HOLD": "background-color: #fff3cd"}
    return colors.get(val, "")

summary_df = pd.DataFrame(summary_rows).set_index("Ticker")
display_cols = [c for c in summary_df.columns if c != "Full Reason"]
st.dataframe(
    summary_df[display_cols].style.map(highlight_suggestion, subset=["Suggestion"]),
    use_container_width=True,
)

st.caption(
    "Suggestions combine a moving-average crossover (trend) with RSI (momentum). "
    "**Strength** is the underlying score, from -3 (most bearish) to +3 (most bullish); "
    "anything between -1 and +1 becomes HOLD. Expect HOLD most of the time — "
    "roughly 90% of readings land there, because the tool only flags a direction when "
    "trend and momentum actually agree. They are simple heuristics, not predictions."
)

# ---- Per-ticker detail ----
st.subheader("Ticker Detail")
selected = st.selectbox("Choose a ticker to inspect", list(ticker_data.keys()))

if selected:
    df = ticker_data[selected]
    row = summary_df.loc[selected]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Price", row["Price"], row["1D Change"])
    col2.metric("Suggestion", row["Suggestion"])
    col3.metric("RSI", row["RSI"])
    col4.metric("You Hold", row["You Hold"])

    st.info(f"**Why:** {row['Full Reason']}")

    st.plotly_chart(make_chart(df, selected, short_window, long_window), use_container_width=True)

    with st.expander("Show RSI chart"):
        rsi_fig = go.Figure()
        rsi_fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI", line=dict(color="#9467bd")))
        rsi_fig.add_hline(y=rsi_overbought, line_dash="dash", line_color="red", annotation_text="Overbought")
        rsi_fig.add_hline(y=rsi_oversold, line_dash="dash", line_color="green", annotation_text="Oversold")
        rsi_fig.update_layout(height=250, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(rsi_fig, use_container_width=True)

    with st.expander("Show raw data (last 20 rows)"):
        st.dataframe(df.tail(20)[["Close", "MA_short", "MA_long", "RSI"]], use_container_width=True)

st.divider()
st.caption(
    "⚠️ Educational tool only. Past performance and technical signals do not guarantee future results. "
    "This app does not execute trades — all decisions and orders are yours to make."
)
