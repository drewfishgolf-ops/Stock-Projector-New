"""Central knobs. Change things here, not scattered through the code."""

HORIZON_DAYS = 10          # business days to project forward
LOOKBACK_PERIOD = "3y"     # history pulled per ticker
N_SIMULATIONS = 20_000     # Monte Carlo paths
RANDOM_SEED = 42

# Suggestions screener
MAX_PRICE = 350.0          # only consider stocks under this price
MIN_AVG_VOLUME = 750_000   # liquidity floor (20d average shares/day)
MIN_HISTORY_DAYS = 260     # need ~1y before we'll score a ticker

# Score thresholds -> rating tier
TIER_STRONG_BUY = 75
TIER_BUY = 60
TIER_HOLD = 45

CACHE_TTL_SECONDS = 900    # 15 min quote cache

# ---------------------------------------------------------------------------
# Palettes
#
# The dark column is NOT an automatic inversion of the light one. Each hue was
# re-stepped for the dark surface so it keeps its identity and stays legible
# against #1a1a19. Flipping colours programmatically is what makes most dark
# modes look muddy.
#
# Slot order is also load-bearing: adjacent series pairs were checked for
# colour-vision-deficiency separation, so blue-then-orange is deliberate.
# ---------------------------------------------------------------------------
PALETTES = {
    "light": {
        "stat":     "#2a78d6",   # slot 1 blue   - statistical engine
        "ml":       "#eb6834",   # slot 2 orange - ML engine
        "history":  "#52514e",   # secondary ink - actual price
        "band95":   "rgba(205,226,251,0.55)",
        "band80":   "rgba(158,197,244,0.60)",
        "good":     "#008300",
        "bad":      "#e34948",
        "warn":     "#eda100",
        "grid":     "#e6e5e1",
        "surface":  "#fcfcfb",
        "panel":    "#f0efec",
        "ink":      "#0b0b0b",
        "muted":    "#52514e",
        "border":   "#d9d8d3",
    },
    "dark": {
        "stat":     "#3987e5",
        "ml":       "#d95926",
        "history":  "#c3c2b7",
        "band95":   "rgba(24,79,149,0.42)",
        "band80":   "rgba(28,92,171,0.55)",
        "good":     "#39a839",
        "bad":      "#e66767",
        "warn":     "#c98500",
        "grid":     "#383835",
        "surface":  "#1a1a19",
        "panel":    "#242423",
        "ink":      "#ffffff",
        "muted":    "#c3c2b7",
        "border":   "#3a3a37",
    },
}


def get_palette(mode: str = "light") -> dict:
    return PALETTES.get(str(mode).lower(), PALETTES["light"])


# kept so older imports keep working
PALETTE = PALETTES["light"]
