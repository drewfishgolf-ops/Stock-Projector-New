"""Screening universe: liquid, widely-held US names across every sector.

Deliberately a static list rather than a live index scrape - index constituent
endpoints break constantly and a broken scrape means a blank Suggestions tab.
The price filter runs at scan time, so names that drift above the cap simply
drop out on their own. Edit this list freely; it is just data.
"""

UNIVERSE = [
    # Technology / semis
    "AAPL", "AMD", "INTC", "CSCO", "ORCL", "IBM", "QCOM", "TXN", "MU", "AMAT",
    "LRCX", "NXPI", "ON", "SWKS", "MCHP", "TER", "GLW", "HPQ", "DELL", "STX",
    "WDC", "NTAP", "JNPR", "FFIV", "AKAM", "GEN", "PATH", "TWLO", "DBX", "ZI",
    # Software / internet
    "MSFT", "GOOGL", "AMZN", "META", "CRM", "ADBE", "INTU", "NOW", "SNOW", "DDOG",
    "NET", "ZS", "OKTA", "CRWD", "MDB", "TEAM", "HUBS", "PINS", "SNAP", "UBER",
    "LYFT", "DASH", "ABNB", "EBAY", "ETSY", "SHOP", "SQ", "PYPL", "COIN", "HOOD",
    # Financials
    "JPM", "BAC", "WFC", "C", "GS", "MS", "SCHW", "USB", "PNC", "TFC",
    "AXP", "COF", "DFS", "SYF", "ALLY", "KEY", "RF", "CFG", "FITB", "HBAN",
    "BK", "STT", "NTRS", "AIG", "MET", "PRU", "TRV", "ALL", "PGR", "CB",
    # Healthcare
    "JNJ", "PFE", "MRK", "ABBV", "BMY", "AMGN", "GILD", "BIIB", "VRTX", "REGN",
    "MRNA", "CVS", "CI", "HUM", "CNC", "MOH", "HCA", "DGX", "LH", "BAX",
    "BDX", "SYK", "BSX", "MDT", "ZBH", "EW", "ALGN", "DXCM", "ILMN", "IQV",
    # Consumer
    "WMT", "TGT", "COST", "HD", "LOW", "DG", "DLTR", "ROST", "TJX", "KSS",
    "M", "BBY", "GPS", "LULU", "NKE", "SBUX", "MCD", "YUM", "CMG", "DRI",
    "KO", "PEP", "PG", "CL", "KMB", "GIS", "K", "HSY", "MDLZ", "STZ",
    "KHC", "SYY", "KR", "ADM", "TSN", "CPB", "CAG", "HRL", "SJM", "MKC",
    # Industrials / energy / materials
    "CAT", "DE", "HON", "GE", "MMM", "EMR", "ETN", "ITW", "PH", "ROK",
    "CSX", "NSC", "UNP", "FDX", "UPS", "DAL", "UAL", "LUV", "AAL", "BA",
    "LMT", "NOC", "GD", "RTX", "XOM", "CVX", "COP", "EOG", "SLB", "HAL",
    "OXY", "PSX", "VLO", "MPC", "DVN", "FANG", "APA", "NEM", "FCX", "NUE",
    "STLD", "CLF", "X", "DOW", "LYB", "PPG", "SHW", "ECL", "APD", "LIN",
    # Utilities / REITs / telecom
    "NEE", "DUK", "SO", "D", "AEP", "EXC", "XEL", "ED", "WEC", "ES",
    "T", "VZ", "TMUS", "CMCSA", "DIS", "WBD", "PARA", "NFLX", "ROKU", "SPOT",
    "O", "SPG", "PLD", "AMT", "CCI", "EQIX", "PSA", "AVB", "EQR", "VTR",
    # Autos / travel / misc
    "F", "GM", "RIVN", "LCID", "TSLA", "MAR", "HLT", "RCL", "CCL", "NCLH",
    "MGM", "LVS", "WYNN", "DKNG", "PENN", "EXPE", "BKNG", "TRIP", "H", "WH",
]

SECTOR_ETFS = {
    "Technology": "XLK", "Financials": "XLF", "Healthcare": "XLV",
    "Consumer Discretionary": "XLY", "Consumer Staples": "XLP",
    "Energy": "XLE", "Industrials": "XLI", "Materials": "XLB",
    "Utilities": "XLU", "Real Estate": "XLRE", "Communication": "XLC",
}


def get_universe() -> list[str]:
    return sorted(dict.fromkeys(UNIVERSE))
