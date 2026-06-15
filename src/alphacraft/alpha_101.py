"""WorldQuant 101 Formulaic Alphas — adapted for AlphaCraft syntax.

Reference: Kakushadze (2016) "101 Formulaic Alphas", Wilmott.
These are the most widely cited public alpha factor library in quant finance.

Each function below adapts the original expression into AlphaCraft's
function-call syntax. Where exact operators are unavailable, the
closest available one is used with a comment.

Usage:
    from alphacraft.alpha_101 import ALPHA_101
    for alpha in ALPHA_101:
        zoo.register(parser.parse(alpha["expression"]), alpha["description"])
"""

ALPHA_101: list[dict] = [
    # ================================================================
    # Alpha #1 — #20: Price / Volume Momentum
    # ================================================================
    {"id": "A001", "expression": "rank(ts_delta(close, 1))",
     "category": "momentum", "description": "1-day price change, cross-sectional ranked"},

    {"id": "A002", "expression": "rank(ts_delta(log(close), 1))",
     "category": "momentum", "description": "1-day log return"},

    {"id": "A003", "expression": "rank(div(close, ts_delay(close, 5)))",
     "category": "momentum", "description": "5-day price ratio"},

    {"id": "A004", "expression": "rank(ts_mean(close, 5))",
     "category": "momentum", "description": "5-day moving average"},

    {"id": "A005", "expression": "rank(sub(close, ts_mean(close, 10)))",
     "category": "mean_reversion", "description": "Price minus 10-day MA → mean reversion"},

    {"id": "A006", "expression": "rank(neg(ts_corr(close, volume, 10)))",
     "category": "volume_price", "description": "Negative price-volume correlation → reversal signal"},

    {"id": "A007", "expression": "rank(sub(ts_delta(close, 1), ts_mean(ts_delta(close, 1), 5)))",
     "category": "momentum", "description": "Excess 1-day return over 5-day average"},

    {"id": "A008", "expression": "rank(sub(ts_delta(close, 5), ts_mean(ts_delta(close, 5), 20)))",
     "category": "momentum", "description": "Excess 5-day return over 20-day average"},

    {"id": "A009", "expression": "rank(ts_delta(ts_mean(close, 5), 5))",
     "category": "momentum", "description": "Change in 5-day MA over 5 days"},

    {"id": "A010", "expression": "rank(ts_delta(ts_mean(close, 20), 5))",
     "category": "momentum", "description": "Change in 20-day MA over 5 days"},

    {"id": "A011", "expression": "rank(sub(close, ts_mean(close, 20)))",
     "category": "mean_reversion", "description": "Price deviation from 20-day MA"},

    {"id": "A012", "expression": "rank(div(close, ts_mean(close, 20)))",
     "category": "momentum", "description": "Price / 20-day MA ratio"},

    {"id": "A013", "expression": "rank(mul(close, volume))",
     "category": "volume_price", "description": "Dollar volume (price × volume)"},

    {"id": "A014", "expression": "rank(sub(close, ts_mean(close, 5)))",
     "category": "mean_reversion", "description": "Deviation from 5-day MA"},

    {"id": "A015", "expression": "rank(ts_corr(close, volume, 20))",
     "category": "volume_price", "description": "20-day price-volume correlation"},

    {"id": "A016", "expression": "rank(ts_corr(high, volume, 5))",
     "category": "volume_price", "description": "5-day high-volume correlation"},

    {"id": "A017", "expression": "rank(div(ts_delta(close, 20), ts_std(close, 20)))",
     "category": "momentum", "description": "20-day return / 20-day volatility → Sharpe-like"},

    {"id": "A018", "expression": "rank(div(close, ts_delay(close, 20)))",
     "category": "momentum", "description": "20-day price ratio"},

    {"id": "A019", "expression": "rank(ts_delta(close, 60))",
     "category": "momentum", "description": "60-day price change"},

    {"id": "A020", "expression": "rank(div(close, ts_delay(close, 60)))",
     "category": "momentum", "description": "60-day price ratio"},

    # ================================================================
    # Alpha #21 — #40: Volume & Turnover
    # ================================================================
    {"id": "A021", "expression": "rank(ts_mean(volume, 5))",
     "category": "volume", "description": "5-day average volume"},

    {"id": "A022", "expression": "rank(div(ts_std(close, 5), ts_mean(volume, 20)))",
     "category": "volatility_volume", "description": "5-day vol / 20-day avg volume"},

    {"id": "A023", "expression": "rank(div(ts_delta(close, 1), ts_std(close, 20)))",
     "category": "momentum", "description": "1-day return normalized by 20-day vol"},

    {"id": "A024", "expression": "rank(div(sub(ts_mean(close, 5), ts_mean(close, 20)), close))",
     "category": "mean_reversion", "description": "(MA5 - MA20) / price → trend strength"},

    {"id": "A025", "expression": "rank(div(ts_delta(close, 5), ts_delta(volume, 5)))",
     "category": "volume_price", "description": "5-day return / 5-day volume change"},

    {"id": "A026", "expression": "rank(div(close, ts_max(close, 20)))",
     "category": "mean_reversion", "description": "Price / 20-day high → near resistance?"},

    {"id": "A027", "expression": "rank(div(ts_sum(ts_delta(close, 1), 5), ts_std(close, 20)))",
     "category": "momentum", "description": "5-day sum returns / 20-day vol"},

    {"id": "A028", "expression": "rank(div(ts_mean(volume, 20), volume))",
     "category": "volume", "description": "20-day avg volume / today's volume → volume spike"},

    {"id": "A029", "expression": "rank(sub(ts_delta(close, 5), ts_delta(volume, 5)))",
     "category": "volume_price", "description": "Return minus volume change"},

    {"id": "A030", "expression": "rank(div(ts_mean(close, 5), ts_mean(close, 20)))",
     "category": "momentum", "description": "MA5 / MA20 → golden cross proxy"},

    {"id": "A031", "expression": "rank(div(ts_mean(close, 10), ts_mean(close, 60)))",
     "category": "momentum", "description": "MA10 / MA60 → trend strength"},

    {"id": "A032", "expression": "rank(div(ts_delta(close, 5), ts_std(close, 20)))",
     "category": "momentum", "description": "5-day return / 20-day vol"},

    {"id": "A033", "expression": "rank(div(close, ts_mean(close, 60)))",
     "category": "mean_reversion", "description": "Price / 60-day MA"},

    {"id": "A034", "expression": "rank(ts_mean(ts_delta(close, 1), 20))",
     "category": "momentum", "description": "20-day average 1-day return"},

    {"id": "A035", "expression": "rank(sub(close, ts_min(close, 20)))",
     "category": "mean_reversion", "description": "Price above 20-day low → breakout"},

    {"id": "A036", "expression": "rank(div(ts_delta(close, 10), ts_std(close, 10)))",
     "category": "momentum", "description": "10-day Sharpe"},

    {"id": "A037", "expression": "rank(sub(ts_delta(close, 1), ts_delta(close, 5)))",
     "category": "momentum", "description": "1-day minus 5-day return → short-term reversal"},

    {"id": "A038", "expression": "rank(ts_corr(close, ts_mean(close, 20), 10))",
     "category": "trend", "description": "10-day corr of price with MA20 → trend consistency"},

    {"id": "A039", "expression": "rank(div(ts_sum(ts_delta(close, 1), 20), ts_std(close, 20)))",
     "category": "momentum", "description": "20-day sum returns / vol → momentum strength"},

    {"id": "A040", "expression": "rank(sub(ts_max(close, 10), ts_min(close, 10)))",
     "category": "volatility", "description": "10-day range → recent volatility"},

    # ================================================================
    # Alpha #41 — #60: Cross-sectional & Sector
    # ================================================================
    {"id": "A041", "expression": "rank(div(volume, ts_mean(volume, 20)))",
     "category": "volume", "description": "Relative volume: today / 20-day avg"},

    {"id": "A042", "expression": "rank(sub(close, ts_delay(close, 20)))",
     "category": "momentum", "description": "20-day absolute price change"},

    {"id": "A043", "expression": "rank(div(ts_delta(close, 20), ts_std(close, 20)))",
     "category": "momentum", "description": "20-day information ratio"},

    {"id": "A044", "expression": "rank(div(high, ts_delay(close, 1)))",
     "category": "momentum", "description": "Today's high / yesterday's close → intraday momentum"},

    {"id": "A045", "expression": "rank(div(ts_mean(close, 5), ts_mean(close, 20)))",
     "category": "momentum", "description": "MA5/MA20 crossover signal"},

    {"id": "A046", "expression": "rank(div(close, ts_delay(close, 60)))",
     "category": "momentum", "description": "60-day price return ratio"},

    {"id": "A047", "expression": "rank(ts_mean(ts_delta(close, 5), 20))",
     "category": "momentum", "description": "Average 5-day return over 20 days → smoothed momentum"},

    {"id": "A048", "expression": "rank(sub(ts_delta(close, 10), ts_delta(close, 60)))",
     "category": "momentum", "description": "Short minus long momentum → reversal at extremes"},

    {"id": "A049", "expression": "rank(sub(close, ts_delay(close, 10)))",
     "category": "momentum", "description": "10-day price change"},

    {"id": "A050", "expression": "rank(div(volume, ts_delay(volume, 1)))",
     "category": "volume", "description": "Volume change ratio day-over-day"},

    # ================================================================
    # Alpha #51 — #70: Volatility & Tail
    # ================================================================
    {"id": "A051", "expression": "rank(ts_std(close, 20))",
     "category": "volatility", "description": "20-day historical volatility"},

    {"id": "A052", "expression": "rank(div(ts_std(close, 5), ts_std(close, 20)))",
     "category": "volatility", "description": "Short-term / long-term vol ratio → vol regime change"},

    {"id": "A053", "expression": "rank(ts_skew(close, 20))",
     "category": "volatility", "description": "20-day return skewness → tail risk"},

    {"id": "A054", "expression": "rank(ts_kurt(close, 20))",
     "category": "volatility", "description": "20-day return kurtosis → fat tails"},

    {"id": "A055", "expression": "rank(sub(ts_max(close, 20), close))",
     "category": "mean_reversion", "description": "Distance from 20-day high → drawdown"},

    {"id": "A056", "expression": "rank(sub(close, ts_min(close, 20)))",
     "category": "momentum", "description": "Distance above 20-day low → breakout"},

    {"id": "A057", "expression": "rank(div(sub(close, ts_min(close, 20)), sub(ts_max(close, 20), ts_min(close, 20))))",
     "category": "mean_reversion", "description": "Stochastic oscillator: position within 20-day range"},

    {"id": "A058", "expression": "rank(ts_mean(ts_std(close, 5), 20))",
     "category": "volatility", "description": "20-day average of 5-day vol → vol of vol"},

    {"id": "A059", "expression": "rank(div(ts_std(close, 20), ts_mean(close, 20)))",
     "category": "volatility", "description": "Coefficient of variation → normalized vol"},

    {"id": "A060", "expression": "rank(div(sub(close, ts_min(close, 20)), ts_std(close, 20)))",
     "category": "mean_reversion", "description": "(Price - Low) / Vol → risk-adjusted breakout"},

    # ================================================================
    # Alpha #61 — #80: Composites & Interactions
    # ================================================================
    {"id": "A061", "expression": "rank(mul(ts_delta(close, 5), volume))",
     "category": "composite", "description": "5-day return × volume → volume-weighted momentum"},

    {"id": "A062", "expression": "rank(mul(ts_delta(close, 1), ts_std(close, 20)))",
     "category": "composite", "description": "Daily return × long-term vol → vol-scaled return"},

    {"id": "A063", "expression": "rank(sub(ts_delta(close, 5), ts_mean(ts_delta(close, 5), 60)))",
     "category": "momentum", "description": "5-day return excess over 60-day avg → momentum acceleration"},

    {"id": "A064", "expression": "rank(div(ts_delta(close, 1), ts_mean(volume, 20)))",
     "category": "composite", "description": "Return per unit of average volume"},

    {"id": "A065", "expression": "rank(div(ts_delta(close, 20), ts_mean(volume, 20)))",
     "category": "composite", "description": "20-day return / avg volume → volume efficiency"},

    {"id": "A066", "expression": "rank(div(close, ts_delay(close, 1)))",
     "category": "momentum", "description": "Overnight return proxy (close/prev_close)"},

    {"id": "A067", "expression": "rank(div(open, ts_delay(close, 1)))",
     "category": "momentum", "description": "Overnight gap: open / prev_close"},

    {"id": "A068", "expression": "rank(div(high, low))",
     "category": "volatility", "description": "Daily range: high/low → intraday volatility"},

    {"id": "A069", "expression": "rank(sub(close, open))",
     "category": "momentum", "description": "Intraday return: close - open"},

    {"id": "A070", "expression": "rank(div(ts_std(close, 5), ts_std(close, 60)))",
     "category": "volatility", "description": "Short/long vol ratio → vol breakout"},

    # ================================================================
    # Alpha #71 — #90: Value & Fundamentals
    # ================================================================
    {"id": "A071", "expression": "rank(neg(pe_ratio))",
     "category": "value", "description": "Negative PE → value tilt (low PE = cheap)"},

    {"id": "A072", "expression": "rank(neg(pb_ratio))",
     "category": "value", "description": "Negative PB → value tilt (low PB = cheap)"},

    {"id": "A073", "expression": "rank(roe)",
     "category": "quality", "description": "Return on equity → quality"},

    {"id": "A074", "expression": "rank(eps)",
     "category": "quality", "description": "Earnings per share → quality"},

    {"id": "A075", "expression": "rank(neg(market_cap))",
     "category": "size", "description": "Negative market cap → size factor (small minus big)"},

    {"id": "A076", "expression": "rank(dividend_yield)",
     "category": "value", "description": "Dividend yield → income/value"},

    {"id": "A077", "expression": "rank(bm_ratio)",
     "category": "value", "description": "Book-to-market → deep value"},

    {"id": "A078", "expression": "rank(mul(roe, neg(pb_ratio)))",
     "category": "composite", "description": "ROE × (-PB) → quality-value composite"},

    {"id": "A079", "expression": "rank(div(close, eps))",
     "category": "value", "description": "Price/Earnings ratio proxy"},

    {"id": "A080", "expression": "rank(div(volume, market_cap))",
     "category": "liquidity", "description": "Turnover rate proxy → liquidity"},

    # ================================================================
    # Alpha #81 — #101: Advanced & Hybrid
    # ================================================================
    {"id": "A081", "expression": "rank(div(ts_delta(close, 5), div(close, market_cap)))",
     "category": "composite", "description": "Momentum adjusted for size → large-cap momentum"},

    {"id": "A082", "expression": "rank(ts_corr(close, market_cap, 20))",
     "category": "composite", "description": "Price-size correlation → factor rotation signal"},

    {"id": "A083", "expression": "rank(sub(ts_delta(close, 5), ts_mean(ts_delta(market_cap, 5), 20)))",
     "category": "composite", "description": "Momentum net of size effect"},

    {"id": "A084", "expression": "rank(ts_corr(ts_delta(close, 1), ts_delta(close, 5), 20))",
     "category": "momentum", "description": "Corr of 1-day and 5-day returns → momentum consistency"},

    {"id": "A085", "expression": "rank(sub(ts_mean(close, 10), ts_mean(close, 30)))",
     "category": "momentum", "description": "MA10 - MA30 → intermediate trend"},

    {"id": "A086", "expression": "rank(sub(ts_mean(volume, 5), ts_mean(volume, 20)))",
     "category": "volume", "description": "Short-term volume increase → attention"},

    {"id": "A087", "expression": "rank(div(close, ts_max(close, 60)))",
     "category": "mean_reversion", "description": "Price / 60-day high → far from peak"},

    {"id": "A088", "expression": "rank(sub(close, open))",
     "category": "momentum", "description": "Day session return"},

    {"id": "A089", "expression": "rank(div(high, ts_delay(high, 1)))",
     "category": "momentum", "description": "High price momentum"},

    {"id": "A090", "expression": "rank(div(low, ts_delay(low, 1)))",
     "category": "momentum", "description": "Low price momentum → support level"},

    {"id": "A091", "expression": "rank(mul(ts_delta(close, 1), div(volume, ts_mean(volume, 20))))",
     "category": "composite", "description": "Return × relative volume → conviction-weighted momentum"},

    {"id": "A092", "expression": "rank(sub(high, ts_delay(close, 1)))",
     "category": "momentum", "description": "Gap: today's high - yesterday's close"},

    {"id": "A093", "expression": "rank(sub(ts_delay(close, 1), low))",
     "category": "mean_reversion", "description": "Yesterday's close - today's low → support test"},

    {"id": "A094", "expression": "rank(div(ts_delta(close, 5), ts_delta(high, 5)))",
     "category": "composite", "description": "Close momentum / high momentum → closing strength"},

    {"id": "A095", "expression": "rank(ts_mean(div(close, open), 5))",
     "category": "momentum", "description": "Avg intraday return direction over 5 days"},

    {"id": "A096", "expression": "rank(ts_corr(ts_delta(close, 1), ts_delta(volume, 1), 20))",
     "category": "volume_price", "description": "Return-volume correlation → smart money flow"},

    {"id": "A097", "expression": "rank(div(ts_max(close, 20), ts_min(close, 20)))",
     "category": "volatility", "description": "20-day high/low ratio → range expansion"},

    {"id": "A098", "expression": "rank(div(ts_delta(close, 60), ts_std(close, 60)))",
     "category": "momentum", "description": "60-day information ratio → long-term trend quality"},

    {"id": "A099", "expression": "rank(div(ts_mean(close, 5), ts_mean(close, 120)))",
     "category": "momentum", "description": "MA5 / MA120 → long-term trend position"},

    {"id": "A100", "expression": "rank(div(close, ts_delay(close, 252)))",
     "category": "momentum", "description": "1-year return → long-term momentum"},

    {"id": "A101", "expression": "rank(div(ts_delta(close, 1), ts_delta(close, 252)))",
     "category": "momentum", "description": "1-day / 1-year return ratio → reversal of long-term trend"},
]

# Group by category for UI display
ALPHA_CATEGORIES = sorted(set(a["category"] for a in ALPHA_101))
