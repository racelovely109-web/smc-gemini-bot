import requests
from datetime import datetime, timezone

# 1. High-Impact USD News Filter (ForexFactory Free Feed)
def is_high_impact_news_near(buffer_minutes=30):
    """USD High-Impact news (CPI, PPI, FOMC, NFP) ki mundu/taruvatha 30m trade aapesthundi."""
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code != 200:
            return False, "News feed unavailable (continuing)"
        events = resp.json()
        now = datetime.now(timezone.utc)
        for ev in events:
            if ev.get("country") == "USD" and ev.get("impact") == "High":
                ev_time = datetime.fromisoformat(ev["date"]).astimezone(timezone.utc)
                diff_mins = abs((ev_time - now).total_seconds()) / 60
                if diff_mins <= buffer_minutes:
                    return True, f"High-Impact News: {ev.get('title')} ({int(diff_mins)}m away)"
        return False, "Clear"
    except Exception as e:
        return False, f"News check skipped: {e}"

# 2. Break of Structure (BOS) Detection
def detect_bos(df, lookback=10):
    """Last swing high/low ni candle body close tho break chesthe BOS confirm."""
    if len(df) < lookback + 2:
        return None
    recent_high = df['high'].iloc[-(lookback+1):-1].max()
    recent_low = df['low'].iloc[-(lookback+1):-1].min()
    last_close = df['close'].iloc[-1]

    if last_close > recent_high:
        return "BULLISH_BOS"
    elif last_close < recent_low:
        return "BEARISH_BOS"
    return None

# 3. Fair Value Gap (FVG) Detection
def detect_fvg(df):
    """Last 3 candles madhya imbalance (FVG) undha ani check chestundi."""
    if len(df) < 3:
        return None, None
    c1, c2, c3 = df.iloc[-3], df.iloc[-2], df.iloc[-1]

    if c1['high'] < c3['low']:
        return "BULLISH_FVG", (c1['high'], c3['low'])
    if c1['low'] > c3['high']:
        return "BEARISH_FVG", (c3['high'], c1['low'])
    return None, None

# 4. Order Block (OB) Detection
def detect_order_block(df, direction):
    """Big move mundu unna last opposite candle ni Order Block ga mark chestundi."""
    if len(df) < 6:
        return None
    for i in range(-2, -6, -1):
        candle = df.iloc[i]
        if direction == "BUY" and candle['close'] < candle['open']:
            return (candle['low'], candle['high'])
        if direction == "SELL" and candle['close'] > candle['open']:
            return (candle['low'], candle['high'])
    return None
  
