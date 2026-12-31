import os
import json
import time
import ccxt
import pandas as pd
import requests
from datetime import datetime, timezone
from google import genai

# Mee kotha institutional SMC filters import
from smc_filters import (
    is_high_impact_news_near,
    detect_bos,
    detect_fvg,
    detect_order_block,
)

# ================= CONFIG =================
PAIRS = ["BTC/USDT", "PAXG/USDT"]
STATE_FILE = "state.json"

INITIAL_BALANCE = 1000.0
RISK_PER_TRADE = 0.01        # 1% risk per trade
RR_RATIO = 2.0               # 1:2 Risk-to-Reward
DAILY_MAX_LOSS = 0.03        # 3% daily max loss limit
MIN_GEMINI_SCORE = 7        # 7/10+ confidence (smooth setups kosam)
NEWS_BUFFER_MINUTES = 30     # High-impact news mundu/taruvatha 30m NO TRADE

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

exchange = ccxt.kucoin({"enableRateLimit": True})
# ==========================================


def send_telegram(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[Telegram skipped] {message}")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        requests.post(
            url,
            data={"chat_id": TELEGRAM_CHAT_ID, "text": message},
            timeout=10,
        )
    except Exception as e:
        print(f"Telegram error: {e}")


def load_state():
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    default_state = {
        "balance": INITIAL_BALANCE,
        "daily_pnl": 0.0,
        "date": today,
        "open_trades": {},
    }
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                state = json.load(f)
            if state.get("date") != today:
                state["date"] = today
                state["daily_pnl"] = 0.0
            state.setdefault("open_trades", {})
            state.setdefault("balance", INITIAL_BALANCE)
            return state
        except Exception:
            pass
    return default_state


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def fetch_df(symbol, timeframe, limit=100):
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(
        ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    return df


def ask_gemini(symbol, signal, price, sl, tp, bos, fvg_type, ob_zone):
    if not GEMINI_API_KEY:
        print("GEMINI_API_KEY missing -> approving with default score 7")
        return 7, "No API key set (fallback approval)"
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            f"You are an institutional crypto & gold SMC trading analyst.\n"
            f"Pair: {symbol}\nDirection: {signal}\n"
            f"Entry: {price:.2f} | SL: {sl:.2f} | TP: {tp:.2f}\n"
            f"Confirmations: 1H EMA50 aligned, {bos}, {fvg_type}, OB zone={ob_zone}.\n"
            f"Give a confidence score from 1 to 10 and ONE short reason.\n"
            f"Respond ONLY in JSON: {{\"score\": 7, \"reason\": \"...\"}}"
        )
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        text = resp.text.strip().replace("```json", "").replace("```", "").strip()
        data = json.loads(text)
        return int(data.get("score", 0)), str(data.get("reason", ""))
    except Exception as e:
        print(f"Gemini error: {e}")
        return 0, f"Gemini error: {e}"


def manage_open_trade(pair, current_price, state):
    trade = state["open_trades"].get(pair)
    if not trade:
        return

    side = trade["side"]
    entry = trade["entry"]
    sl = trade["sl"]
    tp = trade["tp"]
    qty = trade["qty"]

    closed = False
    pnl = 0.0
    result = ""

    if side == "BUY":
        if current_price <= sl:
            pnl = (sl - entry) * qty
            result = "SL HIT"
            closed = True
        elif current_price >= tp:
            pnl = (tp - entry) * qty
            result = "TP HIT"
            closed = True
    elif side == "SELL":
        if current_price >= sl:
            pnl = (entry - sl) * qty
            result = "SL HIT"
            closed = True
        elif current_price <= tp:
            pnl = (entry - tp) * qty
            result = "TP HIT"
            closed = True

    if closed:
        state["balance"] += pnl
        state["daily_pnl"] += pnl
        del state["open_trades"][pair]
        save_state(state)
        msg = (
            f"TRADE CLOSED ({result})\n"
            f"Pair: {pair} ({side})\n"
            f"Entry: {entry:.2f} | Exit: {current_price:.2f}\n"
            f"PnL: ${pnl:+.2f}\n"
            f"Balance: ${state['balance']:.2f}"
        )
        print(msg)
        send_telegram(msg)
    else:
        print(
            f"[{pair}] Active {side} @ {entry:.2f} | Price: {current_price:.2f} | SL: {sl:.2f} | TP: {tp:.2f}"
        )


def run_bot():
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"\n=== SMC + Gemini Upgraded Bot | {now_str} ===")

    state = load_state()

    # 1. Manage existing open trades first (even during news)
    for pair in PAIRS:
        if pair in state["open_trades"]:
            try:
                ticker = exchange.fetch_ticker(pair)
                manage_open_trade(pair, float(ticker["last"]), state)
            except Exception as e:
                print(f"[{pair}] Trade manage error: {e}")

    # 2. Check Daily Max Loss Limit
    if state["daily_pnl"] <= -(INITIAL_BALANCE * DAILY_MAX_LOSS):
        print(f"Daily max loss reached (${state['daily_pnl']:.2f}). Stopping new trades.")
        return

    # 3. High-Impact USD News Shield
    news_blocked, news_msg = is_high_impact_news_near(buffer_minutes=NEWS_BUFFER_MINUTES)
    if news_blocked:
        print(f"News Shield Active -> {news_msg}")
        return
    print(f"News Shield: {news_msg}")

    # 4. Scan Pairs for New Institutional SMC Setups
    for pair in PAIRS:
        if pair in state["open_trades"]:
            continue

        try:
            df_1h = fetch_df(pair, "1h", limit=100)
            df_15m = fetch_df(pair, "15m", limit=60)

            df_1h["ema50"] = df_1h["close"].ewm(span=50, adjust=False).mean()
            price = float(df_15m["close"].iloc[-1])
            ema50 = float(df_1h["ema50"].iloc[-1])
            trend = "BULLISH" if price > ema50 else "BEARISH"

            # SMC Filters from smc_filters.py
            bos = detect_bos(df_15m, lookback=10)
            fvg_type, fvg_zone = detect_fvg(df_15m)
            ob_zone = None
            signal = None

            if trend == "BULLISH" and bos == "BULLISH_BOS" and fvg_type == "BULLISH_FVG":
                ob_zone = detect_order_block(df_15m, "BUY")
                if ob_zone:
                    signal = "BUY"
            elif trend == "BEARISH" and bos == "BEARISH_BOS" and fvg_type == "BEARISH_FVG":
                ob_zone = detect_order_block(df_15m, "SELL")
                if ob_zone:
                    signal = "SELL"

            print(
                f"[{pair}] Price: {price:.2f} | 1H: {trend} | BOS: {bos} | FVG: {fvg_type} | Signal: {signal}"
            )

            if not signal:
                continue

            # Calculate SL (Order Block edge) & TP (1:2 RR)
            if signal == "BUY":
                sl = min(ob_zone[0], price * 0.996)
                risk_dist = price - sl
                if risk_dist <= 0:
                    continue
                tp = price + (risk_dist * RR_RATIO)
            else:
                sl = max(ob_zone[1], price * 1.004)
                risk_dist = sl - price
                if risk_dist <= 0:
                    continue
                tp = price - (risk_dist * RR_RATIO)

            # Gemini AI Validation
            score, reason = ask_gemini(pair, signal, price, sl, tp, bos, fvg_type, ob_zone)
            print(f"[{pair}] Gemini AI Score: {score}/10 | Reason: {reason}")

            if score < MIN_GEMINI_SCORE:
                print(f"[{pair}] Setup rejected by Gemini AI (score < {MIN_GEMINI_SCORE})")
                continue

            # Position Sizing (1% risk)
            risk_amount = state["balance"] * RISK_PER_TRADE
            qty = risk_amount / risk_dist

            state["open_trades"][pair] = {
                "side": signal,
                "entry": price,
                "sl": sl,
                "tp": tp,
                "qty": qty,
                "opened_at": now_str,
            }
            save_state(state)

            msg = (
                f"NEW SMC TRADE OPENED\n"
                f"Pair: {pair} ({signal})\n"
                f"Entry: {price:.2f}\n"
                f"SL: {sl:.2f} | TP: {tp:.2f} (1:2 RR)\n"
                f"Filters: {bos} + {fvg_type} + OB\n"
                f"Gemini Score: {score}/10\n"
                f"Reason: {reason}\n"
                f"Balance: ${state['balance']:.2f}"
            )
            print(msg)
            send_telegram(msg)

        except Exception as e:
            print(f"[{pair}] Scan error: {e}")


if __name__ == "__main__":
    run_bot()
