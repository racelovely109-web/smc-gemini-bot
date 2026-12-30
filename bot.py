import os
import json
import ccxt
import requests
import pandas as pd
from datetime import datetime, timezone
from google import genai

# ================= CONFIGURATION =================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

# BTC + Gold (PAXG/USDT mirrors spot Gold XAUUSD on KuCoin)
SYMBOLS = ["BTC/USDT", "PAXG/USDT"]
TF_EXEC = "15m"
TF_TREND = "1h"
START_BALANCE = 1000.0
RISK_PERCENT = 1.0
REWARD_RATIO = 2.0
DAILY_LOSS_LIMIT_PCT = 3.0
STATE_FILE = "state.json"
# =================================================

client = genai.Client(api_key=GEMINI_API_KEY)
exchange = ccxt.kucoin({"enableRateLimit": True})


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            state = json.load(f)
            # Migrate old single-symbol state cleanly
            if "active_trades" not in state:
                state["active_trades"] = {}
            if "last_scanned_ts" not in state or not isinstance(state["last_scanned_ts"], dict):
                state["last_scanned_ts"] = {}
            return state
    return {
        "balance": START_BALANCE,
        "active_trades": {},
        "daily_pnl": 0.0,
        "current_day": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "last_scanned_ts": {},
        "wins": 0,
        "losses": 0,
    }


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def send_telegram(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"},
            timeout=10,
        )
    except Exception as e:
        print(f"Telegram Error: {e}")


def get_data(symbol, timeframe, limit=100):
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    return df


def check_smc_setup(symbol, df_1h, df_15m):
    price_1h = df_1h["close"].iloc[-1]
    ema50_1h = df_1h["ema50"].iloc[-1]
    trend_1h = "BULLISH" if price_1h > ema50_1h else "BEARISH"

    last = df_15m.iloc[-2]
    prev_20 = df_15m.iloc[-22:-2]
    prev_low = prev_20["low"].min()
    prev_high = prev_20["high"].max()
    avg_vol = prev_20["volume"].mean()

    setup = None
    if trend_1h == "BULLISH" and last["low"] < prev_low and last["close"] > prev_low and last["volume"] > avg_vol * 1.2:
        setup = "BUY_SWEEP"
    elif trend_1h == "BEARISH" and last["high"] > prev_high and last["close"] < prev_high and last["volume"] > avg_vol * 1.2:
        setup = "SELL_SWEEP"

    return {
        "symbol": symbol,
        "setup": setup,
        "candle_ts": int(last["ts"]),
        "trend_1h": trend_1h,
        "price": float(last["close"]),
        "low": float(last["low"]),
        "high": float(last["high"]),
        "volume_ratio": round(float(last["volume"] / avg_vol), 2) if avg_vol > 0 else 0.0,
    }


def ask_gemini_ai(info):
    asset_name = "GOLD (PAXG/USDT)" if info["symbol"] == "PAXG/USDT" else info["symbol"]
    prompt = f"""
    You are an institutional Smart Money Concepts (SMC) analyst.
    Analyze this {asset_name} setup:
    - 1H Trend: {info['trend_1h']}
    - Signal: {info['setup']}
    - Current Price: {info['price']}
    - Sweep Candle Low: {info['low']} | High: {info['high']}
    - Volume Spike Ratio: {info['volume_ratio']}x average
    Reply STRICTLY in JSON format:
    {{"decision": "APPROVE" or "SKIP", "confidence": 1-10, "reason": "short 1-line reason"}}
    """
    try:
        res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
        text = res.text.strip().replace("```json", "").replace("```", "")
        return json.loads(text)
    except Exception as e:
        return {"decision": "SKIP", "confidence": 0, "reason": f"AI Error: {e}"}


def process_symbol(symbol, state, now):
    label = "GOLD (PAXG/USDT)" if symbol == "PAXG/USDT" else symbol
    ticker = exchange.fetch_ticker(symbol)
    live_price = float(ticker["last"])

    # 1. Active trade TP/SL check
    if symbol in state["active_trades"]:
        t = state["active_trades"][symbol]
        result = None
        exit_price = None

        if t["side"] == "LONG":
            if live_price <= t["sl"]:
                result, exit_price = "SL_HIT", t["sl"]
            elif live_price >= t["tp"]:
                result, exit_price = "TP_HIT", t["tp"]
        else:
            if live_price >= t["sl"]:
                result, exit_price = "SL_HIT", t["sl"]
            elif live_price <= t["tp"]:
                result, exit_price = "TP_HIT", t["tp"]

        if result:
            pnl = (exit_price - t["entry"]) * t["qty"] if t["side"] == "LONG" else (t["entry"] - exit_price) * t["qty"]
            state["balance"] += pnl
            state["daily_pnl"] += pnl
            if pnl > 0:
                state["wins"] += 1
                emoji = "🎯"
            else:
                state["losses"] += 1
                emoji = "🛑"

            send_telegram(
                f"{emoji} <b>PAPER TRADE CLOSED ({result})</b>\n"
                f"Asset: <b>{label}</b>\n"
                f"Side: <b>{t['side']}</b> | Exit: ${exit_price:,.2f}\n"
                f"PnL: <b>{'+' if pnl >= 0 else ''}${pnl:,.2f}</b>\n"
                f"Balance: <b>${state['balance']:,.2f}</b>\n"
                f"Record: {state['wins']}W / {state['losses']}L"
            )
            del state["active_trades"][symbol]
        else:
            print(f"[{now}] [{label}] Tracking {t['side']} | Live: ${live_price:,.2f}")
        return

    # 2. Scan for new setup if no active trade for this symbol
    max_loss = state["balance"] * (DAILY_LOSS_LIMIT_PCT / 100.0)
    if state["daily_pnl"] <= -max_loss:
        print(f"[{now}] [{label}] Daily loss limit reached. Pausing.")
        return

    df_15m = get_data(symbol, TF_EXEC, 50)
    closed_ts = int(df_15m["ts"].iloc[-2])

    if closed_ts != state["last_scanned_ts"].get(symbol):
        state["last_scanned_ts"][symbol] = closed_ts
        df_1h = get_data(symbol, TF_TREND, 100)
        info = check_smc_setup(symbol, df_1h, df_15m)

        if info["setup"]:
            ai = ask_gemini_ai(info)
            if ai.get("decision") == "APPROVE" and ai.get("confidence", 0) >= 7:
                entry = info["price"]
                if info["setup"] == "BUY_SWEEP":
                    side, sl = "LONG", info["low"]
                    risk_unit = entry - sl
                    tp = entry + (risk_unit * REWARD_RATIO)
                else:
                    side, sl = "SHORT", info["high"]
                    risk_unit = sl - entry
                    tp = entry - (risk_unit * REWARD_RATIO)

                if risk_unit > 0:
                    risk_usd = state["balance"] * (RISK_PERCENT / 100.0)
                    qty = risk_usd / risk_unit
                    state["active_trades"][symbol] = {
                        "side": side, "entry": entry, "sl": sl, "tp": tp,
                        "qty": qty, "confidence": ai["confidence"], "reason": ai["reason"]
                    }
                    send_telegram(
                        f"✅ <b>NEW PAPER TRADE ({side})</b>\n"
                        f"Asset: <b>{label}</b>\n"
                        f"Entry: <b>${entry:,.2f}</b>\n"
                        f"SL: ${sl:,.2f} | TP: ${tp:,.2f}\n"
                        f"AI Score: <b>{ai['confidence']}/10</b>\n"
                        f"Reason: {ai['reason']}"
                    )
        else:
            print(f"[{now}] [{label}] Price: ${live_price:,.2f} | 1H: {info['trend_1h']} | No sweep.")
    else:
        print(f"[{now}] [{label}] Same 15m candle already scanned.")


def main():
    state = load_state()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if today != state["current_day"]:
        state["current_day"] = today
        state["daily_pnl"] = 0.0
        send_telegram(f"🌅 <b>New Day ({today})</b>\nDaily PnL reset. Balance: ${state['balance']:,.2f}")

    # One-time live proof test for Gemini AI + Telegram
    if not state.get("ai_tested"):
        try:
            test = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents="Reply with exact 2 words: AI CONNECTED",
            )
            ai_status = test.text.strip()
        except Exception as e:
            ai_status = f"Error: {e}"

        send_telegram(
            f"🤖 <b>Bot Alive & Live Check!</b>\n"
            f"🧠 Gemini AI: <b>{ai_status}</b>\n"
            f"📊 Pairs: BTC/USDT & GOLD (PAXG/USDT)\n"
            f"💰 Paper Balance: ${state['balance']:,.2f}"
        )
        state["ai_tested"] = True

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for symbol in SYMBOLS:
        try:
            process_symbol(symbol, state, now)
        except Exception as e:
            print(f"[{now}] Error on {symbol}: {e}")

    save_state(state)
if __name__ == "__main__":
    main()
    
