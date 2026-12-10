import os
import logging
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
)

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
PUBLIC_URL = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
PORT = int(os.environ.get("PORT", "10000"))
WEBHOOK_PATH = os.environ.get("WEBHOOK_PATH", "telegram").strip("/")
MIN_SCORE = float(os.getenv("MIN_SCORE", "4"))

if not PUBLIC_URL:
    raise RuntimeError("RENDER_EXTERNAL_URL is missing. Deploy as a Render Web Service.")

SYMBOLS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "JPY=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "CAD=X",
    "USD/CHF": "CHF=X",
}

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
)
log = logging.getLogger("QXAI")


def market_data(ticker: str):
    # Yahoo Finance is a public source; availability and latency are not guaranteed.
    df = yf.download(ticker, period="5d", interval="1m",
                     progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df if len(df) >= 60 else None


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-12)
    return 100 - (100 / (1 + rs))


def analyze(name, ticker):
    df = market_data(ticker)
    if df is None:
        return None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    rs = rsi(close)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(
        span=26, adjust=False
    ).mean()
    signal = macd.ewm(span=9, adjust=False).mean()

    i = -1
    score_up = int(ema9.iloc[i] > ema21.iloc[i] > ema50.iloc[i])
    score_down = int(ema9.iloc[i] < ema21.iloc[i] < ema50.iloc[i])
    score_up += int(macd.iloc[i] > signal.iloc[i])
    score_down += int(macd.iloc[i] < signal.iloc[i])
    score_up += int(50 < rs.iloc[i] < 68)
    score_down += int(32 < rs.iloc[i] < 50)

    body = close.iloc[i] - float(df["Open"].iloc[i])
    candle_range = max(float(high.iloc[i] - low.iloc[i]), 1e-9)
    score_up += int(body / candle_range > 0.45)
    score_down += int(body / candle_range < -0.45)

    if rs.iloc[i] >= 72 or rs.iloc[i] <= 28:
        return None

    direction = "CALL / UP" if score_up > score_down else "PUT / DOWN"
    score = max(score_up, score_down)
    if score < MIN_SCORE:
        return None

    return {
        "pair": name,
        "direction": direction,
        "score": score,
        "rsi": float(rs.iloc[i]),
        "price": float(close.iloc[i]),
        "time": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
    }


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    keyboard = [
        [InlineKeyboardButton("Scan Live Market", callback_data="scan")],
        [InlineKeyboardButton("Pairs", callback_data="pairs")],
        [InlineKeyboardButton("How it works", callback_data="help")],
    ]
    await update.effective_message.reply_text(
        "QXAI | Pocket Option Signal Assistant\n\n"
        "Live public FX feed only. OTC is disabled because no verified OTC "
        "feed/API is configured. Signals are research alerts, not guarantees.",
        reply_markup=InlineKeyboardMarkup(keyboard),
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(
        "QXAI checks EMA 9/21/50, MACD, RSI and candle momentum. "
        "The score is an indicator confluence score, NOT a win probability. "
        "Yahoo Finance data may be delayed or unavailable. OTC requires a "
        "separate authorized data source and is not fabricated."
    )


async def scan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.effective_message.reply_text("Scanning available FX pairs...")
    results = []
    for name, ticker in SYMBOLS.items():
        try:
            item = analyze(name, ticker)
            if item:
                results.append(item)
        except Exception:
            log.exception("Analysis failed for %s", name)

    if not results:
        await msg.edit_text("No high-confluence setup found. QXAI is waiting.")
        return

    results.sort(key=lambda x: x["score"], reverse=True)
    lines = ["QXAI | SETUP ALERTS", ""]
    for item in results[:5]:
        lines.append(
            f'{item["pair"]} — {item["direction"]}\n'
            f'Confluence: {item["score"]}/4 | RSI: {item["rsi"]:.1f}\n'
            f'Reference price: {item["price"]:.5f} | {item["time"]}\n'
        )
    lines.append("Not a win-rate claim. Verify on demo and track outcomes.")
    await msg.edit_text("\n".join(lines))


async def buttons(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    if query.data == "scan":
        await scan(update, context)
    elif query.data == "pairs":
        await query.edit_message_text(
            "Live pairs: " + ", ".join(SYMBOLS.keys()) +
            "\nOTC: unavailable until a verified feed is connected."
        )
    elif query.data == "help":
        await query.edit_message_text(
            "Analysis: EMA 9/21/50 + MACD + RSI + candle momentum. "
            "The score is not a probability or guaranteed accuracy."
        )


def main():
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("scan", scan))
    app.add_handler(CallbackQueryHandler(buttons))

    # Telegram verifies each webhook request using this secret header.
    # Use a separately generated secret stored as a Render environment variable.
    webhook_secret = os.environ["TELEGRAM_WEBHOOK_SECRET"]
    app.run_webhook(
        listen="0.0.0.0",
        port=PORT,
        url_path=WEBHOOK_PATH,
        webhook_url=f"{PUBLIC_URL}/{WEBHOOK_PATH}",
        secret_token=webhook_secret,
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
