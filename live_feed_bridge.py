import asyncio
import json
import time

import pandas as pd
import requests
import websockets
import yfinance as yf

YFINANCE_SYMBOLS = {
    "USDZAR_FX": "USDZAR=X",
    "JSE_TOP40": "^J200.JO",
}


async def _binance_collect(duration_seconds: float):
    url = "wss://fstream.binance.com/stream?streams=btcusdt@aggTrade/btcusdt@bookTicker"
    rows = []
    latest_bid = None
    latest_ask = None
    end_time = time.time() + duration_seconds
    async with websockets.connect(url, ping_interval=20, ping_timeout=20) as websocket:
        while time.time() < end_time:
            remaining = end_time - time.time()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(websocket.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            payload = json.loads(raw).get("data", {})
            event = payload.get("e")
            if event == "bookTicker":
                latest_bid = float(payload["b"])
                latest_ask = float(payload["a"])
                mid = (latest_bid + latest_ask) / 2.0
                rows.append(
                    {
                        "timestamp_ms": int(payload.get("T", time.time() * 1000)),
                        "price": mid,
                        "bid": latest_bid,
                        "ask": latest_ask,
                        "buy_vol": 0.0,
                        "sell_vol": 0.0,
                    }
                )
            elif event == "aggTrade":
                price = float(payload["p"])
                qty = float(payload["q"])
                is_buyer_maker = bool(payload.get("m", False))
                bid = latest_bid if latest_bid is not None else price
                ask = latest_ask if latest_ask is not None else price
                rows.append(
                    {
                        "timestamp_ms": int(payload.get("T", time.time() * 1000)),
                        "price": price,
                        "bid": bid,
                        "ask": ask,
                        "buy_vol": 0.0 if is_buyer_maker else qty,
                        "sell_vol": qty if is_buyer_maker else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def fetch_binance_btcusdt(duration_seconds: float = 15.0) -> pd.DataFrame:
    return asyncio.run(_binance_collect(duration_seconds))


def fetch_yfinance_intraday(symbol: str, period: str = "1d", interval: str = "1m") -> pd.DataFrame:
    frame = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
    if frame is None or frame.empty:
        return pd.DataFrame()
    frame = frame.reset_index()
    time_col = "Datetime" if "Datetime" in frame.columns else frame.columns[0]
    frame["timestamp_ms"] = pd.to_datetime(frame[time_col], utc=True).astype("int64") // 10**6
    frame["price"] = frame["Close"].astype(float)
    frame["bid"] = frame["price"]
    frame["ask"] = frame["price"]
    if "Volume" in frame.columns:
        frame["buy_vol"] = frame["Volume"].astype(float) / 2.0
        frame["sell_vol"] = frame["Volume"].astype(float) / 2.0
    else:
        frame["buy_vol"] = 0.0
        frame["sell_vol"] = 0.0
    return frame[["timestamp_ms", "price", "bid", "ask", "buy_vol", "sell_vol"]]


def fetch_live_feed(asset: str, duration_seconds: float = 15.0) -> pd.DataFrame:
    if asset == "BTCUSDT_PERP":
        return fetch_binance_btcusdt(duration_seconds)
    symbol = YFINANCE_SYMBOLS.get(asset)
    if symbol is not None:
        return fetch_yfinance_intraday(symbol)
    return pd.DataFrame()


if __name__ == "__main__":
    for asset_name in ("BTCUSDT_PERP", "USDZAR_FX"):
        print(f"Smoke testing {asset_name}...")
        frame = fetch_live_feed(asset_name, duration_seconds=5.0 if asset_name == "BTCUSDT_PERP" else 0)
        print(asset_name, frame.shape, list(frame.columns))
