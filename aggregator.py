import numpy as np
import pandas as pd

COLS = ["timestamp_ms", "bid", "ask", "last_price", "bid_size", "ask_size",
        "buy_vol", "sell_vol", "regime"]


def _rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(high, low, close, period=14):
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def _adx(high, low, close, period=14):
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=1.0 / period, adjust=False).mean() / (atr + 1e-12)
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=1.0 / period, adjust=False).mean() / (atr + 1e-12)
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12) * 100.0
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx


def aggregate_ticks_to_bars(tick_array: np.ndarray, timeframe: str = "1min", session_start_hour: int = 9) -> pd.DataFrame:
    df = pd.DataFrame(tick_array, columns=COLS)
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms")
    df["spread"] = df["ask"] - df["bid"]
    denom = df["bid_size"] + df["ask_size"]
    df["obi"] = (df["bid_size"] - df["ask_size"]) / (denom + 1e-12)

    df = df.set_index("timestamp")

    agg = pd.DataFrame()
    agg["open"] = df["last_price"].resample(timeframe).first()
    agg["high"] = df["last_price"].resample(timeframe).max()
    agg["low"] = df["last_price"].resample(timeframe).min()
    agg["close"] = df["last_price"].resample(timeframe).last()
    agg["bid_close"] = df["bid"].resample(timeframe).last()
    agg["ask_close"] = df["ask"].resample(timeframe).last()
    agg["avg_spread"] = df["spread"].resample(timeframe).mean()
    agg["avg_obi"] = df["obi"].resample(timeframe).mean()
    agg["regime"] = df["regime"].resample(timeframe).last()
    agg["buy_vol"] = df["buy_vol"].resample(timeframe).sum()
    agg["sell_vol"] = df["sell_vol"].resample(timeframe).sum()
    agg["volume"] = agg["buy_vol"] + agg["sell_vol"]

    agg = agg.dropna(subset=["open", "close"])

    agg["delta"] = agg["buy_vol"] - agg["sell_vol"]
    agg["cvd"] = agg["delta"].cumsum()

    # session vwap (causal cumulative, resets at session_start_hour)
    vol = agg["volume"].replace(0, np.nan)
    pv = agg["close"] * agg["volume"]
    session_day = (agg.index - pd.Timedelta(hours=session_start_hour)).date
    agg["vwap"] = (pv.groupby(session_day).cumsum()) / (agg["volume"].groupby(session_day).cumsum().replace(0, np.nan))

    agg["ema_9"] = agg["close"].ewm(span=9, adjust=False).mean()
    agg["ema_21"] = agg["close"].ewm(span=21, adjust=False).mean()
    agg["ema_50"] = agg["close"].ewm(span=50, adjust=False).mean()
    agg["rsi_14"] = _rsi(agg["close"], 14)
    agg["atr_14"] = _atr(agg["high"], agg["low"], agg["close"], 14)
    agg["adx_14"] = _adx(agg["high"], agg["low"], agg["close"], 14)

    # CMF 20
    mfm = ((agg["close"] - agg["low"]) - (agg["high"] - agg["close"])) / (agg["high"] - agg["low"] + 1e-12)
    mfv = mfm * agg["volume"]
    agg["cmf_20"] = mfv.rolling(20).sum() / (agg["volume"].rolling(20).sum() + 1e-12)

    agg = agg.dropna().copy()
    return agg
