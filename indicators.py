import numpy as np
import pandas as pd


def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def ema_9(bars):
    return bars["close"].ewm(span=9, adjust=False).mean()


def ema_21(bars):
    return bars["close"].ewm(span=21, adjust=False).mean()


def ema_50(bars):
    return bars["close"].ewm(span=50, adjust=False).mean()


def ema_200(bars):
    return bars["close"].ewm(span=200, adjust=False).mean()


def causal_vwap(bars):
    return bars["vwap"]


def vwap_bands(bars, multiplier=2.0):
    session = bars.index.date
    pv = bars["close"] * bars["volume"]
    cum_pv = pv.groupby(session).cumsum()
    cum_v = bars["volume"].groupby(session).cumsum()
    vwap = cum_pv / cum_v.replace(0, np.nan)
    sq = ((bars["close"] - vwap) ** 2 * bars["volume"]).groupby(session).cumsum()
    std = np.sqrt(sq / cum_v.replace(0, np.nan))
    return vwap + multiplier * std, vwap - multiplier * std


def bollinger_bands(bars, period=20, multiplier=2.0):
    mid = bars["close"].rolling(period).mean()
    std = bars["close"].rolling(period).std(ddof=0)
    return mid + multiplier * std, mid, mid - multiplier * std


def keltner_channels(bars, period=20, multiplier=1.5):
    mid = bars["close"].ewm(span=period, adjust=False).mean()
    atr = bars["atr_14"]
    return mid + multiplier * atr, mid, mid - multiplier * atr


def supertrend(bars, period=10, multiplier=3.0):
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    hl2 = (high + low) / 2.0
    upper = hl2 + multiplier * atr
    lower = hl2 - multiplier * atr
    final_upper = upper.copy()
    final_lower = lower.copy()
    for i in range(1, len(bars)):
        if close.iloc[i - 1] <= final_upper.iloc[i - 1]:
            final_upper.iloc[i] = min(upper.iloc[i], final_upper.iloc[i - 1])
        else:
            final_upper.iloc[i] = upper.iloc[i]
        if close.iloc[i - 1] >= final_lower.iloc[i - 1]:
            final_lower.iloc[i] = max(lower.iloc[i], final_lower.iloc[i - 1])
        else:
            final_lower.iloc[i] = lower.iloc[i]
    direction = pd.Series(1, index=bars.index, dtype=int)
    st_line = pd.Series(np.nan, index=bars.index)
    for i in range(len(bars)):
        if i == 0:
            direction.iloc[i] = 1
            st_line.iloc[i] = final_lower.iloc[i]
            continue
        if direction.iloc[i - 1] == 1:
            if close.iloc[i] < final_lower.iloc[i - 1]:
                direction.iloc[i] = -1
                st_line.iloc[i] = final_upper.iloc[i]
            else:
                direction.iloc[i] = 1
                st_line.iloc[i] = final_lower.iloc[i]
        else:
            if close.iloc[i] > final_upper.iloc[i - 1]:
                direction.iloc[i] = 1
                st_line.iloc[i] = final_lower.iloc[i]
            else:
                direction.iloc[i] = -1
                st_line.iloc[i] = final_upper.iloc[i]
    return st_line, direction


def donchian_channels(bars, period=20):
    upper = bars["high"].rolling(period).max()
    lower = bars["low"].rolling(period).min()
    mid = (upper + lower) / 2.0
    return upper, mid, lower


def ichimoku_cloud(bars):
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2.0
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2.0
    span_a = ((tenkan + kijun) / 2.0).shift(26)
    span_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2.0).shift(26)
    chikou = close.shift(-26)
    return {"tenkan": tenkan, "kijun": kijun, "span_a": span_a, "span_b": span_b, "chikou": chikou}


def spread_envelope(bars):
    mid = bars["close"]
    half = bars["avg_spread"] / 2.0 if "avg_spread" in bars.columns else pd.Series(0, index=bars.index)
    return mid + half, mid - half, bars.get("bid_close", mid), bars.get("ask_close", mid)


def rsi(bars, period=14):
    close = bars["close"]
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def macd(bars, fast=12, slow=26, signal=9):
    close = bars["close"]
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def stochastic_rsi(bars, period=14, smooth_k=3, smooth_d=3):
    rsi_vals = rsi(bars, period)
    min_rsi = rsi_vals.rolling(period).min()
    max_rsi = rsi_vals.rolling(period).max()
    stoch = (rsi_vals - min_rsi) / (max_rsi - min_rsi + 1e-12) * 100.0
    k = stoch.rolling(smooth_k).mean()
    d = k.rolling(smooth_d).mean()
    return k, d


def chaikin_money_flow(bars, period=20):
    if "cmf_20" in bars.columns:
        return bars["cmf_20"]
    mfm = ((bars["close"] - bars["low"]) - (bars["high"] - bars["close"])) / (bars["high"] - bars["low"] + 1e-12)
    mfv = mfm * bars["volume"]
    return mfv.rolling(period).sum() / (bars["volume"].rolling(period).sum() + 1e-12)


def adx(bars, period=14):
    if "adx_14" in bars.columns:
        return bars["adx_14"]
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=bars.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=bars.index)
    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / (atr + 1e-12)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / (atr + 1e-12)
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12) * 100.0
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()


def order_book_imbalance(bars):
    return bars["avg_obi"] if "avg_obi" in bars.columns else pd.Series(0, index=bars.index)


def cvd(bars):
    return bars["cvd"] if "cvd" in bars.columns else bars["delta"].cumsum()


def heikin_ashi(bars):
    ha_close = (bars["open"] + bars["high"] + bars["low"] + bars["close"]) / 4.0
    ha_open = pd.Series(index=bars.index, dtype=float)
    ha_open.iloc[0] = (bars["open"].iloc[0] + bars["close"].iloc[0]) / 2.0
    for i in range(1, len(bars)):
        ha_open.iloc[i] = (ha_open.iloc[i - 1] + ha_close.iloc[i - 1]) / 2.0
    ha_high = pd.concat([bars["high"], ha_open, ha_close], axis=1).max(axis=1)
    ha_low = pd.concat([bars["low"], ha_open, ha_close], axis=1).min(axis=1)
    return ha_open, ha_high, ha_low, ha_close


PRICE_OVERLAYS = [
    "EMA 9", "EMA 21", "EMA 50", "EMA 200", "Causal VWAP", "VWAP +/- 2 SD Bands",
    "Bollinger Bands (20, 2.0)", "Keltner Channels (20, 1.5)", "SuperTrend (10, 3.0)",
    "Donchian Channels (20)", "Ichimoku Cloud", "Bid/Ask Spread Envelope",
]

LOWER_INDICATORS = [
    "CVD + Delta Bars", "RSI (14)", "MACD (12, 26, 9)", "Stochastic RSI",
    "Chaikin Money Flow (CMF 20)", "ADX (14)", "Order Book Imbalance (OBI)",
]
