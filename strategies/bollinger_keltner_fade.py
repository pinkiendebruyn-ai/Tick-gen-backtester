import pandas as pd
import numpy as np
from .base import BaseStrategy


class BollingerMeanReversion(BaseStrategy):
    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        close = bars["close"]
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std(ddof=0)
        upper = sma20 + 2.5 * std20
        lower = sma20 - 2.5 * std20

        signal = pd.Series(0, index=bars.index, dtype=int)
        long_cond = (close < lower) & (bars["adx_14"] < 22)
        short_cond = (close > upper) & (bars["adx_14"] < 22)
        signal[long_cond] = 1
        signal[short_cond] = -1

        atr = bars["atr_14"]
        stop_loss = pd.Series(np.nan, index=bars.index)
        take_profit = pd.Series(np.nan, index=bars.index)
        stop_loss[signal == 1] = bars["close"][signal == 1] - 1.5 * atr[signal == 1]
        take_profit[signal == 1] = sma20[signal == 1]
        stop_loss[signal == -1] = bars["close"][signal == -1] + 1.5 * atr[signal == -1]
        take_profit[signal == -1] = sma20[signal == -1]

        out["signal"] = signal
        out["stop_loss"] = stop_loss
        out["take_profit"] = take_profit
        return out
