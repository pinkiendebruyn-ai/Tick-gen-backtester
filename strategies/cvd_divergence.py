import pandas as pd
import numpy as np
from .base import BaseStrategy


class CVDDivergence(BaseStrategy):
    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        window = 10
        prev_low = bars["low"].rolling(window).min().shift(1)
        prev_cvd_low = bars["cvd"].rolling(window).min().shift(1)
        prev_high = bars["high"].rolling(window).max().shift(1)
        prev_cvd_high = bars["cvd"].rolling(window).max().shift(1)

        bull_div = (bars["low"] < prev_low) & (bars["cvd"] > prev_cvd_low) & (bars["ema_21"] > bars["ema_50"])
        bear_div = (bars["high"] > prev_high) & (bars["cvd"] < prev_cvd_high) & (bars["ema_21"] < bars["ema_50"])

        signal = pd.Series(0, index=bars.index, dtype=int)
        signal[bull_div.fillna(False)] = 1
        signal[bear_div.fillna(False)] = -1

        atr = bars["atr_14"]
        stop_loss = pd.Series(np.nan, index=bars.index)
        take_profit = pd.Series(np.nan, index=bars.index)
        stop_loss[signal == 1] = bars["close"][signal == 1] - 2.0 * atr[signal == 1]
        take_profit[signal == 1] = bars["close"][signal == 1] + 4.0 * atr[signal == 1]
        stop_loss[signal == -1] = bars["close"][signal == -1] + 2.0 * atr[signal == -1]
        take_profit[signal == -1] = bars["close"][signal == -1] - 4.0 * atr[signal == -1]

        out["signal"] = signal
        out["stop_loss"] = stop_loss
        out["take_profit"] = take_profit
        return out
