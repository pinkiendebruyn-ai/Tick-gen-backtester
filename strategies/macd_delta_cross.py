import pandas as pd
import numpy as np
from .base import BaseStrategy


class MACDOrderFlowCross(BaseStrategy):
    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        close = bars["close"]
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal_line = macd.ewm(span=9, adjust=False).mean()

        cross_up = (macd > signal_line) & (macd.shift(1) <= signal_line.shift(1))
        cross_down = (macd < signal_line) & (macd.shift(1) >= signal_line.shift(1))

        signal = pd.Series(0, index=bars.index, dtype=int)
        long_cond = cross_up & (macd > 0) & (bars["delta"] > 0) & (bars["avg_obi"] > 0.1)
        short_cond = cross_down & (macd < 0) & (bars["delta"] < 0) & (bars["avg_obi"] < -0.1)
        signal[long_cond] = 1
        signal[short_cond] = -1

        atr = bars["atr_14"]
        stop_loss = pd.Series(np.nan, index=bars.index)
        take_profit = pd.Series(np.nan, index=bars.index)
        stop_loss[signal == 1] = bars["close"][signal == 1] - 1.5 * atr[signal == 1]
        take_profit[signal == 1] = bars["close"][signal == 1] + 3.0 * atr[signal == 1]
        stop_loss[signal == -1] = bars["close"][signal == -1] + 1.5 * atr[signal == -1]
        take_profit[signal == -1] = bars["close"][signal == -1] - 3.0 * atr[signal == -1]

        out["signal"] = signal
        out["stop_loss"] = stop_loss
        out["take_profit"] = take_profit
        return out
