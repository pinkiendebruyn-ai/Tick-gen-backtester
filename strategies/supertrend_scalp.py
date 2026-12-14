import pandas as pd
import numpy as np
from .base import BaseStrategy


def _atr(high, low, close, period):
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


class SuperTrendScalp(BaseStrategy):
    def __init__(self, atr_period=10, multiplier=3.0, **params):
        super().__init__(**params)
        self.atr_period = atr_period
        self.multiplier = multiplier

    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        high = bars["high"]
        low = bars["low"]
        close = bars["close"]
        atr = _atr(high, low, close, self.atr_period)
        hl2 = (high + low) / 2.0
        upper_band = hl2 + self.multiplier * atr
        lower_band = hl2 - self.multiplier * atr

        final_upper = upper_band.copy()
        final_lower = lower_band.copy()
        for i in range(1, len(bars)):
            if close.iloc[i - 1] <= final_upper.iloc[i - 1]:
                final_upper.iloc[i] = min(upper_band.iloc[i], final_upper.iloc[i - 1])
            else:
                final_upper.iloc[i] = upper_band.iloc[i]
            if close.iloc[i - 1] >= final_lower.iloc[i - 1]:
                final_lower.iloc[i] = max(lower_band.iloc[i], final_lower.iloc[i - 1])
            else:
                final_lower.iloc[i] = lower_band.iloc[i]

        supertrend = pd.Series(np.nan, index=bars.index)
        direction = pd.Series(0, index=bars.index, dtype=int)
        for i in range(len(bars)):
            if i == 0:
                direction.iloc[i] = 1
                supertrend.iloc[i] = final_lower.iloc[i]
                continue
            if direction.iloc[i - 1] == 1:
                if close.iloc[i] < final_lower.iloc[i - 1]:
                    direction.iloc[i] = -1
                    supertrend.iloc[i] = final_upper.iloc[i]
                else:
                    direction.iloc[i] = 1
                    supertrend.iloc[i] = final_lower.iloc[i]
            else:
                if close.iloc[i] > final_upper.iloc[i - 1]:
                    direction.iloc[i] = 1
                    supertrend.iloc[i] = final_lower.iloc[i]
                else:
                    direction.iloc[i] = -1
                    supertrend.iloc[i] = final_upper.iloc[i]

        flip_up = (direction == 1) & (direction.shift(1) == -1)
        flip_down = (direction == -1) & (direction.shift(1) == 1)

        signal = pd.Series(0, index=bars.index, dtype=int)
        long_cond = flip_up & (close > bars["vwap"])
        short_cond = flip_down & (close < bars["vwap"])
        signal[long_cond] = 1
        signal[short_cond] = -1

        atr14 = bars["atr_14"]
        stop_loss = pd.Series(np.nan, index=bars.index)
        take_profit = pd.Series(np.nan, index=bars.index)
        stop_loss[:] = supertrend
        take_profit[signal == 1] = bars["close"][signal == 1] + 3.0 * atr14[signal == 1]
        take_profit[signal == -1] = bars["close"][signal == -1] - 3.0 * atr14[signal == -1]

        out["signal"] = signal
        out["stop_loss"] = stop_loss
        out["take_profit"] = take_profit
        return out
