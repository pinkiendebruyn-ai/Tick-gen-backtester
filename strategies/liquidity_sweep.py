import pandas as pd
import numpy as np
from .base import BaseStrategy


class LiquiditySweepReversal(BaseStrategy):
    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        high = bars["high"]
        low = bars["low"]
        close = bars["close"]
        delta = bars["delta"]
        atr = bars["atr_14"]

        prev_high = high.rolling(20).max().shift(1)
        prev_low = low.rolling(20).min().shift(1)

        # wick sweep beyond swing high/low then close back inside
        sweep_high = (high > prev_high) & (close < prev_high)
        sweep_low = (low < prev_low) & (close > prev_low)

        # sharp delta reversal / absorption
        delta_ma = delta.abs().rolling(20).mean()
        strong = delta.abs() > 1.5 * delta_ma
        reversal = np.sign(delta) != np.sign(delta.shift(1))

        long_cond = sweep_low & strong & reversal & (delta > 0)
        short_cond = sweep_high & strong & reversal & (delta < 0)

        signal = pd.Series(0, index=bars.index, dtype=int)
        signal[long_cond.fillna(False)] = 1
        signal[short_cond.fillna(False)] = -1

        vwap = bars["vwap"]
        stop_loss = pd.Series(np.nan, index=bars.index)
        take_profit = pd.Series(np.nan, index=bars.index)
        stop_loss[signal == 1] = bars["close"][signal == 1] - 1.5 * atr[signal == 1]
        tp_long = vwap[signal == 1]
        tp_long = tp_long.fillna(bars["close"][signal == 1] + 2.0 * atr[signal == 1])
        take_profit[signal == 1] = tp_long
        stop_loss[signal == -1] = bars["close"][signal == -1] + 1.5 * atr[signal == -1]
        tp_short = vwap[signal == -1]
        tp_short = tp_short.fillna(bars["close"][signal == -1] - 2.0 * atr[signal == -1])
        take_profit[signal == -1] = tp_short

        out["signal"] = signal
        out["stop_loss"] = stop_loss
        out["take_profit"] = take_profit
        return out
