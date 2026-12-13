import pandas as pd
import numpy as np
from .base import BaseStrategy


class VWAPReversion(BaseStrategy):
    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        signal = pd.Series(0, index=bars.index, dtype=int)
        delta_flip_up = (bars["delta"] > 0) & (bars["delta"].shift(1) < 0)
        delta_flip_down = (bars["delta"] < 0) & (bars["delta"].shift(1) > 0)
        long_cond = (
            (bars["close"] < bars["vwap"] - 2.0 * bars["atr_14"]) &
            (bars["rsi_14"] < 28) &
            delta_flip_up
        )
        short_cond = (
            (bars["close"] > bars["vwap"] + 2.0 * bars["atr_14"]) &
            (bars["rsi_14"] > 72) &
            delta_flip_down
        )
        signal[long_cond] = 1
        signal[short_cond] = -1

        atr = bars["atr_14"]
        stop_loss = pd.Series(np.nan, index=bars.index)
        take_profit = pd.Series(np.nan, index=bars.index)
        stop_loss[signal == 1] = bars["close"][signal == 1] - 1.5 * atr[signal == 1]
        take_profit[signal == 1] = bars["vwap"][signal == 1]
        stop_loss[signal == -1] = bars["close"][signal == -1] + 1.5 * atr[signal == -1]
        take_profit[signal == -1] = bars["vwap"][signal == -1]

        out["signal"] = signal
        out["stop_loss"] = stop_loss
        out["take_profit"] = take_profit
        return out
