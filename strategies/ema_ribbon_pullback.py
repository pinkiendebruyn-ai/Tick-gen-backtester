import pandas as pd
import numpy as np
from .base import BaseStrategy


class EMARibbonPullback(BaseStrategy):
    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        signal = pd.Series(0, index=bars.index, dtype=int)
        long_cond = (
            (bars["ema_9"] > bars["ema_21"]) &
            (bars["ema_21"] > bars["ema_50"]) &
            (bars["adx_14"] > 20) &
            (bars["cmf_20"] > 0) &
            (bars["rsi_14"] < 52)
        )
        short_cond = (
            (bars["ema_9"] < bars["ema_21"]) &
            (bars["ema_21"] < bars["ema_50"]) &
            (bars["adx_14"] > 20) &
            (bars["cmf_20"] < 0) &
            (bars["rsi_14"] > 48)
        )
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
