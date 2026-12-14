import pandas as pd
import numpy as np
from .base import BaseStrategy


class KeltnerChannelBreakout(BaseStrategy):
    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        close = bars["close"]
        ema20 = bars["ema_21"]
        atr = bars["atr_14"]
        upper = ema20 + 2.0 * atr
        lower = ema20 - 2.0 * atr
        vol_ma = bars["volume"].rolling(20).mean()
        vol_surge = bars["volume"] > 1.3 * vol_ma

        prev_close = close.shift(1)
        break_up = (close > upper) & (prev_close <= upper) & vol_surge
        break_down = (close < lower) & (prev_close >= lower) & vol_surge

        signal = pd.Series(0, index=bars.index, dtype=int)
        signal[break_up] = 1
        signal[break_down] = -1

        atr14 = bars["atr_14"]
        stop_loss = pd.Series(np.nan, index=bars.index)
        take_profit = pd.Series(np.nan, index=bars.index)
        stop_loss[signal == 1] = bars["close"][signal == 1] - 1.5 * atr14[signal == 1]
        take_profit[signal == 1] = bars["close"][signal == 1] + 3.0 * atr14[signal == 1]
        stop_loss[signal == -1] = bars["close"][signal == -1] + 1.5 * atr14[signal == -1]
        take_profit[signal == -1] = bars["close"][signal == -1] - 3.0 * atr14[signal == -1]

        out["signal"] = signal
        out["stop_loss"] = stop_loss
        out["take_profit"] = take_profit
        return out
