import pandas as pd
import numpy as np
from .base import BaseStrategy


class OpeningRangeBreakout(BaseStrategy):
    def __init__(self, session_start_hour=9, **params):
        super().__init__(**params)
        self.session_start_hour = session_start_hour

    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        idx = bars.index
        hour = idx.hour
        minute = idx.minute
        start = self.session_start_hour
        # opening range first 30 minutes
        in_or = (hour == start) & (minute < 30)
        orb_high = bars["high"].where(in_or).groupby(idx.date).transform("max")
        orb_low = bars["low"].where(in_or).groupby(idx.date).transform("min")

        vol_ma = bars["volume"].rolling(20).mean()
        vol_ok = bars["volume"] > 1.3 * vol_ma

        prev_close = bars["close"].shift(1)
        long_break = (bars["close"] > orb_high) & (prev_close <= orb_high) & vol_ok & (bars["avg_obi"] > 0.1)
        short_break = (bars["close"] < orb_low) & (prev_close >= orb_low) & vol_ok & (bars["avg_obi"] < -0.1)

        signal = pd.Series(0, index=bars.index, dtype=int)
        signal[long_break.fillna(False)] = 1
        signal[short_break.fillna(False)] = -1

        atr = bars["atr_14"]
        stop_loss = pd.Series(np.nan, index=bars.index)
        take_profit = pd.Series(np.nan, index=bars.index)
        stop_loss[signal == 1] = bars["close"][signal == 1] - 1.5 * atr[signal == 1]
        take_profit[signal == 1] = bars["close"][signal == 1] + 2.0 * atr[signal == 1]
        # long stop could be orb_low; use min
        stop_loss[signal == 1] = np.minimum(stop_loss[signal == 1], orb_low[signal == 1] - 0.5 * atr[signal == 1])
        stop_loss[signal == -1] = bars["close"][signal == -1] + 1.5 * atr[signal == -1]
        take_profit[signal == -1] = bars["close"][signal == -1] - 2.0 * atr[signal == -1]
        stop_loss[signal == -1] = np.maximum(stop_loss[signal == -1], orb_high[signal == -1] + 0.5 * atr[signal == -1])

        out["signal"] = signal
        out["stop_loss"] = stop_loss
        out["take_profit"] = take_profit
        return out
