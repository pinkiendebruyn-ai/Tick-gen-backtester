import pandas as pd
import numpy as np
from .base import BaseStrategy


class SqueezeMomentum(BaseStrategy):
    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        close = bars["close"]
        high = bars["high"]
        low = bars["low"]
        volume = bars["volume"]

        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std(ddof=0)
        bb_upper = sma20 + 2.0 * std20
        bb_lower = sma20 - 2.0 * std20

        atr = bars["atr_14"]
        kc_mid = sma20
        kc_upper = kc_mid + 1.5 * atr
        kc_lower = kc_mid - 1.5 * atr

        squeeze_on = (bb_upper < kc_upper) & (bb_lower > kc_lower)
        squeeze_release = squeeze_on.shift(1).fillna(False) & (~squeeze_on)

        momentum = close - sma20
        mom_cross_up = (momentum > 0) & (momentum.shift(1) <= 0)
        mom_cross_down = (momentum < 0) & (momentum.shift(1) >= 0)

        delta = bars["delta"]
        strong_delta = delta.abs() > delta.abs().rolling(20).mean()

        long_cond = squeeze_release & mom_cross_up & strong_delta & (delta > 0)
        short_cond = squeeze_release & mom_cross_down & strong_delta & (delta < 0)

        signal = pd.Series(0, index=bars.index, dtype=int)
        signal[long_cond.fillna(False)] = 1
        signal[short_cond.fillna(False)] = -1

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
