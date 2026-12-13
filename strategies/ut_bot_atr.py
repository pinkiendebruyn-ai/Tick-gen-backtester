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


class UTBotATR(BaseStrategy):
    def __init__(self, key_value=2.0, atr_period=10, **params):
        super().__init__(**params)
        self.key_value = key_value
        self.atr_period = atr_period

    def generate_signals(self, bars: pd.DataFrame) -> pd.DataFrame:
        out = bars.copy()
        close = bars["close"]
        high = bars["high"]
        low = bars["low"]
        atr = _atr(high, low, close, self.atr_period)
        n_loss = self.key_value * atr

        trail = pd.Series(np.nan, index=bars.index)
        # iterative trailing stop
        trail_vals = np.full(len(bars), np.nan)
        src = close.to_numpy(dtype=float)
        nloss = n_loss.to_numpy(dtype=float)
        for i in range(1, len(bars)):
            if np.isnan(nloss[i]):
                trail_vals[i] = trail_vals[i-1] if i > 0 else src[i]
                continue
            prev_trail = trail_vals[i-1]
            if np.isnan(prev_trail):
                prev_trail = src[i-1]
            if src[i] > prev_trail and src[i-1] > prev_trail:
                trail_vals[i] = max(prev_trail, src[i] - nloss[i])
            elif src[i] < prev_trail and src[i-1] < prev_trail:
                trail_vals[i] = min(prev_trail, src[i] + nloss[i])
            elif src[i] > prev_trail:
                trail_vals[i] = src[i] - nloss[i]
            else:
                trail_vals[i] = src[i] + nloss[i]
        trail = pd.Series(trail_vals, index=bars.index)

        # crossover detection
        cross_up = (close > trail) & (close.shift(1) <= trail.shift(1))
        cross_down = (close < trail) & (close.shift(1) >= trail.shift(1))

        signal = pd.Series(0, index=bars.index, dtype=int)
        long_cond = cross_up & (close > bars["ema_50"]) & (bars["cmf_20"] > 0)
        short_cond = cross_down & (close < bars["ema_50"]) & (bars["cmf_20"] < 0)
        signal[long_cond] = 1
        signal[short_cond] = -1

        stop_loss = pd.Series(np.nan, index=bars.index)
        take_profit = pd.Series(np.nan, index=bars.index)
        # trailing stop line as dynamic stop
        stop_loss[:] = trail
        atr14 = bars["atr_14"]
        take_profit[signal == 1] = bars["close"][signal == 1] + 3.0 * atr14[signal == 1]
        take_profit[signal == -1] = bars["close"][signal == -1] - 3.0 * atr14[signal == -1]

        out["signal"] = signal
        out["stop_loss"] = stop_loss
        out["take_profit"] = take_profit
        return out
