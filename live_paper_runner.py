import argparse
import csv
import json
import os
import time

import numpy as np
import pandas as pd

from asset_profiles import ASSET_PROFILES
from aggregator import aggregate_ticks_to_bars
from lob_engine import generate_synthetic_ticks
from strategies.obi_momentum import OBIMomentum
from strategies.vwap_reversion import VWAPReversion
from strategies.cvd_divergence import CVDDivergence
from strategies.orb_breakout import OpeningRangeBreakout
from strategies.ut_bot_atr import UTBotATR
from strategies.squeeze_momentum import SqueezeMomentum
from strategies.liquidity_sweep import LiquiditySweepReversal
from strategies.ema_ribbon_pullback import EMARibbonPullback
from strategies.bollinger_keltner_fade import BollingerMeanReversion
from strategies.macd_delta_cross import MACDOrderFlowCross
from strategies.supertrend_scalp import SuperTrendScalp
from strategies.keltner_breakout import KeltnerChannelBreakout

STRATEGY_MAP = {
    "OBIMomentum": OBIMomentum,
    "VWAPReversion": VWAPReversion,
    "CVDDivergence": CVDDivergence,
    "OpeningRangeBreakout": OpeningRangeBreakout,
    "UTBotATR": UTBotATR,
    "SqueezeMomentum": SqueezeMomentum,
    "LiquiditySweepReversal": LiquiditySweepReversal,
    "EMARibbonPullback": EMARibbonPullback,
    "BollingerMeanReversion": BollingerMeanReversion,
    "MACDOrderFlowCross": MACDOrderFlowCross,
    "SuperTrendScalp": SuperTrendScalp,
    "KeltnerChannelBreakout": KeltnerChannelBreakout,
}

OUT_CSV = os.path.join("output", "paper_trading_log.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", default="NQ_FUTURES")
    parser.add_argument("--strategy", default=None)
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--chunk-seconds", type=float, default=5.0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--initial-capital", type=float, default=100000.0)
    args = parser.parse_args()

    with open(os.path.join("config", "champions.json")) as f:
        champions = json.load(f)
    if args.asset not in champions:
        raise SystemExit(f"Unknown asset {args.asset}")
    champ = dict(champions[args.asset])
    if args.strategy is not None:
        champ["strategy"] = args.strategy
    profile = ASSET_PROFILES[args.asset]

    strategy_cls = STRATEGY_MAP[champ["strategy"]]
    if champ["strategy"] == "OpeningRangeBreakout":
        strategy = strategy_cls(session_start_hour=profile["session_hours"][0])
    else:
        strategy = strategy_cls()

    duration_seconds = args.hours * 3600.0
    n_ticks = int(duration_seconds * profile["base_intensity"] * 1.2)
    ticks = generate_synthetic_ticks(
        n_ticks,
        start_price=profile["start_price"],
        tick_size=profile["tick_size"],
        base_intensity=profile["base_intensity"],
        alpha=profile["alpha"],
        beta=profile["beta"],
        session_start_hour=profile["session_hours"][0],
        session_end_hour=profile["session_hours"][1],
    )
    ticks[:, 0] = ticks[:, 0] + float(int(time.time() * 1000))

    os.makedirs("output", exist_ok=True)
    f = open(OUT_CSV, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["timestamp", "asset", "strategy", "timeframe", "event", "side",
                    "price", "units", "pnl", "running_pnl", "capital"])
    f.flush()

    in_pos = False
    side = 0
    entry_price = 0.0
    stop = 0.0
    tp = 0.0
    units = 1.0
    entry_time = None
    capital = args.initial_capital
    running_pnl = 0.0
    last_bar_count = 0
    buffer = np.empty((0, ticks.shape[1]), dtype=ticks.dtype)

    chunk_ticks = max(1, int(profile["base_intensity"] * args.chunk_seconds))
    total_chunks = int(np.ceil(len(ticks) / chunk_ticks))

    for c in range(total_chunks):
        chunk = ticks[c * chunk_ticks:(c + 1) * chunk_ticks]
        if len(chunk) == 0:
            break
        buffer = np.vstack([buffer, chunk])
        bars = aggregate_ticks_to_bars(buffer, champ["timeframe"],
                                      session_start_hour=profile["session_hours"][0])
        if len(bars) <= last_bar_count:
            if args.sleep > 0:
                time.sleep(args.sleep)
            continue

        signals = strategy.generate_signals(bars)
        new_signals = signals.iloc[last_bar_count:]

        for idx in range(last_bar_count, len(bars)):
            row = bars.iloc[idx]
            sig = int(signals["signal"].iloc[idx]) if not pd.isna(signals["signal"].iloc[idx]) else 0
            sl = signals["stop_loss"].iloc[idx]
            tpv = signals["take_profit"].iloc[idx]
            ts = bars.index[idx]
            bid_close = float(row["bid_close"])
            ask_close = float(row["ask_close"])
            atr_val = float(row["atr_14"]) if not pd.isna(row["atr_14"]) else 0.0
            avg_spread = float(row["avg_spread"]) if not pd.isna(row["avg_spread"]) else 0.0

            if in_pos:
                exit_price = None
                if side == 1:
                    exec_px = bid_close - profile["slippage_ticks"]
                    if exec_px <= stop or exec_px >= tp or sig == -1:
                        exit_price = exec_px
                else:
                    exec_px = ask_close + profile["slippage_ticks"]
                    if exec_px >= stop or exec_px <= tp or sig == 1:
                        exit_price = exec_px
                if exit_price is not None:
                    if side == 1:
                        pnl = (exit_price - entry_price) * units
                    else:
                        pnl = (entry_price - exit_price) * units
                    cost = profile["commission_per_unit"] * units
                    pnl -= cost
                    capital += pnl
                    running_pnl += pnl
                    writer.writerow([ts, args.asset, champ["strategy"], champ["timeframe"],
                                    "EXIT", "long" if side == 1 else "short",
                                    round(exit_price, 6), units, round(pnl, 6),
                                    round(running_pnl, 6), round(capital, 6)])
                    f.flush()
                    in_pos = False
                    side = 0

            if (not in_pos) and sig != 0:
                if atr_val <= 0 or (avg_spread + profile["slippage_ticks"] * 2.0) > 0.25 * atr_val:
                    pass
                else:
                    if sig == 1:
                        entry_price = ask_close + profile["slippage_ticks"]
                        if not (pd.isna(sl) or pd.isna(tpv)):
                            stop = float(sl)
                            tp = float(tpv)
                            if stop < entry_price < tp:
                                in_pos = True
                                side = 1
                                entry_time = ts
                                writer.writerow([ts, args.asset, champ["strategy"], champ["timeframe"],
                                                "ENTRY", "long", round(entry_price, 6), units, 0.0,
                                                round(running_pnl, 6), round(capital, 6)])
                                f.flush()
                    else:
                        entry_price = bid_close - profile["slippage_ticks"]
                        if not (pd.isna(sl) or pd.isna(tpv)):
                            stop = float(sl)
                            tp = float(tpv)
                            if tp < entry_price < stop:
                                in_pos = True
                                side = -1
                                entry_time = ts
                                writer.writerow([ts, args.asset, champ["strategy"], champ["timeframe"],
                                                "ENTRY", "short", round(entry_price, 6), units, 0.0,
                                                round(running_pnl, 6), round(capital, 6)])
                                f.flush()

        last_bar_count = len(bars)
        if args.sleep > 0:
            time.sleep(args.sleep)

    # close open position at end
    if in_pos and len(bars) > 0:
        row = bars.iloc[-1]
        if side == 1:
            exit_price = float(row["bid_close"]) - profile["slippage_ticks"]
            pnl = (exit_price - entry_price) * units
        else:
            exit_price = float(row["ask_close"]) + profile["slippage_ticks"]
            pnl = (entry_price - exit_price) * units
        cost = profile["commission_per_unit"] * units
        pnl -= cost
        capital += pnl
        running_pnl += pnl
        writer.writerow([bars.index[-1], args.asset, champ["strategy"], champ["timeframe"],
                        "EXIT", "long" if side == 1 else "short",
                        round(exit_price, 6), units, round(pnl, 6),
                        round(running_pnl, 6), round(capital, 6)])
        f.flush()

    f.close()
    print(f"Paper trading complete. Log: {OUT_CSV}")
    print(f"Final capital: {capital:.2f} | Running PnL: {running_pnl:.2f}")


if __name__ == "__main__":
    main()
