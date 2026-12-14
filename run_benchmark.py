import time
import argparse
import os
import numpy as np
import pandas as pd

from asset_profiles import ASSET_PROFILES
from lob_engine import generate_synthetic_ticks
from aggregator import aggregate_ticks_to_bars
from backtester import run_backtest
from strategies.obi_momentum import OBIMomentum
from strategies.vwap_reversion import VWAPReversion
from strategies.cvd_divergence import CVDDivergence
from strategies.orb_breakout import OpeningRangeBreakout
from strategies.ut_bot_atr import UTBotATR
from strategies.squeeze_momentum import SqueezeMomentum
from strategies.liquidity_sweep import LiquiditySweepReversal

OUT = "output"
os.makedirs(OUT, exist_ok=True)

import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--ticks", type=int, default=8_000_000)
_args = _parser.parse_args()

BASE_TIMEFRAMES = ["1min", "5min", "15min"]
EXTRA_TFS = {"NQ_FUTURES": ["15s"], "BTCUSDT_PERP": ["15s"]}

rows = []
best_overall = None
best_overall_key = None
best_trades_overall = None

for asset_name, profile in ASSET_PROFILES.items():
    print(f"\n=== Asset: {asset_name} ===")
    tfs = list(BASE_TIMEFRAMES) + EXTRA_TFS.get(asset_name, [])
    n_ticks = _args.ticks
    print(f"Generating {n_ticks:,} ticks...")
    t0 = time.time()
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
    print(f"  generated in {time.time()-t0:.2f}s")

    bars_by_tf = {}
    for tf in tfs:
        bars_by_tf[tf] = aggregate_ticks_to_bars(ticks, tf, session_start_hour=profile["session_hours"][0])

    if asset_name == "NQ_FUTURES" and "1min" in bars_by_tf:
        sample = bars_by_tf["1min"].tail(5000)
        sample.to_csv(os.path.join(OUT, "sample_1min_bars.csv"))

    session_start = profile["session_hours"][0]
    strategies = [
        OBIMomentum(),
        VWAPReversion(),
        CVDDivergence(),
        OpeningRangeBreakout(session_start_hour=session_start),
        UTBotATR(),
        SqueezeMomentum(),
        LiquiditySweepReversal(),
    ]

    for tf in tfs:
        bars = bars_by_tf[tf]
        for strat in strategies:
            for lev in (1.0, 5.0):
                metrics, trades = run_backtest(
                    bars, strat, timeframe=tf, leverage=lev,
                    commission_per_unit=profile["commission_per_unit"],
                    slippage_ticks=profile["slippage_ticks"],
                    risk_per_trade=0.01, initial_capital=100000.0,
                    asset=asset_name,
                    session_hours=profile["session_hours"],
                    overnight_swap_pct=profile["overnight_swap_pct"],
                )
                rows.append(metrics)
                key = metrics["oos_sharpe"]
                if best_overall_key is None or key > best_overall_key:
                    best_overall_key = key
                    best_overall = metrics
                    best_trades_overall = trades

leaderboard = pd.DataFrame(rows).sort_values("oos_sharpe", ascending=False).reset_index(drop=True)
leaderboard.to_csv(os.path.join(OUT, "leaderboard_summary.csv"), index=False)

# best by asset
best_by_asset = []
for asset_name in ASSET_PROFILES:
    sub = leaderboard[(leaderboard["asset"] == asset_name) & (leaderboard["total_trades"] >= 15) & (leaderboard["oos_return_pct"] > 0)]
    if len(sub) == 0:
        sub = leaderboard[leaderboard["asset"] == asset_name]
    if len(sub):
        best_by_asset.append(sub.sort_values(["oos_sharpe", "oos_return_pct"], ascending=False).iloc[0].to_dict())
best_by_asset_df = pd.DataFrame(best_by_asset)
best_by_asset_df.to_csv(os.path.join(OUT, "best_by_asset.csv"), index=False)

if best_trades_overall is not None:
    best_trades_overall.to_csv(os.path.join(OUT, "best_strategy_trades.csv"), index=False)

print("\n=== LEADERBOARD (top 15) ===")
print(leaderboard.head(15).to_string(index=False))
print("\n=== BEST BY ASSET ===")
print(best_by_asset_df.to_string(index=False))
