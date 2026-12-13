import time
import os
import numpy as np
import pandas as pd

from lob_engine import generate_synthetic_ticks
from aggregator import aggregate_ticks_to_bars
from backtester import run_backtest
from strategies.obi_momentum import OBIMomentum
from strategies.vwap_reversion import VWAPReversion
from strategies.cvd_divergence import CVDDivergence

OUT = "output"
os.makedirs(OUT, exist_ok=True)

N_TICKS = 3_000_000
print(f"Generating {N_TICKS:,} synthetic LOB ticks...")
t0 = time.time()
ticks = generate_synthetic_ticks(N_TICKS)
elapsed = time.time() - t0
print(f"Generated in {elapsed:.2f}s -> {N_TICKS/elapsed:,.0f} ticks/sec")

strategies = [OBIMomentum(), VWAPReversion(), CVDDivergence()]
timeframes = ["15s", "1min", "5min"]
leverages = [1.0, 5.0]

bars_by_tf = {}
for tf in timeframes:
    print(f"Aggregating {tf}...")
    bars_by_tf[tf] = aggregate_ticks_to_bars(ticks, tf)

# sample bars export
sample = bars_by_tf["1min"].tail(5000)
sample.to_csv(os.path.join(OUT, "sample_1min_bars.csv"))

rows = []
best = None
best_key = None
for tf in timeframes:
    for strat in strategies:
        for lev in leverages:
            metrics, trades = run_backtest(
                bars_by_tf[tf], strat, timeframe=tf, leverage=lev,
                commission_per_unit=0.02, slippage_ticks=0.01,
                risk_per_trade=0.01, initial_capital=100000.0,
            )
            rows.append(metrics)
            key = metrics["net_return_pct"]
            if best_key is None or key > best_key:
                best_key = key
                best = (metrics, trades, strat.__class__.__name__, tf, lev)

leaderboard = pd.DataFrame(rows).sort_values("net_return_pct", ascending=False).reset_index(drop=True)
leaderboard.to_csv(os.path.join(OUT, "leaderboard_summary.csv"), index=False)

print("\n=== LEADERBOARD ===")
print(leaderboard.to_string(index=False))

# best trades
best_metrics, best_trades, bname, btf, blev = best
best_trades.to_csv(os.path.join(OUT, "best_strategy_trades.csv"), index=False)
print(f"\nBest: {bname} {btf} {blev}x -> net_return_pct={best_metrics['net_return_pct']:.2f}")
