# Tick-Gen Quant Lab User Guide

## 1. System Architecture

The platform combines three layers:

1. **Cython LOB Tick Engine (`lob_engine.pyx`)** generates synthetic millisecond limit-order-book ticks with Markov regime switching, Hawkes self-excitation, dynamic spread widening, and order-flow impact.
2. **Causal Aggregator (`aggregator.py`)** resamples ticks into OHLCV bars and computes price, book, order-flow, and technical features without future leakage.
3. **Cost-Aware Backtester (`backtester.py`)** simulates long/short execution with spread, slippage, commissions, leverage, ATR-based sizing, overnight swaps, a spread-to-ATR cost gate, and 70/30 walk-forward validation.

## 2. Tab-by-Tab Walkthrough

### Tab 1: Multi-Asset Batch Matrix
- Select assets and strategies in the sidebar.
- Choose timeframe, leverage, and ticks per asset.
- Click **Run Batch Backtest** to execute every selected asset/strategy combination.
- Review the sortable results table and the Asset vs Strategy OOS Return heatmap.

### Tab 2: Charting & Strategy Inspector
- Select a completed run from Tab 1.
- Use the collapsible **Chart Layout & Indicators** toolbar to choose chart style, overlays, lower panes, markers, and lookback.
- Preferences are saved to `config/chart_layout.json`.

### Tab 3: Live Paper Trading Monitor
- Use live feed presets (`BTCUSDT_PERP`, `USDZAR_FX`, `JSE_TOP40`).
- Fetch live snapshots or run a paper session.
- Monitor entries, exits, and running PnL.

### Tab 4: Strategy Harvester & Rule Compiler
- Review the registered strategy library and compile a concise rule summary for research or deployment.

### Tab 5: User Guide & Manual
- Browse this guide by section directly inside the dashboard.

## 3. Asset Profiles & Session Mechanics

The engine includes 14 profiles:

- `NQ_FUTURES`, `ES_FUTURES`, `GC_GOLD`, `CL_CRUDE`, `SPY_ETF`, `QQQ_ETF`
- `EURUSD_FX`, `GBPUSD_FX`, `USDJPY_FX`, `USDZAR_FX`
- `BTCUSDT_PERP`, `ETHUSDT_PERP`, `SOLUSDT_PERP`
- `JSE_TOP40`

`JSE_TOP40` uses SAST session hours `09:00-17:00`. `USDZAR_FX` uses London/JSE overlap behavior. Crypto profiles run 24/7. VWAP resets at each profile's session start hour.

## 4. Strategy Encyclopedia & Risk Metrics

Built-in strategies:

1. `OBIMomentum`
2. `VWAPReversion`
3. `CVDDivergence`
4. `OpeningRangeBreakout`
5. `UTBotATR`
6. `SqueezeMomentum`
7. `LiquiditySweepReversal`
8. `EMARibbonPullback`
9. `BollingerMeanReversion`
10. `MACDOrderFlowCross`
11. `SuperTrendScalp`
12. `KeltnerChannelBreakout`

Key metrics:

- **Walk-Forward Validation:** 70% in-sample, 30% out-of-sample.
- **Spread-to-ATR Cost Gate:** Rejects entries when `(avg_spread + 2 * slippage) > 0.25 * ATR`.
- **Profit Factor:** Gross profit divided by gross loss; `99.99` when there are no losses.
- **Sharpe Ratio:** Hourly resampled equity returns annualized with `sqrt(8760)`.
- **Max Drawdown:** Largest peak-to-trough equity decline.

## 5. Hosting & Sync Guide

- Streamlit Community Cloud deploys from `main` and reads `requirements.txt` plus `packages.txt`.
- `packages.txt` contains `build-essential` and `gcc` for Cython compilation.
- Run locally with `streamlit run dashboard.py` or `launch_dashboard.bat` on Windows.
- GitHub Actions runs the benchmark and paper-trading smoke test.

## Live Parameter Tuner

Tab 2 includes a **Live Strategy & Risk Parameter Tuner**. Adjust Stop-Loss, Take-Profit, Risk Per Trade, Spread-to-ATR Cost Gate, and strategy-specific indicators. The chart, KPIs, and IS/OOS equity curve recalculate instantly on cached bars. Use **Save Tuned Config as Asset Champion** to store the setup in `config/champions.json`. Always verify the OOS Sharpe before trusting a tuned configuration.

## Walk-Forward Grid & Bayesian Optimizer

Tab 2 includes an **Auto-Optimize Parameters** section. Choose Bayesian (Optuna TPE) or Grid Search, run up to 150 trials, and inspect the Top 10 table and Parameter Landscape plot. The optimizer uses a 70/30 walk-forward split and rejects trials with fewer than 10 OOS trades or OOS drawdown above 25%. Prefer broad, stable plateaus over isolated OOS Sharpe spikes to avoid curve fitting. Apply or save the best parameter set directly.
