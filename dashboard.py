import os
import subprocess
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(layout="wide", page_title="Tick-Gen Quant Lab")

try:
    import lob_engine
except Exception:
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], check=True)
    import lob_engine

from asset_profiles import ASSET_PROFILES
from aggregator import aggregate_ticks_to_bars
from backtester import run_backtest
from lob_engine import generate_synthetic_ticks
from strategies.obi_momentum import OBIMomentum
from strategies.vwap_reversion import VWAPReversion
from strategies.cvd_divergence import CVDDivergence
from strategies.orb_breakout import OpeningRangeBreakout
from strategies.ut_bot_atr import UTBotATR
from strategies.squeeze_momentum import SqueezeMomentum
from strategies.liquidity_sweep import LiquiditySweepReversal

STRATEGY_MAP = {
    "OBIMomentum": OBIMomentum,
    "VWAPReversion": VWAPReversion,
    "CVDDivergence": CVDDivergence,
    "OpeningRangeBreakout": OpeningRangeBreakout,
    "UTBotATR": UTBotATR,
    "SqueezeMomentum": SqueezeMomentum,
    "LiquiditySweepReversal": LiquiditySweepReversal,
}

STRATEGIES = list(STRATEGY_MAP.keys())
TIMEFRAMES = ["15s", "1min", "5min", "15min"]


def load_csv(path):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def run_backtest_job(asset, strategy_name, timeframe, leverage, n_ticks):
    profile = ASSET_PROFILES[asset]
    ticks = generate_synthetic_ticks(
        int(n_ticks),
        start_price=profile["start_price"],
        tick_size=profile["tick_size"],
        base_intensity=profile["base_intensity"],
        alpha=profile["alpha"],
        beta=profile["beta"],
        session_start_hour=profile["session_hours"][0],
        session_end_hour=profile["session_hours"][1],
    )
    bars = aggregate_ticks_to_bars(ticks, timeframe, session_start_hour=profile["session_hours"][0])
    if strategy_name == "OpeningRangeBreakout":
        strategy = STRATEGY_MAP[strategy_name](session_start_hour=profile["session_hours"][0])
    else:
        strategy = STRATEGY_MAP[strategy_name]()
    metrics, trades = run_backtest(
        bars,
        strategy,
        timeframe=timeframe,
        leverage=float(leverage),
        commission_per_unit=profile["commission_per_unit"],
        slippage_ticks=profile["slippage_ticks"],
        risk_per_trade=0.01,
        initial_capital=100000.0,
        asset=asset,
        session_hours=profile["session_hours"],
        overnight_swap_pct=profile["overnight_swap_pct"],
    )
    return metrics, trades, bars


def build_trade_chart(bars, trades):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7, 0.3])
    fig.add_trace(
        go.Candlestick(
            x=bars.index,
            open=bars["open"],
            high=bars["high"],
            low=bars["low"],
            close=bars["close"],
            name="Price",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=bars.index, y=bars["ema_9"], name="EMA 9", line=dict(width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=bars.index, y=bars["ema_21"], name="EMA 21", line=dict(width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=bars.index, y=bars["vwap"], name="VWAP", line=dict(width=1, dash="dot")), row=1, col=1)

    if trades is not None and not trades.empty:
        for _, trade in trades.iterrows():
            side = str(trade["side"]).lower()
            color = "lime" if side == "long" else "red"
            symbol = "triangle-up" if side == "long" else "triangle-down"
            fig.add_trace(
                go.Scatter(
                    x=[trade["entry_time"]],
                    y=[trade["entry_price"]],
                    mode="markers",
                    marker=dict(symbol=symbol, color=color, size=10),
                    name="Entry",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=[trade["exit_time"]],
                    y=[trade["exit_price"]],
                    mode="markers",
                    marker=dict(symbol="x", color="yellow", size=8),
                    name="Exit",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Bar(x=bars.index, y=bars["delta"], name="Buy/Sell Delta", marker_color="rgba(120,120,120,0.5)"),
        row=2,
        col=1,
    )
    fig.add_trace(go.Scatter(x=bars.index, y=bars["cvd"], name="CVD", line=dict(color="cyan", width=1.5)), row=2, col=1)

    fig.update_layout(height=650, template="plotly_dark", xaxis_rangeslider_visible=False, margin=dict(l=20, r=20, t=30, b=20))
    return fig


def build_equity_chart(bars, trades, split_ratio=0.7):
    fig = go.Figure()
    benchmark = 100000.0 * bars["close"] / float(bars["close"].iloc[0])
    fig.add_trace(go.Scatter(x=bars.index, y=benchmark, name="Buy & Hold", line=dict(color="gray", dash="dash")))

    strategy_equity = pd.Series(100000.0, index=bars.index)
    if trades is not None and not trades.empty:
        for trade in trades.itertuples(index=False):
            strategy_equity.loc[pd.to_datetime(trade.exit_time):] = float(trade.capital_after)
    strategy_equity = strategy_equity.ffill()
    fig.add_trace(go.Scatter(x=bars.index, y=strategy_equity, name="Strategy Equity", line=dict(color="lime")))

    split_idx = int(len(bars) * split_ratio)
    if split_idx < len(bars):
        split_time = bars.index[split_idx]
        fig.add_vline(x=split_time, line_dash="dash", line_color="orange")
        fig.add_annotation(x=split_time, y=1.0, yref="paper", text="70/30 Split", showarrow=False, font=dict(color="orange"))

    fig.update_layout(height=350, template="plotly_dark", margin=dict(l=20, r=20, t=30, b=20))
    return fig


def main():
    st.title("Tick-Gen Quant Lab")

    with st.sidebar:
        st.header("Controls")
        asset = st.selectbox("Asset Profile", list(ASSET_PROFILES.keys()))
        strategy_name = st.selectbox("Strategy", STRATEGIES)
        timeframe = st.selectbox("Timeframe", TIMEFRAMES)
        leverage = st.selectbox("Leverage", [1.0, 2.0, 5.0])
        n_ticks = st.slider("n_ticks", 500000, 5000000, 1500000, step=100000)
        run_button = st.button("Generate Ticks & Run Backtest")

    if run_button:
        with st.spinner("Generating ticks and running backtest..."):
            metrics, trades, bars = run_backtest_job(asset, strategy_name, timeframe, leverage, n_ticks)
        st.session_state["metrics"] = metrics
        st.session_state["trades"] = trades
        st.session_state["bars"] = bars
        st.session_state["asset"] = asset
        st.session_state["strategy"] = strategy_name

    tab1, tab2, tab3 = st.tabs(["Chart & Trades", "Leaderboard", "Paper Trading"])

    with tab1:
        metrics = st.session_state.get("metrics")
        trades = st.session_state.get("trades")
        bars = st.session_state.get("bars")
        if metrics is not None and bars is not None:
            kpi_cols = st.columns(7)
            kpi_cols[0].metric("Net Return %", f"{metrics.get('net_return_pct', 0):.2f}")
            kpi_cols[1].metric("OOS Return %", f"{metrics.get('oos_return_pct', 0):.2f}")
            kpi_cols[2].metric("Win Rate %", f"{metrics.get('win_rate_pct', 0):.2f}")
            kpi_cols[3].metric("Profit Factor", f"{metrics.get('profit_factor', 0):.2f}")
            kpi_cols[4].metric("OOS Sharpe", f"{metrics.get('oos_sharpe', 0):.2f}")
            kpi_cols[5].metric("Max DD %", f"{metrics.get('max_drawdown_pct', 0):.2f}")
            kpi_cols[6].metric("Total Trades", int(metrics.get("total_trades", 0)))

            st.plotly_chart(build_trade_chart(bars, trades), use_container_width=True)
            st.plotly_chart(build_equity_chart(bars, trades), use_container_width=True)
        else:
            st.info("Run a backtest from the sidebar to view charts.")

    with tab2:
        best = load_csv("output/best_by_asset.csv")
        leaderboard = load_csv("output/leaderboard_summary.csv")
        if not best.empty:
            st.subheader("Best by Asset")
            st.dataframe(best.style.background_gradient(subset=["oos_sharpe"], cmap="RdYlGn"), use_container_width=True)
        if not leaderboard.empty:
            st.subheader("Leaderboard")
            st.dataframe(leaderboard.style.background_gradient(subset=["oos_sharpe"], cmap="RdYlGn"), use_container_width=True)
        if st.button("Run Full Multi-Asset Benchmark"):
            with st.spinner("Running benchmark..."):
                subprocess.run([sys.executable, "run_benchmark.py", "--ticks", "1000000"], check=True)
            st.rerun()

    with tab3:
        paper = load_csv("output/paper_trading_log.csv")
        if not paper.empty:
            st.dataframe(paper.tail(100), use_container_width=True)
            if "running_pnl" in paper.columns:
                import plotly.express as px
                fig = px.line(paper, x="timestamp", y="running_pnl", title="Live Running PnL")
                fig.update_layout(template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No paper trading log found yet.")
        if st.button("Run 30-Min Paper Session"):
            with st.spinner("Running paper session..."):
                subprocess.run([sys.executable, "live_paper_runner.py", "--hours", "0.5", "--sleep", "0"], check=True)
            st.rerun()


if __name__ == "__main__":
    main()
