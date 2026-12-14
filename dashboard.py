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
from strategies.ema_ribbon_pullback import EMARibbonPullback
from strategies.bollinger_keltner_fade import BollingerMeanReversion
from strategies.macd_delta_cross import MACDOrderFlowCross
from strategies.supertrend_scalp import SuperTrendScalp
from strategies.keltner_breakout import KeltnerChannelBreakout
from live_feed_bridge import fetch_live_feed
import indicators
import json
from optimizer import run_parameter_optimization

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

STRATEGIES = list(STRATEGY_MAP.keys())
TIMEFRAMES = ["15s", "1min", "5min", "15min"]
ASSETS = list(ASSET_PROFILES.keys())




LAYOUT_PATH = "config/chart_layout.json"

def load_layout():
    if os.path.exists(LAYOUT_PATH):
        try:
            with open(LAYOUT_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "chart_style": "Candlesticks",
        "overlays": ["EMA 9", "EMA 21", "Causal VWAP"],
        "lower": ["CVD + Delta Bars"],
        "markers": True,
        "lookback": 500,
    }

def save_layout(layout):
    os.makedirs("config", exist_ok=True)
    with open(LAYOUT_PATH, "w") as f:
        json.dump(layout, f, indent=2)


PARAM_SPECS = {
    "OBIMomentum": [("adx_threshold", "ADX Threshold", 10, 40, 1, 20), ("cmf_threshold", "CMF Threshold", 0.01, 0.2, 0.01, 0.05), ("obi_threshold", "OBI Threshold", 0.05, 0.3, 0.05, 0.1)],
    "VWAPReversion": [("atr_ext", "ATR Extension", 1.0, 4.0, 0.1, 2.0), ("rsi_low", "RSI Low", 20, 40, 1, 28), ("rsi_high", "RSI High", 60, 80, 1, 72)],
    "CVDDivergence": [("pivot_lookback", "Pivot Lookback", 5, 20, 1, 10)],
    "OpeningRangeBreakout": [("vol_mult", "Volume Multiplier", 1.0, 2.0, 0.1, 1.3), ("or_minutes", "OR Minutes", 15, 60, 5, 30)],
    "UTBotATR": [("key_value", "Key Value", 1.0, 4.0, 0.1, 2.0), ("atr_period", "ATR Period", 5, 20, 1, 10)],
    "SqueezeMomentum": [("bb_std", "BB Std", 1.5, 3.0, 0.1, 2.0), ("kc_mult", "KC Mult", 1.0, 2.5, 0.1, 1.5)],
    "LiquiditySweepReversal": [("swing_lookback", "Swing Lookback", 10, 40, 1, 20), ("delta_mult", "Delta Mult", 1.0, 3.0, 0.1, 1.5)],
    "EMARibbonPullback": [("adx_threshold", "ADX Threshold", 10, 40, 1, 20), ("rsi_pullback", "RSI Pullback", 40, 60, 1, 52), ("rsi_short", "RSI Short", 40, 60, 1, 48)],
    "BollingerMeanReversion": [("bb_std", "BB Std", 1.5, 3.5, 0.1, 2.5), ("adx_max", "ADX Max", 15, 35, 1, 22)],
    "MACDOrderFlowCross": [("fast_ema", "Fast EMA", 8, 16, 1, 12), ("slow_ema", "Slow EMA", 20, 30, 1, 26), ("signal_ema", "Signal EMA", 5, 12, 1, 9), ("obi_threshold", "OBI Threshold", 0.05, 0.3, 0.05, 0.1)],
    "SuperTrendScalp": [("atr_period", "ATR Period", 5, 20, 1, 10), ("multiplier", "Multiplier", 2.0, 5.0, 0.1, 3.0)],
    "KeltnerChannelBreakout": [("kc_mult", "KC Mult", 1.5, 3.0, 0.1, 2.0), ("vol_mult", "Vol Mult", 1.0, 2.0, 0.1, 1.3)],
}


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
        go.Candlestick(x=bars.index, open=bars["open"], high=bars["high"], low=bars["low"], close=bars["close"], name="Price"),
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
                go.Scatter(x=[trade["entry_time"]], y=[trade["entry_price"]], mode="markers",
                           marker=dict(symbol=symbol, color=color, size=10), showlegend=False),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=[trade["exit_time"]], y=[trade["exit_price"]], mode="markers",
                           marker=dict(symbol="x", color="yellow", size=8), showlegend=False),
                row=1,
                col=1,
            )

    fig.add_trace(go.Bar(x=bars.index, y=bars["delta"], name="Buy/Sell Delta", marker_color="rgba(120,120,120,0.5)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=bars.index, y=bars["cvd"], name="CVD", line=dict(color="cyan", width=1.5)), row=2, col=1)
    fig.update_layout(height=650, template="plotly_dark", xaxis_rangeslider_visible=False, margin=dict(l=20, r=20, t=30, b=20))
    return fig


def build_equity_chart(bars, trades):
    fig = go.Figure()
    benchmark = 100000.0 * bars["close"] / float(bars["close"].iloc[0])
    fig.add_trace(go.Scatter(x=bars.index, y=benchmark, name="Buy & Hold", line=dict(color="gray", dash="dash")))
    strategy_equity = pd.Series(100000.0, index=bars.index)
    if trades is not None and not trades.empty:
        for trade in trades.itertuples(index=False):
            strategy_equity.loc[pd.to_datetime(trade.exit_time):] = float(trade.capital_after)
    strategy_equity = strategy_equity.ffill()
    fig.add_trace(go.Scatter(x=bars.index, y=strategy_equity, name="Strategy Equity", line=dict(color="lime")))
    split_idx = int(len(bars) * 0.7)
    if split_idx < len(bars):
        split_time = bars.index[split_idx]
        fig.add_vline(x=split_time, line_dash="dash", line_color="orange")
        fig.add_annotation(x=split_time, y=1.0, yref="paper", text="70/30 Split", showarrow=False, font=dict(color="orange"))
    fig.update_layout(height=350, template="plotly_dark", margin=dict(l=20, r=20, t=30, b=20))
    return fig


def build_advanced_chart(bars, trades, layout):
    style = layout.get("chart_style", "Candlesticks")
    overlays = layout.get("overlays", [])
    lowers = layout.get("lower", [])
    markers = layout.get("markers", True)
    lookback = int(layout.get("lookback", 500))
    bars = bars.tail(lookback).copy()

    n_lower = min(len(lowers), 3)
    rows = 1 + n_lower
    heights = [0.65] + [0.35 / max(n_lower, 1)] * n_lower if n_lower else [1.0]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=heights)

    if style == "Heikin-Ashi":
        ho, hh, hl, hc = indicators.heikin_ashi(bars)
        fig.add_trace(go.Candlestick(x=bars.index, open=ho, high=hh, low=hl, close=hc, name="Heikin-Ashi"), row=1, col=1)
    elif style == "OHLC Bars":
        fig.add_trace(go.Ohlc(x=bars.index, open=bars["open"], high=bars["high"], low=bars["low"], close=bars["close"], name="OHLC"), row=1, col=1)
    else:
        fig.add_trace(go.Candlestick(x=bars.index, open=bars["open"], high=bars["high"], low=bars["low"], close=bars["close"], name="Candles"), row=1, col=1)

    for name in overlays:
        if name == "EMA 9":
            fig.add_trace(go.Scatter(x=bars.index, y=indicators.ema_9(bars), name="EMA 9", line=dict(width=1)), row=1, col=1)
        elif name == "EMA 21":
            fig.add_trace(go.Scatter(x=bars.index, y=indicators.ema_21(bars), name="EMA 21", line=dict(width=1)), row=1, col=1)
        elif name == "EMA 50":
            fig.add_trace(go.Scatter(x=bars.index, y=indicators.ema_50(bars), name="EMA 50", line=dict(width=1)), row=1, col=1)
        elif name == "EMA 200":
            fig.add_trace(go.Scatter(x=bars.index, y=indicators.ema_200(bars), name="EMA 200", line=dict(width=1)), row=1, col=1)
        elif name == "Causal VWAP":
            fig.add_trace(go.Scatter(x=bars.index, y=indicators.causal_vwap(bars), name="VWAP", line=dict(width=1, dash="dot")), row=1, col=1)
        elif name == "VWAP +/- 2 SD Bands":
            upper, lower = indicators.vwap_bands(bars)
            fig.add_trace(go.Scatter(x=bars.index, y=upper, name="VWAP +2SD", line=dict(width=1, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=lower, name="VWAP -2SD", line=dict(width=1, dash="dot")), row=1, col=1)
        elif name == "Bollinger Bands (20, 2.0)":
            upper, mid, lower = indicators.bollinger_bands(bars)
            fig.add_trace(go.Scatter(x=bars.index, y=upper, name="BB Upper", line=dict(width=1)), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=mid, name="BB Mid", line=dict(width=1, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=lower, name="BB Lower", line=dict(width=1)), row=1, col=1)
        elif name == "Keltner Channels (20, 1.5)":
            upper, mid, lower = indicators.keltner_channels(bars)
            fig.add_trace(go.Scatter(x=bars.index, y=upper, name="KC Upper", line=dict(width=1)), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=mid, name="KC Mid", line=dict(width=1, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=lower, name="KC Lower", line=dict(width=1)), row=1, col=1)
        elif name == "SuperTrend (10, 3.0)":
            st_line, direction = indicators.supertrend(bars)
            fig.add_trace(go.Scatter(x=bars.index, y=st_line, name="SuperTrend", line=dict(width=1.5)), row=1, col=1)
        elif name == "Donchian Channels (20)":
            upper, mid, lower = indicators.donchian_channels(bars)
            fig.add_trace(go.Scatter(x=bars.index, y=upper, name="DC Upper", line=dict(width=1)), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=mid, name="DC Mid", line=dict(width=1, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=lower, name="DC Lower", line=dict(width=1)), row=1, col=1)
        elif name == "Ichimoku Cloud":
            cloud = indicators.ichimoku_cloud(bars)
            fig.add_trace(go.Scatter(x=bars.index, y=cloud["tenkan"], name="Tenkan", line=dict(width=1)), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=cloud["kijun"], name="Kijun", line=dict(width=1)), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=cloud["span_a"], name="Span A", line=dict(width=1)), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=cloud["span_b"], name="Span B", line=dict(width=1)), row=1, col=1)
        elif name == "Bid/Ask Spread Envelope":
            ask_env, bid_env, bid, ask = indicators.spread_envelope(bars)
            fig.add_trace(go.Scatter(x=bars.index, y=ask_env, name="Ask Env", line=dict(width=1)), row=1, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=bid_env, name="Bid Env", line=dict(width=1)), row=1, col=1)

    if markers and trades is not None and not trades.empty:
        visible_start = bars.index[0]
        for _, trade in trades.iterrows():
            if pd.to_datetime(trade["entry_time"]) < visible_start:
                continue
            side = str(trade["side"]).lower()
            color = "lime" if side == "long" else "red"
            symbol = "triangle-up" if side == "long" else "triangle-down"
            fig.add_trace(go.Scatter(x=[trade["entry_time"]], y=[trade["entry_price"]], mode="markers",
                                     marker=dict(symbol=symbol, color=color, size=10), showlegend=False), row=1, col=1)
            fig.add_trace(go.Scatter(x=[trade["exit_time"]], y=[trade["exit_price"]], mode="markers",
                                     marker=dict(symbol="x", color="yellow", size=8), showlegend=False), row=1, col=1)
            if pd.notna(trade.get("stop_loss", np.nan)):
                fig.add_trace(go.Scatter(x=[trade["entry_time"]], y=[trade["stop_loss"]], mode="markers",
                                         marker=dict(symbol="line-ew", color="orange", size=8), showlegend=False), row=1, col=1)
            if pd.notna(trade.get("take_profit", np.nan)):
                fig.add_trace(go.Scatter(x=[trade["entry_time"]], y=[trade["take_profit"]], mode="markers",
                                         marker=dict(symbol="line-ew", color="cyan", size=8), showlegend=False), row=1, col=1)

    for i, lower_name in enumerate(lowers[:3], start=2):
        if lower_name == "CVD + Delta Bars":
            fig.add_trace(go.Bar(x=bars.index, y=bars["delta"], name="Delta", marker_color="rgba(120,120,120,0.5)"), row=i, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=indicators.cvd(bars), name="CVD", line=dict(color="cyan", width=1.5)), row=i, col=1)
        elif lower_name == "RSI (14)":
            rsi_vals = indicators.rsi(bars)
            fig.add_trace(go.Scatter(x=bars.index, y=rsi_vals, name="RSI", line=dict(color="violet", width=1.5)), row=i, col=1)
            fig.add_hline(y=70, line_dash="dot", line_color="gray", row=i, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color="gray", row=i, col=1)
        elif lower_name == "MACD (12, 26, 9)":
            macd_line, signal_line, hist = indicators.macd(bars)
            fig.add_trace(go.Bar(x=bars.index, y=hist, name="MACD Hist", marker_color="rgba(120,120,120,0.5)"), row=i, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=macd_line, name="MACD", line=dict(color="cyan", width=1.5)), row=i, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=signal_line, name="Signal", line=dict(color="orange", width=1.5)), row=i, col=1)
        elif lower_name == "Stochastic RSI":
            k, d = indicators.stochastic_rsi(bars)
            fig.add_trace(go.Scatter(x=bars.index, y=k, name="Stoch K", line=dict(color="cyan", width=1.5)), row=i, col=1)
            fig.add_trace(go.Scatter(x=bars.index, y=d, name="Stoch D", line=dict(color="orange", width=1.5)), row=i, col=1)
        elif lower_name == "Chaikin Money Flow (CMF 20)":
            fig.add_trace(go.Scatter(x=bars.index, y=indicators.chaikin_money_flow(bars), name="CMF", line=dict(color="lime", width=1.5)), row=i, col=1)
        elif lower_name == "ADX (14)":
            fig.add_trace(go.Scatter(x=bars.index, y=indicators.adx(bars), name="ADX", line=dict(color="magenta", width=1.5)), row=i, col=1)
        elif lower_name == "Order Book Imbalance (OBI)":
            fig.add_trace(go.Scatter(x=bars.index, y=indicators.order_book_imbalance(bars), name="OBI", line=dict(color="yellow", width=1.5)), row=i, col=1)

    fig.update_layout(height=750, template="plotly_dark", xaxis_rangeslider_visible=False, margin=dict(l=20, r=20, t=30, b=20))
    return fig


def main():
    st.title("Tick-Gen Quant Lab")

    with st.sidebar:
        st.header("Controls")
        select_all_assets = st.checkbox("Select All 14 Assets")
        default_assets = ["NQ_FUTURES", "BTCUSDT_PERP", "USDZAR_FX", "JSE_TOP40"]
        assets = st.multiselect("Assets", ASSETS, default=ASSETS if select_all_assets else default_assets)
        select_all_strategies = st.checkbox("Select All 12 Strategies")
        default_strategies = ["OBIMomentum", "VWAPReversion", "EMARibbonPullback", "SuperTrendScalp"]
        strategies = st.multiselect("Strategies", STRATEGIES, default=STRATEGIES if select_all_strategies else default_strategies)
        timeframe = st.selectbox("Timeframe", TIMEFRAMES)
        leverage = st.selectbox("Leverage", [1.0, 2.0, 5.0])
        n_ticks = st.slider("Ticks per Asset", 500000, 5000000, 1500000, step=100000)
        run_batch = st.button("Run Batch Backtest")

    if run_batch:
        combos = [(a, s) for a in assets for s in strategies]
        progress = st.progress(0, text="Running batch backtest...")
        results = []
        runs = {}
        for i, (asset, strategy_name) in enumerate(combos):
            try:
                metrics, trades, bars = run_backtest_job(asset, strategy_name, timeframe, leverage, n_ticks)
                row = {
                    "asset": asset,
                    "strategy": strategy_name,
                    "net_return_pct": metrics.get("net_return_pct", 0),
                    "oos_return_pct": metrics.get("oos_return_pct", 0),
                    "oos_sharpe": metrics.get("oos_sharpe", 0),
                    "profit_factor": metrics.get("profit_factor", 0),
                    "win_rate_pct": metrics.get("win_rate_pct", 0),
                    "max_drawdown_pct": metrics.get("max_drawdown_pct", 0),
                    "total_trades": metrics.get("total_trades", 0),
                }
                results.append(row)
                runs[f"{asset} | {strategy_name}"] = {"metrics": metrics, "trades": trades, "bars": bars}
            except Exception as exc:
                st.warning(f"{asset} / {strategy_name} failed: {exc}")
            progress.progress((i + 1) / max(len(combos), 1), text=f"{i + 1}/{len(combos)} complete")
        st.session_state["batch_results"] = pd.DataFrame(results)
        st.session_state["batch_runs"] = runs
        st.session_state["batch_timeframe"] = timeframe
        st.session_state["batch_leverage"] = leverage
        progress.empty()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Batch Matrix", "Deep-Dive Inspector", "Paper Trading", "Strategy Harvester", "User Guide & Manual"])

    with tab1:
        results_df = st.session_state.get("batch_results")
        if results_df is not None and not results_df.empty:
            st.dataframe(results_df.style.background_gradient(subset=["oos_sharpe"], cmap="RdYlGn"), use_container_width=True)
            try:
                pivot = results_df.pivot(index="asset", columns="strategy", values="oos_return_pct")
                fig = go.Figure(data=go.Heatmap(z=pivot.values, x=pivot.columns, y=pivot.index, colorscale="RdYlGn"))
                fig.update_layout(title="Asset vs Strategy OOS Return Heatmap", template="plotly_dark", height=500)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass
        else:
            st.info("Run a batch backtest from the sidebar.")

    with tab2:
        runs = st.session_state.get("batch_runs", {})
        if runs:
            selected = st.selectbox("Completed Run", list(runs.keys()))
            run = runs[selected]
            metrics = run["metrics"]
            trades = run["trades"]
            bars = run["bars"]
            asset_name = selected.split(" | ")[0]
            strategy_name = selected.split(" | ")[1]
            profile = ASSET_PROFILES[asset_name]
            timeframe = metrics.get("timeframe", st.session_state.get("batch_timeframe", "1min"))
            leverage = float(metrics.get("leverage", st.session_state.get("batch_leverage", 1.0)))

            # Live tuner
            with st.expander("Live Strategy & Risk Parameter Tuner", expanded=False):
                sl_mult = st.slider("Stop-Loss (ATR Multiplier)", 0.5, 5.0, 1.5, 0.1, key=f"sl_{selected}")
                tp_mult = st.slider("Take-Profit (ATR Multiplier)", 0.5, 8.0, 2.5, 0.1, key=f"tp_{selected}")
                risk_pct = st.slider("Risk Per Trade (%)", 0.25, 5.0, 1.0, 0.25, key=f"risk_{selected}")
                cost_gate = st.slider("Spread-to-ATR Cost Gate", 0.10, 0.60, 0.25, 0.05, key=f"gate_{selected}")
                tuned_params = {}
                for key, label, mn, mx, step, default in PARAM_SPECS.get(strategy_name, []):
                    tuned_params[key] = st.slider(label, mn, mx, default, step, key=f"{selected}_{key}")
                if st.button("Save Tuned Config as Asset Champion", key=f"save_{selected}"):
                    champions = {}
                    if os.path.exists("config/champions.json"):
                        try:
                            with open("config/champions.json") as f:
                                champions = json.load(f)
                        except Exception:
                            champions = {}
                    champions[asset_name] = {
                        "asset": asset_name,
                        "strategy": strategy_name,
                        "timeframe": timeframe,
                        "leverage": leverage,
                        "session_hours": list(profile["session_hours"]),
                        "commission_per_unit": profile["commission_per_unit"],
                        "slippage_ticks": profile["slippage_ticks"],
                        "overnight_swap_pct": profile["overnight_swap_pct"],
                        "risk_per_trade": risk_pct / 100.0,
                        "params": {**tuned_params, "sl_atr_mult": sl_mult, "tp_atr_mult": tp_mult, "cost_gate_ratio": cost_gate},
                    }
                    os.makedirs("config", exist_ok=True)
                    with open("config/champions.json", "w") as f:
                        json.dump(champions, f, indent=2)
                    st.success("Saved tuned champion config.")

            # Auto-optimizer
            with st.expander("Auto-Optimize Parameters (Walk-Forward Grid / Bayesian)", expanded=False):
                method = st.radio("Optimization Method", ["Bayesian (Optuna TPE)", "Grid Search"], key=f"method_{selected}", horizontal=True)
                max_trials = st.slider("Max Trials", 20, 150, 50, 5, key=f"trials_{selected}")
                if st.button("Run Walk-Forward Auto-Optimizer", key=f"opt_{selected}"):
                    progress = st.progress(0, text="Optimizing...")
                    def cb(current, total):
                        progress.progress(current / max(total, 1), text=f"Trial {current}/{total}")
                    opt_df, opt_best = run_parameter_optimization(
                        bars,
                        strategy_name,
                        asset_name,
                        timeframe,
                        leverage,
                        profile,
                        method=method,
                        max_trials=max_trials,
                        cost_gate_ratio=cost_gate,
                        risk_per_trade=risk_pct / 100.0,
                        progress_callback=cb,
                    )
                    st.session_state[f"opt_df_{selected}"] = opt_df
                    st.session_state[f"opt_best_{selected}"] = opt_best
                    progress.empty()
                opt_df = st.session_state.get(f"opt_df_{selected}")
                opt_best = st.session_state.get(f"opt_best_{selected}")
                if opt_df is not None and not opt_df.empty:
                    st.dataframe(opt_df.head(10), use_container_width=True)
                    try:
                        import plotly.express as px
                        fig = px.scatter(
                            opt_df,
                            x="sl_atr_mult",
                            y="tp_atr_mult",
                            color="oos_sharpe",
                            size="oos_return_pct",
                            hover_data=["robustness_score", "oos_trades"],
                            title="Parameter Landscape",
                        )
                        fig.update_layout(template="plotly_dark")
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception:
                        pass
                    c1, c2 = st.columns(2)
                    if c1.button("Apply Best Params to Live Chart", key=f"apply_{selected}"):
                        best = opt_best
                        st.session_state[f"sl_{selected}"] = float(best.get("sl_atr_mult", sl_mult))
                        st.session_state[f"tp_{selected}"] = float(best.get("tp_atr_mult", tp_mult))
                        for key, value in best.items():
                            if key not in ("sl_atr_mult", "tp_atr_mult") and f"{selected}_{key}" in st.session_state:
                                st.session_state[f"{selected}_{key}"] = value
                        st.rerun()
                    if c2.button("Save Best Params as Asset Champion", key=f"saveopt_{selected}"):
                        champions = {}
                        if os.path.exists("config/champions.json"):
                            try:
                                with open("config/champions.json") as f:
                                    champions = json.load(f)
                            except Exception:
                                champions = {}
                        champions[asset_name] = {
                            "asset": asset_name,
                            "strategy": strategy_name,
                            "timeframe": timeframe,
                            "leverage": leverage,
                            "session_hours": list(profile["session_hours"]),
                            "commission_per_unit": profile["commission_per_unit"],
                            "slippage_ticks": profile["slippage_ticks"],
                            "overnight_swap_pct": profile["overnight_swap_pct"],
                            "risk_per_trade": risk_pct / 100.0,
                            "params": opt_best,
                        }
                        os.makedirs("config", exist_ok=True)
                        with open("config/champions.json", "w") as f:
                            json.dump(champions, f, indent=2)
                        st.success("Saved optimized champion config.")

            # Recompute on cached bars
            if strategy_name == "OpeningRangeBreakout":
                strategy = STRATEGY_MAP[strategy_name](session_start_hour=profile["session_hours"][0], params=tuned_params)
            else:
                strategy = STRATEGY_MAP[strategy_name](params=tuned_params)
            tuned_metrics, tuned_trades = run_backtest(
                bars,
                strategy,
                timeframe=timeframe,
                leverage=leverage,
                commission_per_unit=profile["commission_per_unit"],
                slippage_ticks=profile["slippage_ticks"],
                risk_per_trade=risk_pct / 100.0,
                initial_capital=100000.0,
                asset=asset_name,
                session_hours=profile["session_hours"],
                overnight_swap_pct=profile["overnight_swap_pct"],
                sl_atr_mult=sl_mult,
                tp_atr_mult=tp_mult,
                cost_gate_ratio=cost_gate,
            )
            metrics = tuned_metrics
            trades = tuned_trades

            kpi_cols = st.columns(7)
            kpi_cols[0].metric("Net Return %", f"{metrics.get('net_return_pct', 0):.2f}")
            kpi_cols[1].metric("OOS Return %", f"{metrics.get('oos_return_pct', 0):.2f}")
            kpi_cols[2].metric("Win Rate %", f"{metrics.get('win_rate_pct', 0):.2f}")
            kpi_cols[3].metric("Profit Factor", f"{metrics.get('profit_factor', 0):.2f}")
            kpi_cols[4].metric("OOS Sharpe", f"{metrics.get('oos_sharpe', 0):.2f}")
            kpi_cols[5].metric("Max DD %", f"{metrics.get('max_drawdown_pct', 0):.2f}")
            kpi_cols[6].metric("Total Trades", int(metrics.get("total_trades", 0)))

            layout = load_layout()
            with st.expander("Chart Layout & Indicators", expanded=True):
                c1, c2, c3 = st.columns(3)
                layout["chart_style"] = c1.selectbox("Chart Style", ["Candlesticks", "Heikin-Ashi", "OHLC Bars"], index=["Candlesticks", "Heikin-Ashi", "OHLC Bars"].index(layout.get("chart_style", "Candlesticks")), key=f"style_{selected}")
                layout["overlays"] = c2.multiselect("Price Overlays", indicators.PRICE_OVERLAYS, default=layout.get("overlays", []), key=f"overlays_{selected}")
                layout["lower"] = c3.multiselect("Lower Subplots", indicators.LOWER_INDICATORS, default=layout.get("lower", []), key=f"lower_{selected}")
                c4, c5 = st.columns(2)
                layout["markers"] = c4.checkbox("Execution & Risk Markers", value=layout.get("markers", True), key=f"markers_{selected}")
                layout["lookback"] = c5.slider("Bar Lookback", 200, 2500, int(layout.get("lookback", 500)), step=100, key=f"lookback_{selected}")
                save_layout(layout)
            st.plotly_chart(build_advanced_chart(bars, trades, layout), use_container_width=True)
            st.plotly_chart(build_equity_chart(bars, trades), use_container_width=True)
        else:
            st.info("Run a batch backtest first.")

    with tab3:
        st.subheader("Live Feed Presets")
        live_asset = st.selectbox("Live Feed Preset", ["BTCUSDT_PERP", "USDZAR_FX", "JSE_TOP40"], index=0, key="live_asset")
        st.caption("BTCUSDT_PERP uses Binance Futures WebSocket aggTrade/bookTicker; USDZAR_FX and JSE_TOP40 use yfinance 1m fallback.")
        if st.button("Fetch 15s Live Feed Snapshot"):
            with st.spinner("Fetching live feed..."):
                try:
                    frame = fetch_live_feed(live_asset, duration_seconds=15.0)
                    st.write(frame.tail(20))
                    st.success(f"Fetched {len(frame)} live ticks for {live_asset}")
                except Exception as exc:
                    st.error(str(exc))

        asset_pt = st.selectbox("Paper Asset", ASSETS, key="pt_asset", index=ASSETS.index(live_asset) if live_asset in ASSETS else 0)
        strategy_pt = st.selectbox("Paper Strategy", STRATEGIES, key="pt_strategy")
        if st.button("Run 30-Min Paper Session"):
            with st.spinner("Running paper session..."):
                subprocess.run(
                    [sys.executable, "live_paper_runner.py", "--asset", asset_pt, "--strategy", strategy_pt, "--hours", "0.5", "--sleep", "0"],
                    check=True,
                )
            st.rerun()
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


    with tab4:
        st.subheader("Strategy Harvester & Rule Compiler")
        st.write("Registered strategies:")
        st.code("\n".join(STRATEGIES))
        selected = st.multiselect("Harvest Strategies", STRATEGIES, default=STRATEGIES[:4])
        if st.button("Compile Rule Summary"):
            lines = []
            for name in selected:
                cls = STRATEGY_MAP[name]
                lines.append(f"{name}: {cls.__module__}.{cls.__name__}")
            st.text_area("Compiled Rules", "\n".join(lines), height=200)

    with tab5:
        st.subheader("User Guide & Manual")
        guide_path = "USER_GUIDE.md"
        if os.path.exists(guide_path):
            text = open(guide_path).read()
            sections = []
            current = "Introduction"
            chunks = {current: []}
            for line in text.splitlines():
                if line.startswith("## "):
                    current = line[3:].strip()
                    chunks[current] = []
                chunks.setdefault(current, []).append(line)
            section_names = list(chunks.keys())
            selected_section = st.selectbox("Section", section_names)
            st.markdown("\n".join(chunks[selected_section]))
        else:
            st.info("USER_GUIDE.md not found.")


if __name__ == "__main__":
    main()
